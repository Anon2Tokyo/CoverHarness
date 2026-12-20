#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/seed_vc.py - Seed-VC 44kHz 零硬编码转换插件（支持分段参考干声与分段门控）
"""

import os
import sys
import time
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..character import resolve_seedvc_finetune, resolve_seedvc_ref
from ..env import SEED_VC_DIR, log_banner
from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS
from .stitch import blend_section_tracks, pad_and_merge_ranges


def _prepare_ref_audio(ref_path: Path, work_dir: Path, max_ref_sec: float = 10.0) -> Path:
    import numpy as np
    import soundfile as sf

    info = sf.info(str(ref_path))
    if info.duration <= max_ref_sec + 2.0:
        return ref_path

    y, sr = sf.read(str(ref_path), dtype="float32")
    ym = y.mean(axis=1) if y.ndim > 1 else y
    win = int(max_ref_sec * sr)
    step = max(1, int(0.5 * sr))
    hop = max(1, int(0.01 * sr))
    best_score, best_i = -1.0, 0
    for i in range(0, max(1, len(ym) - win + 1), step):
        seg = ym[i : i + win]
        n_f = len(seg) // hop
        if n_f == 0:
            continue
        rms = np.sqrt(np.mean(seg[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
        score = float(np.percentile(rms, 20)) * (1.0 - float(np.mean(rms < 0.02)))
        if score > best_score:
            best_score, best_i = score, i

    clip = y[best_i : best_i + win].copy()
    fade = min(int(0.02 * sr), len(clip) // 4)
    if fade > 1:
        fi = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade, dtype=np.float32)))
        if clip.ndim > 1:
            clip[:fade] *= fi[:, None]
            clip[-fade:] *= fi[::-1, None]
        else:
            clip[:fade] *= fi
            clip[-fade:] *= fi[::-1]

    out_ref = work_dir / f"ref_trim_{ref_path.stem}.wav"
    sf.write(str(out_ref), clip, sr, subtype="PCM_16")
    return out_ref


def _pack_active_segments(
    src_wav: Path,
    work_dir: Path,
    vad_threshold: float = 0.008,
    min_seg_sec: float = 0.12,
    merge_gap_sec: float = 0.65,
    pad_pre_sec: float = 0.15,
    pad_post_sec: float = 0.22,
    sep_sil_sec: float = 0.50,
    allowed_ranges: Optional[List[Tuple[float, float]]] = None,
):
    import numpy as np
    import soundfile as sf

    y, sr = sf.read(str(src_wav), dtype="float32")
    ym = y.mean(axis=1) if y.ndim > 1 else y
    total_samples = len(ym)
    hop = max(1, int(sr * 0.01))
    n_frames = total_samples // hop
    if n_frames == 0:
        return src_wav, None, total_samples, sr

    rms = np.sqrt(np.mean(ym[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    active = rms >= vad_threshold

    if allowed_ranges is not None:
        range_mask = np.zeros(n_frames, dtype=bool)
        for s_sec, e_sec in allowed_ranges:
            f0 = max(0, int(s_sec / 0.01))
            f1 = min(n_frames, int(e_sec / 0.01) + 1)
            range_mask[f0:f1] = True
        active = active & range_mask

    raw_segs = []
    in_seg, s_start = False, 0
    for i, a in enumerate(active):
        if a and not in_seg:
            s_start, in_seg = i, True
        elif not a and in_seg:
            if (i - s_start) * 0.01 >= min_seg_sec:
                raw_segs.append([s_start * hop, i * hop])
            in_seg = False
    if in_seg and (n_frames - s_start) * 0.01 >= min_seg_sec:
        raw_segs.append([s_start * hop, total_samples])

    if not raw_segs:
        return None, None, total_samples, sr

    pad_pre, pad_post, merge_gap = int(pad_pre_sec * sr), int(pad_post_sec * sr), int(merge_gap_sec * sr)
    merged = []
    for a, b in raw_segs:
        pa, pb = max(0, a - pad_pre), min(total_samples, b + pad_post)
        if merged and pa - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], pb)
        else:
            merged.append([pa, pb])

    active_total = sum(b - a for a, b in merged)
    if allowed_ranges is None and active_total >= total_samples * 0.90:
        return src_wav, None, total_samples, sr

    sep_samples = int(sep_sil_sec * sr)
    lead_sil = np.zeros(int(0.25 * sr), dtype=np.float32)
    sep_sil = np.zeros(sep_samples, dtype=np.float32)
    pieces = [lead_sil]
    meta = []
    cursor = len(lead_sil)
    for a, b in merged:
        seg = ym[a:b].astype(np.float32)
        pieces.append(seg)
        meta.append((a, b, cursor, cursor + len(seg)))
        cursor += len(seg)
        pieces.append(sep_sil)
        cursor += sep_samples

    packed = np.concatenate(pieces)
    packed_wav = work_dir / "packed_active.wav"
    sf.write(str(packed_wav), packed, sr, subtype="PCM_16")
    print(f"[*] [Seed-VC VAD 打包] {len(merged)} 有效段 ({total_samples/sr:.1f}s -> {len(packed)/sr:.1f}s)")
    return packed_wav, meta, total_samples, sr


def _unpack_segments(packed_out: Path, dest_wav: Path, meta, total_samples: int, orig_sr: int) -> Path:
    import numpy as np
    import soundfile as sf

    out_y, out_sr = sf.read(str(packed_out), dtype="float32")
    out_m = out_y.mean(axis=1) if out_y.ndim > 1 else out_y
    scale = out_sr / orig_sr
    canvas_len = int(round(total_samples * scale))
    canvas = np.zeros(canvas_len, dtype=np.float32)
    fade = int(0.025 * out_sr)

    for orig_a, orig_b, pack_a, pack_b in meta:
        pa, pb, oa = int(round(pack_a * scale)), int(round(pack_b * scale)), int(round(orig_a * scale))
        seg = out_m[pa:pb].copy()
        if len(seg) == 0:
            continue
        f_len = min(fade, len(seg) // 4)
        if f_len > 1:
            fi = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, f_len, dtype=np.float32)))
            seg[:f_len] *= fi
            seg[-f_len:] *= fi[::-1]
        end_o = min(canvas_len, oa + len(seg))
        canvas[oa:end_o] += seg[: end_o - oa]

    sf.write(str(dest_wav), canvas, out_sr, subtype="PCM_16")
    return dest_wav


def _apply_envelope_and_gate(
    converted_wav: Path,
    source_wav: Path,
    params: Dict[str, Any],
) -> Path:
    import numpy as np
    import soundfile as sf
    from scipy.ndimage import uniform_filter1d

    open_th = float(params.get("gate_open_threshold", 0.012))
    close_th = float(params.get("gate_close_threshold", 0.006))
    pre_ms = float(params.get("gate_pre_hold_ms", 35.0))
    post_ms = float(params.get("gate_post_hold_ms", 110.0))
    fade_ms = float(params.get("gate_fade_ms", 30.0))
    rms_mix = float(params.get("rms_mix_rate", 0.20))

    conv, csr = sf.read(str(converted_wav), dtype="float32")
    src, ssr = sf.read(str(source_wav), dtype="float32")
    src_m = src.mean(axis=1) if src.ndim > 1 else src
    conv_m = conv.mean(axis=1) if conv.ndim > 1 else conv

    hop_src = max(1, int(ssr * 0.01))
    n_src = len(src_m) // hop_src
    if n_src == 0 or len(conv) == 0:
        return converted_wav

    src_rms = uniform_filter1d(
        np.sqrt(np.mean(src_m[: n_src * hop_src].reshape(n_src, hop_src) ** 2, axis=1)), size=3
    )
    hop_conv = max(1, int(csr * 0.01))
    n_conv = max(1, len(conv_m) // hop_conv)
    conv_rms = uniform_filter1d(
        np.sqrt(np.mean(conv_m[: n_conv * hop_conv].reshape(n_conv, hop_conv) ** 2, axis=1)), size=3
    )

    t_conv = (np.arange(n_conv) + 0.5) * (hop_conv / csr)
    t_src = (np.arange(n_src) + 0.5) * (hop_src / ssr)
    src_aligned = np.interp(t_conv, t_src, src_rms).astype(np.float32)

    # 仅在原唱与当前分段均有实际转换信号的活跃帧上估算缩放比，防止分组推理中其他分段留白的 0 帧把 median 拖成 0 静音
    sing_mask = (src_aligned >= max(open_th * 2.5, 0.03)) & (conv_rms >= 0.005)
    if int(np.sum(sing_mask)) >= 5:
        scale = float(np.median(conv_rms[sing_mask])) / (float(np.median(src_aligned[sing_mask])) + 1e-6)
        src_scaled = src_aligned * scale
        target_rms = np.power(np.maximum(src_scaled, 1e-7), 1.0 - rms_mix) * np.power(
            np.maximum(conv_rms, 1e-7), rms_mix
        )
        gain_env = uniform_filter1d(np.clip(target_rms / (conv_rms + 1e-6), 0.0, 1.8).astype(np.float32), size=5)
    else:
        gain_env = np.ones(n_conv, dtype=np.float32)

    gate = np.zeros(n_conv, dtype=np.float32)
    is_open = False
    for i in range(n_conv):
        v = float(src_aligned[i])
        if not is_open and v >= open_th:
            is_open = True
        elif is_open and v < close_th:
            is_open = False
        if is_open:
            gate[i] = 1.0

    pre_f, post_f = max(0, int(round(pre_ms / 10.0))), max(0, int(round(post_ms / 10.0)))
    if pre_f > 0 or post_f > 0:
        dilated = gate.copy()
        for idx in np.where(gate > 0.5)[0]:
            dilated[max(0, idx - pre_f) : min(n_conv, idx + post_f + 1)] = 1.0
        gate = dilated

    fade_f = max(1, int(round(fade_ms / 10.0)))
    gate = uniform_filter1d(gate, size=fade_f * 2 + 1)
    total_gain = np.interp(
        np.arange(len(conv), dtype=np.float32) / csr, t_conv, (gain_env * gate).astype(np.float32)
    ).astype(np.float32)
    gated = conv * (total_gain[:, None] if conv.ndim > 1 else total_gain)
    sf.write(str(converted_wav), gated.astype(np.float32), csr, subtype="FLOAT")
    return converted_wav


def _run_seedvc_batch(
    source_wav: Path,
    out_wav: Path,
    work_dir: Path,
    character_profile: Dict[str, Any],
    pitch: int,
    params: Dict[str, Any],
    allowed_ranges: Optional[List[Tuple[float, float]]] = None,
) -> Optional[Path]:
    infer_script = SEED_VC_DIR / "inference.py"
    if not infer_script.is_file():
        raise FileNotFoundError(f"未找到 Seed-VC 推理脚本: {infer_script}")

    work_dir.mkdir(parents=True, exist_ok=True)
    ref_raw = resolve_seedvc_ref(
        character_profile,
        ref_key=str(params.get("ref_key", "default")),
        explicit_ref=params.get("ref_path"),
    )
    eff_ref = _prepare_ref_audio(ref_raw, work_dir, max_ref_sec=float(params.get("max_ref_sec", 10.0)))
    ckpt, cfg = resolve_seedvc_finetune(
        character_profile,
        explicit_ckpt=params.get("checkpoint"),
        explicit_cfg=params.get("config"),
    )

    packed_src, seg_meta, total_samples, orig_sr = _pack_active_segments(
        source_wav,
        work_dir,
        vad_threshold=float(params.get("vad_threshold", 0.008)),
        allowed_ranges=allowed_ranges,
    )
    if packed_src is None:
        return None

    steps = int(params["diffusion_steps"])
    cfg_rate = float(params["cfg_rate"])
    print(
        f"[*] [Seed-VC] ref={eff_ref.name} | pitch={pitch:+d} | steps={steps} | "
        f"cfg={cfg_rate} | rms_mix={params.get('rms_mix_rate', 0.20)}"
    )

    hf_cache_f = SEED_VC_DIR / "checkpoints" / "hf_cache"
    hf_cache_f.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / "raw_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(infer_script),
        "--source",
        str(packed_src.resolve()),
        "--target",
        str(eff_ref.resolve()),
        "--output",
        str(out_dir.resolve()),
        "--diffusion-steps",
        str(steps),
        "--inference-cfg-rate",
        str(cfg_rate),
        "--f0-condition",
        "True",
        "--auto-f0-adjust",
        "False",
        "--semi-tone-shift",
        str(pitch),
        "--fp16",
        "True",
    ]
    if ckpt and ckpt.is_file():
        cmd.extend(["--checkpoint", str(ckpt.resolve())])
        if cfg and cfg.is_file():
            cmd.extend(["--config", str(cfg.resolve())])

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache_f)
    env["HF_HUB_CACHE"] = str(hf_cache_f)
    subprocess.run(cmd, cwd=str(SEED_VC_DIR), env=env, check=True)

    wavs = sorted(out_dir.glob("vc_*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wavs:
        wavs = sorted(out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wavs or wavs[0].stat().st_size == 0:
        raise RuntimeError(f"Seed-VC 未在 {out_dir} 生成有效 WAV")

    if seg_meta is not None:
        _unpack_segments(wavs[0], out_wav, seg_meta, total_samples, orig_sr)
    else:
        shutil.move(str(wavs[0]), str(out_wav))

    _apply_envelope_and_gate(out_wav, source_wav, params)
    return out_wav


@CONVERTERS.register("seed_vc")
class SeedVcConverter(ConverterPlugin):
    """Seed-VC 44kHz 唱歌转换插件（全参数 recipe 透传 + 分段参考干声/分组打包推理）"""

    description = "Seed-VC 44kHz 零硬编码转换，支持 sparse/dense 分段参考干声与分段软门控"

    def convert(
        self,
        ctx: JobContext,
        source_wav: Path,
        output_wav: Path,
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        import numpy as np
        import soundfile as sf

        t0 = time.perf_counter()
        log_banner("Stage 2 [音色转换引擎: seed_vc]")

        pitch = int(convert_cfg["pitch"])
        base_params = dict(convert_cfg["params"])
        overrides = convert_cfg.get("section_overrides") or {}
        scoped_ranges = convert_cfg.get("_allowed_ranges")
        work_root = ctx.job_dir / f"seedvc_work_{output_wav.stem}"
        work_root.mkdir(parents=True, exist_ok=True)

        if not overrides or not sections:
            res = _run_seedvc_batch(
                source_wav,
                output_wav,
                work_root,
                character_profile,
                pitch,
                base_params,
                allowed_ranges=scoped_ranges,
            )
            if res is None:
                if scoped_ranges:
                    src_info = sf.info(str(source_wav))
                    sf.write(
                        str(output_wav),
                        np.zeros(src_info.frames, dtype=np.float32),
                        src_info.samplerate,
                        subtype="FLOAT",
                    )
                else:
                    shutil.copy2(source_wav, output_wav)
            print(f"[✓] seed_vc 完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
            return output_wav

        # 按 section type 分组打包推理（每类段落仅加载 1 次模型），再用重叠余弦交叉淡化拼回完整轨道
        grouped_ranges: Dict[str, List[Tuple[float, float]]] = {}
        for sec in sections:
            st = str(sec.get("type", "dense"))
            grouped_ranges.setdefault(st, []).append((float(sec["start_sec"]), float(sec["end_sec"])))

        src_info = sf.info(str(source_wav))
        src_dur = src_info.frames / float(src_info.samplerate) if src_info.samplerate > 0 else None
        out_sr = src_info.samplerate
        cf_sec = 0.08
        pad_for_cf = max(cf_sec, 0.25)
        tracks_by_type: Dict[str, Any] = {}

        for sec_type, ranges in grouped_ranges.items():
            ov = overrides.get(sec_type, {})
            merged = {**base_params, **(ov if isinstance(ov, dict) else {})}
            sec_pitch = int(merged.pop("pitch", pitch))
            sec_wav = work_root / f"group_{sec_type}.wav"
            padded_ranges = pad_and_merge_ranges(ranges, pad_sec=pad_for_cf, max_sec=src_dur)
            print(f"[*] [Seed-VC 分段组: {sec_type}] 共 {len(ranges)} 段")
            res = _run_seedvc_batch(
                source_wav,
                sec_wav,
                work_root / f"batch_{sec_type}",
                character_profile,
                sec_pitch,
                merged,
                allowed_ranges=padded_ranges,
            )
            if res is None:
                continue
            y, sr = sf.read(str(res), dtype="float32")
            ym = y.mean(axis=1) if y.ndim > 1 else y
            out_sr = sr
            tracks_by_type[sec_type] = ym

        if not tracks_by_type:
            shutil.copy2(source_wav, output_wav)
        else:
            canvas = blend_section_tracks(tracks_by_type, sections, out_sr, crossfade_sec=cf_sec)
            sf.write(str(output_wav), canvas.astype(np.float32), out_sr, subtype="FLOAT")

        print(f"[✓] seed_vc 分段转换完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
        return output_wav
