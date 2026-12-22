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

from ..schema.character import resolve_seedvc_finetune, resolve_seedvc_ref
from ..schema.config import get_config
from ..utils.audio import log_banner


def _get_seed_vc_dir() -> Path:
    cfg = get_config()
    return cfg._resolve_path(cfg.backends.seed_vc_dir)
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


def _collect_anchor_refs(character_profile: Dict[str, Any]) -> List[Path]:
    """收集角色 metadata.json['refs'] 中所有存在的参考干声路径（去重），供核心声纹球面质心锚定使用。"""
    char_dir_raw = character_profile.get("_char_dir")
    refs = character_profile.get("refs")
    if not char_dir_raw or not isinstance(refs, dict):
        return []
    char_dir = Path(char_dir_raw)
    seen = set()
    out: List[Path] = []
    for key in ("default", "mid", "soft", "belt", "high"):
        rel = refs.get(key)
        if not rel:
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = char_dir / p
        if p.is_file():
            rp = p.resolve()
            if str(rp) not in seen:
                seen.add(str(rp))
                out.append(rp)
    for key, rel in refs.items():
        if key in ("default", "mid", "soft", "belt", "high") or not rel:
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = char_dir / p
        if p.is_file():
            rp = p.resolve()
            if str(rp) not in seen:
                seen.add(str(rp))
                out.append(rp)
    return out


def _run_seedvc_batch(
    source_wav: Path,
    out_wav: Path,
    work_dir: Path,
    character_profile: Dict[str, Any],
    pitch: int,
    params: Dict[str, Any],
    allowed_ranges: Optional[List[Tuple[float, float]]] = None,
) -> Optional[Path]:
    seed_vc_dir = _get_seed_vc_dir()
    infer_script = seed_vc_dir / "inference.py"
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
    use_bridge = bool(params.get("use_scientific_bridge", True))
    anchor_refs = _collect_anchor_refs(character_profile)
    default_alpha = 0.45 if len(anchor_refs) >= 2 else 1.0
    style_alpha = float(params.get("style_blend_alpha", default_alpha))
    f0_cutoff = float(params.get("f0_smooth_cutoff_hz", 10.0))
    f0_glitch = float(params.get("f0_glitch_semitones", 1.5))
    f0_fold_min = float(params.get("f0_fold_min_hz", 0.0))
    f0_fold_max = float(params.get("f0_fold_max_hz", 0.0))
    overlap_frames = int(params.get("overlap_frame_len", 32))

    print(
        f"[*] [Seed-VC] ref={eff_ref.name} | pitch={pitch:+d} | steps={steps} | "
        f"cfg={cfg_rate} | rms_mix={params.get('rms_mix_rate', 0.20)} | "
        f"bridge={use_bridge} (alpha={style_alpha:.2f}, f0_lp={f0_cutoff:.1f}Hz, ov={overlap_frames})"
    )

    hf_cache_f = seed_vc_dir / "checkpoints" / "hf_cache"
    hf_cache_f.mkdir(parents=True, exist_ok=True)
    out_dir = work_dir / "raw_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_bridge:
        bridge_script = Path(__file__).resolve().parent / "seedvc_bridge.py"
        cmd = [
            sys.executable,
            str(bridge_script),
            "--seed-vc-dir",
            str(seed_vc_dir.resolve()),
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
            "--style-blend-alpha",
            str(style_alpha),
            "--f0-smooth-cutoff-hz",
            str(f0_cutoff),
            "--f0-glitch-semitones",
            str(f0_glitch),
            "--f0-fold-min-hz",
            str(f0_fold_min),
            "--f0-fold-max-hz",
            str(f0_fold_max),
            "--overlap-frame-len",
            str(overlap_frames),
        ]
        if anchor_refs and style_alpha < 0.999:
            cmd.append("--anchor-refs")
            cmd.extend([str(p) for p in anchor_refs])
    else:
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
    subprocess.run(cmd, cwd=str(seed_vc_dir), env=env, check=True)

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


def _resolve_phrase_routing_spans(
    ctx: JobContext,
    source_wav: Path,
    character_profile: Dict[str, Any],
    pitch: int,
    allowed_ref_keys: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    获取逐句「F0 × H1-H2」双维参考路由分段（可直接复用 song_profile.json，按当前 pitch 实时重算匹配）。
    返回覆盖整首歌曲的有序区间列表：[{"type": ref_key, "start_sec": ..., "end_sec": ...}, ...]
    """
    import json
    import soundfile as sf

    from ..analyzers.features import analyze_phrase_routing, match_ref_for_acoustic_features
    from ..utils.f0 import extract_f0_contour

    char_ap = (character_profile or {}).get("acoustic_profile") or {}
    refs_prof = char_ap.get("refs_profile") if isinstance(char_ap, dict) else None
    if not isinstance(refs_prof, dict) or not refs_prof:
        return []

    src_info = sf.info(str(source_wav))
    total_dur = src_info.frames / float(src_info.samplerate) if src_info.samplerate > 0 else 0.0
    if total_dur <= 0:
        return []

    phrases: List[Dict[str, Any]] = []
    if ctx.song_profile_path.is_file():
        try:
            prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8-sig"))
            prm = prof.get("phrase_routing_map") or {}
            if isinstance(prm, dict) and prm.get("phrases"):
                phrases = list(prm["phrases"])
        except Exception:
            phrases = []

    if not phrases:
        import librosa
        import numpy as np

        y, sr = sf.read(str(source_wav), dtype="float32")
        ym = y.mean(axis=1).astype(np.float32) if y.ndim > 1 else y.astype(np.float32)
        y22 = librosa.resample(ym, orig_sr=sr, target_sr=22050) if sr != 22050 else ym
        rms22 = librosa.feature.rms(y=y22, frame_length=2048, hop_length=512)[0]
        f0, _conf, _be = extract_f0_contour(ym, sr=sr, fmin=70.0, fmax=1100.0, hop_length=512, target_sr=22050)
        n = min(len(rms22), len(f0))
        rms22, f0 = rms22[:n], f0[:n]
        rth = max(float(np.percentile(rms22, 90)) * 0.12, 0.008) if n > 0 else 0.008
        voiced = (rms22 >= rth) & np.isfinite(f0) & (f0 >= 75.0) & (f0 <= 1050.0)
        prm = analyze_phrase_routing(
            ym,
            sr,
            f0_hz=f0,
            voiced_mask=voiced,
            f0_frame_sec=512.0 / 22050.0,
            target_pitch=pitch,
            character_profile=character_profile,
        )
        phrases = list(prm.get("phrases") or [])

    if not phrases:
        return []

    # 按当前 recipe 实际 pitch 重新计算每句最佳 ref_key（确保手动改 Key 后路由依然精准）
    scale_p = 2.0 ** (float(pitch) / 12.0)
    routed: List[Dict[str, Any]] = []
    for p in phrases:
        s0 = max(0.0, float(p["start_sec"]))
        e0 = min(total_dur, float(p["end_sec"]))
        if e0 <= s0:
            continue
        src_p50 = float(p.get("src_f0_p50_hz") or 0.0)
        src_p90 = float(p.get("src_f0_p90_hz") or 0.0)
        h12 = float(p.get("h1_h2_db", 3.0))
        tilt = float(p.get("spectral_tilt_db_per_oct", -6.0))
        m = match_ref_for_acoustic_features(
            target_f0_p50_hz=src_p50 * scale_p,
            target_f0_p90_hz=src_p90 * scale_p,
            h1_h2_db=h12,
            spectral_tilt_db_per_oct=tilt,
            refs_profile=refs_prof,
            allowed_keys=allowed_ref_keys,
            section_type=str(p.get("section_type")) if p.get("section_type") else None,
        )
        rk = str(m["ref_key"])
        if routed and routed[-1]["type"] == rk:
            routed[-1]["end_sec"] = e0
        else:
            routed.append({"type": rk, "start_sec": s0, "end_sec": e0})

    if not routed:
        return []

    # 将相邻区间的中点自然扩展拼接，覆盖前奏/间奏/尾奏静音谷，确保不裁剪任何气口与句尾
    routed[0]["start_sec"] = 0.0
    for idx in range(len(routed) - 1):
        mid = 0.5 * (routed[idx]["end_sec"] + routed[idx + 1]["start_sec"])
        routed[idx]["end_sec"] = mid
        routed[idx + 1]["start_sec"] = mid
    routed[-1]["end_sec"] = total_dur
    return routed


@CONVERTERS.register("seed_vc")
class SeedVcConverter(ConverterPlugin):
    """Seed-VC 44kHz 唱歌转换插件（全参数 recipe 透传 + 分段参考干声 + 逐句双维自动路由）"""

    description = "Seed-VC 44kHz 零硬编码转换，支持 sparse/dense 分段覆盖及 F0×H1-H2 逐句自动参考路由"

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
        auto_ref_routing = bool(base_params.get("auto_ref_routing", False))
        allowed_refs = base_params.get("auto_ref_allowed_keys")
        ref_overrides = base_params.get("ref_overrides") if isinstance(base_params.get("ref_overrides"), dict) else {}
        overrides = convert_cfg.get("section_overrides") or {}
        scoped_ranges = convert_cfg.get("_allowed_ranges")
        work_root = ctx.job_dir / f"seedvc_work_{output_wav.stem}"
        work_root.mkdir(parents=True, exist_ok=True)

        # 模式 A：声明式 custom_ref_spans 或逐句「F0 × H1-H2」双维自动参考路由（每档参考仅加载 1 次模型）
        custom_ref_spans = base_params.get("custom_ref_spans")
        if (custom_ref_spans or auto_ref_routing) and not scoped_ranges:
            if isinstance(custom_ref_spans, list) and custom_ref_spans:
                routed_spans = [
                    {
                        "type": str(sp.get("ref_key") or sp.get("type") or "default"),
                        "start_sec": float(sp["start_sec"]),
                        "end_sec": float(sp["end_sec"]),
                    }
                    for sp in custom_ref_spans
                    if float(sp.get("end_sec", 0.0)) > float(sp.get("start_sec", 0.0))
                ]
            else:
                routed_spans = _resolve_phrase_routing_spans(
                    ctx=ctx,
                    source_wav=source_wav,
                    character_profile=character_profile,
                    pitch=pitch,
                    allowed_ref_keys=list(allowed_refs) if isinstance(allowed_refs, list) else None,
                )
            if routed_spans:
                grouped_refs: Dict[str, List[Tuple[float, float]]] = {}
                for sp in routed_spans:
                    grouped_refs.setdefault(str(sp["type"]), []).append((float(sp["start_sec"]), float(sp["end_sec"])))

                src_info = sf.info(str(source_wav))
                src_dur = src_info.frames / float(src_info.samplerate) if src_info.samplerate > 0 else None
                out_sr = src_info.samplerate
                cf_sec = float(base_params.get("crossfade_sec", 0.14))
                pad_for_cf = max(cf_sec, 0.25)
                tracks_by_ref: Dict[str, Any] = {}
                print(
                    f"[*] [Seed-VC 双维自动路由] 共 {len(routed_spans)} 个乐句段，"
                    f"归并为 {len(grouped_refs)} 个参考桶: {list(grouped_refs.keys())}"
                )
                for rk, ranges in grouped_refs.items():
                    sec_hint = "sparse" if rk in ("soft", "falsetto") else "dense"
                    sec_ov = overrides.get(sec_hint, {}) if isinstance(overrides.get(sec_hint), dict) else {}
                    rk_ov = ref_overrides.get(rk, {}) if isinstance(ref_overrides.get(rk), dict) else {}
                    merged = {**base_params, **sec_ov, **rk_ov, "ref_key": rk}
                    sec_pitch = int(merged.pop("pitch", pitch))
                    sec_wav = work_root / f"refbucket_{rk}.wav"
                    padded_ranges = pad_and_merge_ranges(ranges, pad_sec=pad_for_cf, max_sec=src_dur)
                    print(f"[*] [Seed-VC 参考桶: {rk}] 共 {len(ranges)} 段 | cfg={merged.get('cfg_rate')}")
                    res = _run_seedvc_batch(
                        source_wav,
                        sec_wav,
                        work_root / f"batch_ref_{rk}",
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
                    tracks_by_ref[rk] = ym

                if not tracks_by_ref:
                    shutil.copy2(source_wav, output_wav)
                else:
                    canvas = blend_section_tracks(tracks_by_ref, routed_spans, out_sr, crossfade_sec=cf_sec)
                    sf.write(str(output_wav), canvas.astype(np.float32), out_sr, subtype="FLOAT")

                print(f"[✓] seed_vc 双维自动路由转换完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
                return output_wav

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
