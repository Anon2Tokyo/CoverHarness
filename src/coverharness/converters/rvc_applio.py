#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/rvc_applio.py - RVC Applio v2 零硬编码转换插件

支持：
- KLM 5.0 (44.1kHz) 优先 / KLM 4.9 (48kHz -> 44.1kHz 无损重采样对齐) 回退
- 可选 FCPE F0 提取（默认 hop_length=64，捕捉细微颤音与气声）
- 可注入 _infer_fn 回调供纯 CPU 单元测试
- 单句多 Seed 批量抽卡 convert_phrase_batch
- 保留静音谷时间锚定分段推理与兼容别名 RvcV2Converter ("rvc_v2")
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core.cache import ContentAddressableCache
from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS
from ..schema.character import resolve_rvc_models
from ..schema.config import get_config
from ..schema.manifest import CandidateTake, PhraseSegment
from ..utils.audio import audio_artifact_from_file, log_banner, resample_audio

InferFn = Callable[[Path, Path, Path, Optional[Path], int, Dict[str, Any]], Path]

DEFAULT_VOCODER_VARIANT = "refinegan_klm50_44k"
FALLBACK_VOCODER_VARIANT = "hifigan_klm49_48k"
TARGET_PIPELINE_SR = 44100


def _resolve_applio_dir() -> Path:
    cfg = get_config()
    return cfg._resolve_path(cfg.backends.applio_dir)


def _scalar_params(raw: Dict[str, Any]) -> Dict[str, float | int | str | bool]:
    out: Dict[str, float | int | str | bool] = {}
    for key, val in raw.items():
        if str(key).startswith("_"):
            continue
        if isinstance(val, (bool, int, float, str)):
            out[str(key)] = val
    return out


def _align_wav_to_sr(wav_path: Path, target_sr: int = TARGET_PIPELINE_SR) -> int:
    """若音频采样率与 target_sr 不一致（如 KLM 4.9 输出 48kHz），使用 resample_audio 对齐并写回 FLOAT WAV。"""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(wav_path))
    orig_sr = int(info.samplerate)
    if orig_sr == int(target_sr):
        return orig_sr
    y, sr = sf.read(str(wav_path), dtype="float32")
    y_resamp = resample_audio(y, orig_sr=sr, target_sr=int(target_sr))
    sf.write(str(wav_path), np.asarray(y_resamp, dtype=np.float32), int(target_sr), subtype="FLOAT")
    return orig_sr


def _normalize_rvc_params(params: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(params or {})
    out.setdefault("vocoder_variant", DEFAULT_VOCODER_VARIANT)
    f0_method = str(out.get("f0_method", "rmvpe"))
    out["f0_method"] = f0_method
    if f0_method.lower() == "fcpe" and out.get("hop_length") is None:
        out["hop_length"] = 64
    return out


def _run_applio_infer(
    input_wav: Path,
    output_wav: Path,
    pth_path: Path,
    index_path: Optional[Path],
    pitch: int,
    params: Dict[str, Any],
) -> Path:
    applio_dir = _resolve_applio_dir()
    applio_core = applio_dir / "core.py"
    if not applio_core.is_file():
        raise FileNotFoundError(f"未找到 Applio CLI 入口: {applio_core}")

    norm_params = _normalize_rvc_params(params)
    eff_index_path = str(index_path) if (index_path and index_path.is_file()) else ""
    index_rate = float(norm_params.get("index_rate", 0.5)) if eff_index_path else 0.0
    protect = float(norm_params.get("protect", 0.33))
    volume_envelope = float(norm_params.get("volume_envelope", 0.25))
    f0_method = str(norm_params["f0_method"])
    embedder_model = str(norm_params.get("embedder_model", "contentvec"))
    vocoder_variant = str(norm_params.get("vocoder_variant", DEFAULT_VOCODER_VARIANT))

    formant_shift = bool(norm_params.get("formant_shifting", False))
    formant_qfrency = float(norm_params.get("formant_qfrency", 1.0))
    formant_timbre = float(norm_params.get("formant_timbre", 1.0))

    fmt_str = f" | formant=({formant_qfrency:.2f},{formant_timbre:.2f})" if formant_shift else ""
    hop_str = f" | hop={int(norm_params['hop_length'])}" if norm_params.get("hop_length") is not None else ""
    print(
        f"[*] [RVC Applio] vocoder={vocoder_variant} | pitch={pitch:+d} | f0={f0_method}{hop_str} | "
        f"index_rate={index_rate} | protect={protect} | volume_envelope={volume_envelope}{fmt_str}"
    )
    cmd = [
        sys.executable,
        str(applio_core),
        "infer",
        "--input-path",
        str(Path(input_wav).resolve()),
        "--output-path",
        str(Path(output_wav).resolve()),
        "--pth-path",
        str(Path(pth_path).resolve()),
        "--index-path",
        eff_index_path,
        "--pitch",
        str(pitch),
        "--index-rate",
        str(index_rate),
        "--protect",
        str(protect),
        "--f0-method",
        f0_method,
        "--volume-envelope",
        str(volume_envelope),
        "--export-format",
        "WAV",
        "--embedder-model",
        embedder_model,
    ]
    if formant_shift:
        cmd.extend(
            [
                "--formant-shifting",
                "--formant-qfrency",
                str(formant_qfrency),
                "--formant-timbre",
                str(formant_timbre),
            ]
        )
    if norm_params.get("hop_length") is not None:
        cmd.extend(["--hop-length", str(int(norm_params["hop_length"]))])
    if bool(norm_params.get("split_audio", False)):
        cmd.extend(["--split-audio", "True"])
    if bool(norm_params.get("f0_autotune", False)):
        cmd.extend(
            [
                "--f0-autotune",
                "True",
                "--f0-autotune-strength",
                str(float(norm_params.get("f0_autotune_strength", 0.2))),
            ]
        )

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, cwd=str(applio_dir), env=os.environ.copy(), check=True)
    if not output_wav.is_file() or output_wav.stat().st_size == 0:
        raise RuntimeError(f"Applio CLI 未生成有效输出: {output_wav}")

    if vocoder_variant == FALLBACK_VOCODER_VARIANT:
        _align_wav_to_sr(output_wav, target_sr=TARGET_PIPELINE_SR)
    return output_wav


def _resolve_rvc_paths(
    character_profile: Dict[str, Any],
    ctx: JobContext,
    infer_fn: Optional[InferFn],
) -> Tuple[Path, Optional[Path]]:
    character = str(character_profile.get("character") or ctx.character or "unknown_character")
    if infer_fn is None:
        return resolve_rvc_models(character)
    try:
        return resolve_rvc_models(character)
    except FileNotFoundError:
        base_dir = Path(character_profile.get("_char_dir") or ctx.job_dir)
        return base_dir / "model.pth", None


def _find_valley_split_points(
    src_y: Any,
    src_sr: int,
    start_sec: float,
    end_sec: float,
    max_chunk_sec: float = 35.0,
) -> List[float]:
    """在 [start_sec, end_sec] 内按静音/换气谷底切分为不超过 max_chunk_sec 的锚定子段，消除 Applio 长音频内部窗累积抢拍漂移。"""
    import numpy as np

    dur = end_sec - start_sec
    if dur <= max_chunk_sec + 3.0:
        return [start_sec, end_sec]

    mono = src_y.mean(axis=1) if src_y.ndim > 1 else src_y
    n_total = len(mono)
    hop = max(1, int(round(src_sr * 0.02)))  # 20ms

    points = [start_sec]
    cur = start_sec
    while end_sec - cur > max_chunk_sec + 3.0:
        target = cur + max_chunk_sec * 0.90
        lo_sec = max(cur + 12.0, target - 5.0)
        hi_sec = min(end_sec - 6.0, target + 5.0)
        if hi_sec <= lo_sec + 0.2:
            split_t = min(cur + max_chunk_sec, end_sec - 3.0)
        else:
            i0 = max(0, int(round(lo_sec * src_sr)))
            i1 = min(n_total, int(round(hi_sec * src_sr)))
            seg = mono[i0:i1]
            nf = len(seg) // hop
            if nf >= 3:
                rms = np.sqrt(np.mean(seg[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                k = np.ones(min(5, nf), dtype=np.float32) / min(5, nf)
                sm = np.convolve(rms, k, mode="same")
                best_idx = int(np.argmin(sm))
                split_t = lo_sec + (best_idx + 0.5) * (hop / float(src_sr))
            else:
                split_t = target
        points.append(round(float(split_t), 4))
        cur = float(split_t)
    points.append(end_sec)
    return points


def _infer_anchored_range(
    src_y: Any,
    src_sr: int,
    start_sec: float,
    end_sec: float,
    work_dir: Path,
    tag: str,
    pth_path: Path,
    index_path: Optional[Path],
    pitch: int,
    params: Dict[str, Any],
    max_chunk_sec: float = 35.0,
    pad_sec: float = 1.2,
    infer_fn: Optional[InferFn] = None,
) -> tuple:
    """
    将 [start_sec, end_sec] 自动拆分为 <= max_chunk_sec 的静音谷锚定片段送入 Applio 推理，
    再精确贴回绝对时间网格（避免 Applio 内部 x_max 切片整数帧舍入导致的累积抢拍漂移）。
    返回: (segment_audio_2d, out_sr)
    """
    import numpy as np
    import soundfile as sf

    runner = infer_fn if infer_fn is not None else _run_applio_infer
    norm_params = _normalize_rvc_params(params)
    vocoder_variant = str(norm_params.get("vocoder_variant", DEFAULT_VOCODER_VARIANT))

    total_dur = len(src_y) / float(src_sr) if src_sr > 0 else 0.0
    split_pts = _find_valley_split_points(src_y, src_sr, start_sec, end_sec, max_chunk_sec=max_chunk_sec)
    canvas: Optional[Any] = None
    out_sr = TARGET_PIPELINE_SR if vocoder_variant == FALLBACK_VOCODER_VARIANT else src_sr
    range_dur = max(0.0, end_sec - start_sec)

    for sub_idx in range(len(split_pts) - 1):
        sub_s = split_pts[sub_idx]
        sub_e = split_pts[sub_idx + 1]
        if sub_e - sub_s < 0.05:
            continue
        p0_sec = max(0.0, sub_s - pad_sec)
        p1_sec = min(total_dur, sub_e + pad_sec)
        i0 = max(0, int(round(p0_sec * src_sr)))
        i1 = min(len(src_y), int(round(p1_sec * src_sr)))
        slice_in = work_dir / f"{tag}_sub{sub_idx}_in.wav"
        slice_out = work_dir / f"{tag}_sub{sub_idx}_out.wav"
        sf.write(str(slice_in), src_y[i0:i1].astype(np.float32), src_sr, subtype="FLOAT")

        runner(slice_in, slice_out, pth_path, index_path, pitch, norm_params)
        ov_y, ov_sr = sf.read(str(slice_out), dtype="float32")
        if ov_sr == 48000 or (vocoder_variant == FALLBACK_VOCODER_VARIANT and ov_sr != TARGET_PIPELINE_SR):
            ov_y = resample_audio(ov_y, orig_sr=ov_sr, target_sr=TARGET_PIPELINE_SR)
            ov_sr = TARGET_PIPELINE_SR
        if ov_y.ndim == 1:
            ov_y = ov_y[:, None]

        if canvas is None:
            out_sr = ov_sr
            out_len = max(1, int(round(range_dur * out_sr)))
            canvas = np.zeros((out_len, ov_y.shape[1]), dtype=np.float32)
        elif ov_sr != out_sr:
            ov_y = resample_audio(ov_y, orig_sr=ov_sr, target_sr=out_sr).astype(np.float32)

        trim_head = int(round((sub_s - p0_sec) * out_sr))
        rel_s = max(0, int(round((sub_s - start_sec) * out_sr)))
        rel_e = min(canvas.shape[0], int(round((sub_e - start_sec) * out_sr)))
        seg_len = rel_e - rel_s
        if seg_len <= 0:
            continue

        cf = min(int(round(out_sr * 0.04)), seg_len // 4)
        extra_tail = cf if (sub_idx < len(split_pts) - 2) else 0
        rel_e_ext = min(canvas.shape[0], rel_e + extra_tail)
        ext_len = rel_e_ext - rel_s
        seg = ov_y[trim_head : trim_head + ext_len, : canvas.shape[1]]
        if seg.shape[0] < ext_len:
            seg = np.vstack([seg, np.zeros((ext_len - seg.shape[0], canvas.shape[1]), dtype=np.float32)])

        if sub_idx > 0 and cf > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, cf, dtype=np.float32)))[:, None]
            canvas[rel_s : rel_s + cf] = canvas[rel_s : rel_s + cf] * (1.0 - ramp) + seg[:cf] * ramp
            canvas[rel_s + cf : rel_e_ext] = seg[cf:]
        else:
            canvas[rel_s:rel_e_ext] = seg

    if canvas is None:
        canvas = np.zeros((max(1, int(round(range_dur * src_sr))), 1), dtype=np.float32)
    return canvas, out_sr


@CONVERTERS.register("rvc_applio")
class RvcApplioConverter(ConverterPlugin):
    """RVC Applio 音色转换插件（KLM 5.0 44.1k 优先 / KLM 4.9 48k 自动对齐 / FCPE hop=64 / 单句批量抽卡）"""

    description = "RVC Applio v2 零硬编码转换，支持 KLM 5.0/4.9、FCPE hop=64、锚定分段与批量 Seed 抽卡"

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
        log_banner(f"Stage 2 [音色转换引擎: {self.plugin_name or 'rvc_applio'}]")

        pitch = int(convert_cfg.get("pitch", 0))
        raw_params = dict(convert_cfg.get("params") or {})
        infer_fn: Optional[InferFn] = convert_cfg.get("_infer_fn") or raw_params.pop("_infer_fn", None)
        base_params = _normalize_rvc_params({k: v for k, v in raw_params.items() if k != "_infer_fn"})
        overrides = convert_cfg.get("section_overrides") or {}
        scoped_ranges = convert_cfg.get("_allowed_ranges")
        max_chunk_sec = float(base_params.get("max_chunk_sec", 35.0))
        vocoder_variant = str(base_params.get("vocoder_variant", DEFAULT_VOCODER_VARIANT))

        pth_path, index_path = _resolve_rvc_paths(character_profile, ctx, infer_fn)
        runner = infer_fn if infer_fn is not None else _run_applio_infer

        src_y, src_sr = sf.read(str(source_wav), dtype="float32")
        total_dur = len(src_y) / float(src_sr) if src_sr > 0 else 0.0
        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)

        # 1. 短音频且无分段/局部覆盖：单次直接推理
        if not overrides and not scoped_ranges and total_dur <= max_chunk_sec + 3.0:
            runner(Path(source_wav), output_wav, pth_path, index_path, pitch, base_params)
            out_sr = sf.info(str(output_wav)).samplerate
            if out_sr == 48000 or (vocoder_variant == FALLBACK_VOCODER_VARIANT and out_sr != TARGET_PIPELINE_SR):
                _align_wav_to_sr(output_wav, target_sr=TARGET_PIPELINE_SR)
            print(f"[✓] {self.plugin_name or 'rvc_applio'} 完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
            return output_wav

        work_dir = ctx.job_dir / f"rvc_sections_{output_wav.stem}"
        work_dir.mkdir(parents=True, exist_ok=True)

        # 2. 局部区间模式
        if (not overrides or not sections) and scoped_ranges:
            canvas: Optional[Any] = None
            out_sr = src_sr
            for idx, (s_sec, e_sec) in enumerate(scoped_ranges):
                s_f = max(0.0, float(s_sec))
                e_f = min(total_dur, float(e_sec))
                if e_f - s_f < 0.05:
                    continue
                seg, seg_sr = _infer_anchored_range(
                    src_y,
                    src_sr,
                    s_f,
                    e_f,
                    work_dir,
                    f"scoped_{idx}",
                    pth_path,
                    index_path,
                    pitch,
                    base_params,
                    max_chunk_sec=max_chunk_sec,
                    infer_fn=infer_fn,
                )
                if canvas is None:
                    out_sr = seg_sr
                    canvas = np.zeros((max(1, int(round(total_dur * out_sr))), seg.shape[1]), dtype=np.float32)
                elif seg_sr != out_sr:
                    seg = resample_audio(seg, orig_sr=seg_sr, target_sr=out_sr).astype(np.float32)
                s0 = max(0, int(round(s_f * out_sr)))
                s1 = min(canvas.shape[0], s0 + seg.shape[0])
                canvas[s0:s1] = seg[: s1 - s0]
            if canvas is not None:
                out_arr = canvas[:, 0] if canvas.shape[1] == 1 else canvas
                sf.write(str(output_wav), out_arr.astype(np.float32), out_sr, subtype="FLOAT")
                print(
                    f"[✓] {self.plugin_name or 'rvc_applio'} 局部锚定转换完成 -> {output_wav.name} | "
                    f"耗时: {time.perf_counter() - t0:.2f}s"
                )
                return output_wav

        # 3. 完整轨道模式
        plan: List[Dict[str, Any]] = []
        if overrides and sections:
            cursor = 0.0
            for idx, sec in enumerate(sorted(sections, key=lambda x: float(x.get("start_sec", 0.0)))):
                s_f = max(cursor, float(sec.get("start_sec", 0.0)))
                e_f = min(total_dur, float(sec.get("end_sec", total_dur)))
                if s_f - cursor >= 0.05:
                    plan.append(
                        {"tag": f"gap_{idx}", "start": cursor, "end": s_f, "pitch": pitch, "params": base_params, "label": "base"}
                    )
                if e_f - s_f >= 0.05:
                    st = str(sec.get("type", "base"))
                    ov = overrides.get(st)
                    merged = _normalize_rvc_params({**base_params, **ov} if isinstance(ov, dict) else dict(base_params))
                    sec_pitch = int(merged.pop("pitch", pitch))
                    plan.append(
                        {"tag": f"sec_{idx}_{st}", "start": s_f, "end": e_f, "pitch": sec_pitch, "params": merged, "label": st}
                    )
                cursor = max(cursor, e_f)
            if total_dur - cursor >= 0.05:
                plan.append(
                    {"tag": "tail", "start": cursor, "end": total_dur, "pitch": pitch, "params": base_params, "label": "base"}
                )
        else:
            plan.append(
                {"tag": "full", "start": 0.0, "end": total_dur, "pitch": pitch, "params": base_params, "label": "base"}
            )

        canvas = None
        out_sr = src_sr
        for p_idx, item in enumerate(plan):
            s_f, e_f = float(item["start"]), float(item["end"])
            e_f_ext = min(total_dur, e_f + (0.06 if p_idx < len(plan) - 1 else 0.0))
            print(f"[*] [RVC Applio 锚定推理: {item['label']} {s_f:.1f}s~{e_f:.1f}s]")
            seg, seg_sr = _infer_anchored_range(
                src_y,
                src_sr,
                s_f,
                e_f_ext,
                work_dir,
                str(item["tag"]),
                pth_path,
                index_path,
                int(item["pitch"]),
                dict(item["params"]),
                max_chunk_sec=max_chunk_sec,
                infer_fn=infer_fn,
            )
            if canvas is None:
                out_sr = seg_sr
                canvas = np.zeros((max(1, int(round(total_dur * out_sr))), seg.shape[1]), dtype=np.float32)
            elif seg_sr != out_sr:
                seg = resample_audio(seg, orig_sr=seg_sr, target_sr=out_sr).astype(np.float32)

            s0 = max(0, int(round(s_f * out_sr)))
            s1 = min(canvas.shape[0], int(round(e_f_ext * out_sr)))
            seg_len = s1 - s0
            if seg_len <= 0:
                continue
            if seg.shape[0] < seg_len:
                seg = np.vstack([seg, np.zeros((seg_len - seg.shape[0], canvas.shape[1]), dtype=np.float32)])
            else:
                seg = seg[:seg_len]

            cf = min(int(round(out_sr * 0.06)), seg_len // 4)
            if p_idx > 0 and cf > 1:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, cf, dtype=np.float32)))[:, None]
                canvas[s0 : s0 + cf] = canvas[s0 : s0 + cf] * (1.0 - ramp) + seg[:cf] * ramp
                canvas[s0 + cf : s1] = seg[cf:]
            else:
                canvas[s0:s1] = seg

        if canvas is None:
            raise RuntimeError("rvc_applio 未生成任何有效音频片段")
        out_arr = canvas[:, 0] if canvas.shape[1] == 1 else canvas
        sf.write(str(output_wav), out_arr.astype(np.float32), out_sr, subtype="FLOAT")
        print(
            f"[✓] {self.plugin_name or 'rvc_applio'} 无漂移锚定转换完成 -> {output_wav.name} | "
            f"耗时: {time.perf_counter() - t0:.2f}s"
        )
        return output_wav

    def convert_phrase_batch(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        seeds: List[int],
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        backend: str = "local_4060",
        out_dir: Optional[Path] = None,
        _infer_fn: Optional[InferFn] = None,
    ) -> List[CandidateTake]:
        """对单句 PhraseSegment 按 seeds 批量推理生成多个 CandidateTake（自动将 48kHz 输出对齐至 44100Hz）。"""
        if not seeds:
            return []

        src_artifact = phrase.guide_slice if phrase.guide_slice is not None else phrase.source_slice
        source_wav = Path(src_artifact.uri)
        source_sha256 = str(src_artifact.sha256)

        target_dir = Path(out_dir) if out_dir is not None else (ctx.job_dir / "candidates" / phrase.phrase_id)
        target_dir.mkdir(parents=True, exist_ok=True)

        raw_params = dict(convert_cfg.get("params") or {})
        infer_fn: Optional[InferFn] = _infer_fn or convert_cfg.get("_infer_fn") or raw_params.get("_infer_fn")
        base_params = _normalize_rvc_params({k: v for k, v in raw_params.items() if k != "_infer_fn"})
        pitch = int(convert_cfg.get("pitch", 0))
        sub_persona = str(convert_cfg.get("sub_persona") or base_params.get("sub_persona") or "clean")
        if sub_persona not in ("clean", "belt"):
            sub_persona = "clean"

        vocoder_variant = str(base_params.get("vocoder_variant", DEFAULT_VOCODER_VARIANT))
        pth_path, index_path = _resolve_rvc_paths(character_profile, ctx, infer_fn)
        runner = infer_fn if infer_fn is not None else _run_applio_infer
        character_id = str(character_profile.get("character") or ctx.character or "")

        takes: List[CandidateTake] = []
        for raw_seed in seeds:
            seed = int(raw_seed)
            run_params = {**base_params, "seed": seed, "pitch": pitch, "vocoder_variant": vocoder_variant}
            take_params = _scalar_params(run_params)
            cache_key = ContentAddressableCache.make_key(
                source_sha256=source_sha256,
                engine="rvc_applio",
                sub_persona=sub_persona,
                seed=seed,
                params=take_params,
                character_id=character_id,
            )
            take_id = f"{phrase.phrase_id}_rvc_applio_s{seed}"
            out_wav = target_dir / f"{take_id}.wav"

            runner(source_wav, out_wav, pth_path, index_path, pitch, run_params)
            if not out_wav.is_file() or out_wav.stat().st_size == 0:
                raise RuntimeError(f"rvc_applio 推理未生成有效音频: {out_wav}")

            orig_sr = _align_wav_to_sr(out_wav, target_sr=TARGET_PIPELINE_SR)
            if orig_sr != TARGET_PIPELINE_SR:
                take_params["resampled_from_sr"] = orig_sr

            artifact = audio_artifact_from_file(out_wav)
            takes.append(
                CandidateTake(
                    take_id=take_id,
                    cache_key=cache_key,
                    backend=backend,  # type: ignore[arg-type]
                    engine="rvc_applio",
                    sub_persona=sub_persona,  # type: ignore[arg-type]
                    seed=seed,
                    params=take_params,
                    artifact=artifact,
                )
            )
        return takes


@CONVERTERS.register("rvc_v2")
class RvcV2Converter(RvcApplioConverter):
    """向后兼容别名：指向 RvcApplioConverter（注册名 rvc_v2）。"""

    description = "RVC v2 (Applio CLI) 兼容别名，委托至 rvc_applio 实现"
