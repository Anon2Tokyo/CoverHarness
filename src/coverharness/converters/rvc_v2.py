#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/rvc_v2.py - RVC v2 (Applio CLI) 零硬编码转换插件
支持 formant_shift 透传，并对 section_overrides 采用局部切片推理（±1.5s 缓冲，耗时减半）。
"""

import os
import sys
import time
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..character import resolve_rvc_models
from ..env import APPLIO_DIR, log_banner
from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS


def _run_applio_infer(
    input_wav: Path,
    output_wav: Path,
    pth_path: Path,
    index_path: Optional[Path],
    pitch: int,
    params: Dict[str, Any],
) -> Path:
    applio_core = APPLIO_DIR / "core.py"
    if not applio_core.is_file():
        raise FileNotFoundError(f"未找到 Applio CLI 入口: {applio_core}")

    eff_index_path = str(index_path) if (index_path and index_path.is_file()) else ""
    index_rate = float(params["index_rate"]) if eff_index_path else 0.0
    protect = float(params["protect"])
    volume_envelope = float(params["volume_envelope"])
    f0_method = str(params["f0_method"])
    embedder_model = str(params.get("embedder_model", "contentvec"))

    formant_shift = bool(params.get("formant_shifting", False))
    formant_qfrency = float(params.get("formant_qfrency", 1.0))
    formant_timbre = float(params.get("formant_timbre", 1.0))

    fmt_str = f" | formant=({formant_qfrency:.2f},{formant_timbre:.2f})" if formant_shift else ""
    print(
        f"[*] [RVC v2] pitch={pitch:+d} | f0={f0_method} | "
        f"index_rate={index_rate} | protect={protect} | volume_envelope={volume_envelope}{fmt_str}"
    )
    cmd = [
        sys.executable,
        str(applio_core),
        "infer",
        "--input-path",
        str(input_wav.resolve()),
        "--output-path",
        str(output_wav.resolve()),
        "--pth-path",
        str(pth_path.resolve()),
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
    if params.get("hop_length") is not None:
        cmd.extend(["--hop-length", str(int(params["hop_length"]))])
    if bool(params.get("split_audio", False)):
        cmd.extend(["--split-audio", "True"])
    if bool(params.get("f0_autotune", False)):
        cmd.extend(
            [
                "--f0-autotune",
                "True",
                "--f0-autotune-strength",
                str(float(params.get("f0_autotune_strength", 0.2))),
            ]
        )

    subprocess.run(cmd, cwd=str(APPLIO_DIR), env=os.environ.copy(), check=True)
    if not output_wav.is_file() or output_wav.stat().st_size == 0:
        raise RuntimeError(f"Applio CLI 未生成有效输出: {output_wav}")
    return output_wav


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
                # 用 5 帧 (100ms) 平滑能量找真正安静的乐句停顿谷底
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
) -> tuple:
    """
    将 [start_sec, end_sec] 自动拆分为 <= max_chunk_sec 的静音谷锚定片段送入 Applio 推理，
    再精确贴回绝对时间网格（避免 Applio 内部 x_max 切片整数帧舍入导致的 -45ms 累积抢拍漂移）。
    返回: (segment_audio_2d, out_sr)
    """
    import librosa
    import numpy as np
    import soundfile as sf

    total_dur = len(src_y) / float(src_sr) if src_sr > 0 else 0.0
    split_pts = _find_valley_split_points(src_y, src_sr, start_sec, end_sec, max_chunk_sec=max_chunk_sec)
    canvas: Optional[Any] = None
    out_sr = src_sr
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

        _run_applio_infer(slice_in, slice_out, pth_path, index_path, pitch, params)
        ov_y, ov_sr = sf.read(str(slice_out), dtype="float32")
        if ov_y.ndim == 1:
            ov_y = ov_y[:, None]

        if canvas is None:
            out_sr = ov_sr
            out_len = max(1, int(round(range_dur * out_sr)))
            canvas = np.zeros((out_len, ov_y.shape[1]), dtype=np.float32)
        elif ov_sr != out_sr:
            ov_y = np.stack(
                [librosa.resample(ov_y[:, c], orig_sr=ov_sr, target_sr=out_sr) for c in range(ov_y.shape[1])],
                axis=1,
            ).astype(np.float32)

        trim_head = int(round((sub_s - p0_sec) * out_sr))
        rel_s = max(0, int(round((sub_s - start_sec) * out_sr)))
        rel_e = min(canvas.shape[0], int(round((sub_e - start_sec) * out_sr)))
        seg_len = rel_e - rel_s
        if seg_len <= 0:
            continue

        # 尾部多留 cf 样本重叠，保证与下一子段在静音谷做真重叠余弦交叉淡化（无 V-dip 音量凹陷）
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


@CONVERTERS.register("rvc_v2")
class RvcV2Converter(ConverterPlugin):
    """RVC v2 / Applio CLI 音色转换插件（全参数 + formant_shift + 无漂移静音谷锚定分段转换）"""

    description = "RVC v2 (Applio CLI) 零硬编码转换，支持 formant_shift、分段覆盖与静音谷时间锚定无漂移推理"

    def convert(
        self,
        ctx: JobContext,
        source_wav: Path,
        output_wav: Path,
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        import librosa
        import numpy as np
        import soundfile as sf

        t0 = time.perf_counter()
        log_banner("Stage 2 [音色转换引擎: rvc_v2]")

        character = character_profile["character"]
        pth_path, index_path = resolve_rvc_models(character)
        pitch = int(convert_cfg["pitch"])
        base_params = dict(convert_cfg["params"])
        overrides = convert_cfg.get("section_overrides") or {}
        scoped_ranges = convert_cfg.get("_allowed_ranges")
        max_chunk_sec = float(base_params.get("max_chunk_sec", 35.0))

        src_y, src_sr = sf.read(str(source_wav), dtype="float32")
        total_dur = len(src_y) / float(src_sr) if src_sr > 0 else 0.0

        # 1. 短音频且无分段/局部覆盖：单次直接推理
        if not overrides and not scoped_ranges and total_dur <= max_chunk_sec + 3.0:
            _run_applio_infer(source_wav, output_wav, pth_path, index_path, pitch, base_params)
            print(f"[✓] rvc_v2 完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
            return output_wav

        work_dir = ctx.job_dir / f"rvc_sections_{output_wav.stem}"
        work_dir.mkdir(parents=True, exist_ok=True)

        # 2. 局部区间模式（例如 hybrid_router 或 span_overrides 传入 _allowed_ranges）
        if (not overrides or not sections) and scoped_ranges:
            canvas: Optional[Any] = None
            out_sr = src_sr
            for idx, (s_sec, e_sec) in enumerate(scoped_ranges):
                s_f = max(0.0, float(s_sec))
                e_f = min(total_dur, float(e_sec))
                if e_f - s_f < 0.05:
                    continue
                seg, seg_sr = _infer_anchored_range(
                    src_y, src_sr, s_f, e_f, work_dir, f"scoped_{idx}",
                    pth_path, index_path, pitch, base_params, max_chunk_sec=max_chunk_sec,
                )
                if canvas is None:
                    out_sr = seg_sr
                    canvas = np.zeros((max(1, int(round(total_dur * out_sr))), seg.shape[1]), dtype=np.float32)
                elif seg_sr != out_sr:
                    seg = np.stack(
                        [librosa.resample(seg[:, c], orig_sr=seg_sr, target_sr=out_sr) for c in range(seg.shape[1])],
                        axis=1,
                    ).astype(np.float32)
                s0 = max(0, int(round(s_f * out_sr)))
                s1 = min(canvas.shape[0], s0 + seg.shape[0])
                canvas[s0:s1] = seg[: s1 - s0]
            if canvas is not None:
                out_arr = canvas[:, 0] if canvas.shape[1] == 1 else canvas
                sf.write(str(output_wav), out_arr.astype(np.float32), out_sr, subtype="FLOAT")
                print(f"[✓] rvc_v2 局部锚定转换完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
                return output_wav

        # 3. 完整轨道模式（无覆盖超长音频，或带 section_overrides 的分段无冗余锚定推理）
        plan: List[Dict[str, Any]] = []
        if overrides and sections:
            cursor = 0.0
            for idx, sec in enumerate(sorted(sections, key=lambda x: float(x.get("start_sec", 0.0)))):
                s_f = max(cursor, float(sec.get("start_sec", 0.0)))
                e_f = min(total_dur, float(sec.get("end_sec", total_dur)))
                if s_f - cursor >= 0.05:
                    plan.append({"tag": f"gap_{idx}", "start": cursor, "end": s_f, "pitch": pitch, "params": base_params, "label": "base"})
                if e_f - s_f >= 0.05:
                    st = str(sec.get("type", "base"))
                    ov = overrides.get(st)
                    merged = {**base_params, **ov} if isinstance(ov, dict) else dict(base_params)
                    sec_pitch = int(merged.pop("pitch", pitch))
                    plan.append({"tag": f"sec_{idx}_{st}", "start": s_f, "end": e_f, "pitch": sec_pitch, "params": merged, "label": st})
                cursor = max(cursor, e_f)
            if total_dur - cursor >= 0.05:
                plan.append({"tag": "tail", "start": cursor, "end": total_dur, "pitch": pitch, "params": base_params, "label": "base"})
        else:
            plan.append({"tag": "full", "start": 0.0, "end": total_dur, "pitch": pitch, "params": base_params, "label": "base"})

        canvas = None
        out_sr = src_sr
        for p_idx, item in enumerate(plan):
            s_f, e_f = float(item["start"]), float(item["end"])
            # 尾部预留 60ms 重叠上下文供与下一段落真重叠交叉淡化
            e_f_ext = min(total_dur, e_f + (0.06 if p_idx < len(plan) - 1 else 0.0))
            print(f"[*] [RVC v2 锚定推理: {item['label']} {s_f:.1f}s~{e_f:.1f}s]")
            seg, seg_sr = _infer_anchored_range(
                src_y, src_sr, s_f, e_f_ext, work_dir, str(item["tag"]),
                pth_path, index_path, int(item["pitch"]), dict(item["params"]),
                max_chunk_sec=max_chunk_sec,
            )
            if canvas is None:
                out_sr = seg_sr
                canvas = np.zeros((max(1, int(round(total_dur * out_sr))), seg.shape[1]), dtype=np.float32)
            elif seg_sr != out_sr:
                seg = np.stack(
                    [librosa.resample(seg[:, c], orig_sr=seg_sr, target_sr=out_sr) for c in range(seg.shape[1])],
                    axis=1,
                ).astype(np.float32)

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
            raise RuntimeError("rvc_v2 未生成任何有效音频片段")
        out_arr = canvas[:, 0] if canvas.shape[1] == 1 else canvas
        sf.write(str(output_wav), out_arr.astype(np.float32), out_sr, subtype="FLOAT")
        print(f"[✓] rvc_v2 无漂移锚定转换完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
        return output_wav
