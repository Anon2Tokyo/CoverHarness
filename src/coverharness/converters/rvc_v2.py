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


@CONVERTERS.register("rvc_v2")
class RvcV2Converter(ConverterPlugin):
    """RVC v2 / Applio CLI 音色转换插件（全参数 + formant_shift + 局部切片提速分段转换）"""

    description = "RVC v2 (Applio CLI) 零硬编码转换，支持 formant_shift 与局部切片提速分段覆盖"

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
        log_banner("Stage 2 [音色转换引擎: rvc_v2]")

        character = character_profile["character"]
        pth_path, index_path = resolve_rvc_models(character)
        pitch = int(convert_cfg["pitch"])
        base_params = dict(convert_cfg["params"])
        overrides = convert_cfg.get("section_overrides") or {}
        scoped_ranges = convert_cfg.get("_allowed_ranges")

        if not overrides or not sections:
            if scoped_ranges:
                src_y, src_sr = sf.read(str(source_wav), dtype="float32")
                total_dur = len(src_y) / float(src_sr) if src_sr > 0 else 0.0
                active_dur = sum(max(0.0, float(e) - float(s)) for s, e in scoped_ranges)
                # 仅当目标区间占全曲 < 75% 时执行按段切片推理，否则直接整轨 1 次推理更省进程启动开销
                if total_dur > 0 and active_dur < total_dur * 0.75:
                    import librosa

                    work_dir = ctx.job_dir / f"rvc_scoped_{output_wav.stem}"
                    work_dir.mkdir(parents=True, exist_ok=True)
                    pad_sec = 1.5
                    canvas: Optional[Any] = None
                    out_sr = src_sr
                    for idx, (s_sec, e_sec) in enumerate(scoped_ranges):
                        p0_sec = max(0.0, float(s_sec) - pad_sec)
                        p1_sec = min(total_dur, float(e_sec) + pad_sec)
                        if p1_sec - p0_sec < 0.2:
                            continue
                        slice_in = work_dir / f"scoped_{idx}_in.wav"
                        slice_out = work_dir / f"scoped_{idx}_out.wav"
                        sf.write(
                            str(slice_in),
                            src_y[int(round(p0_sec * src_sr)) : int(round(p1_sec * src_sr))],
                            src_sr,
                            subtype="FLOAT",
                        )
                        _run_applio_infer(slice_in, slice_out, pth_path, index_path, pitch, base_params)
                        ov_y, ov_sr = sf.read(str(slice_out), dtype="float32")
                        if canvas is None:
                            out_sr = ov_sr
                            out_len = int(round(total_dur * out_sr))
                            canvas = (
                                np.zeros((out_len, ov_y.shape[1]), dtype=np.float32)
                                if ov_y.ndim > 1
                                else np.zeros(out_len, dtype=np.float32)
                            )
                        elif ov_sr != out_sr:
                            if ov_y.ndim == 1:
                                ov_y = librosa.resample(ov_y, orig_sr=ov_sr, target_sr=out_sr)
                            else:
                                ov_y = np.stack(
                                    [librosa.resample(ov_y[:, c], orig_sr=ov_sr, target_sr=out_sr) for c in range(ov_y.shape[1])],
                                    axis=1,
                                )
                        trim_head = int(round((float(s_sec) - p0_sec) * out_sr))
                        s0 = max(0, int(round(float(s_sec) * out_sr)))
                        s1 = min(int(canvas.shape[0]), int(round(float(e_sec) * out_sr)))
                        seg_len = s1 - s0
                        if seg_len <= 0:
                            continue
                        seg = ov_y[trim_head : trim_head + seg_len]
                        if seg.shape[0] < seg_len:
                            pad_shape = (seg_len - seg.shape[0],) + seg.shape[1:]
                            seg = np.concatenate([seg, np.zeros(pad_shape, dtype=np.float32)], axis=0)
                        canvas[s0:s1] = seg
                    if canvas is not None:
                        sf.write(str(output_wav), canvas.astype(np.float32), out_sr, subtype="FLOAT")
                        print(f"[✓] rvc_v2 局部区间转换完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
                        return output_wav

            _run_applio_infer(source_wav, output_wav, pth_path, index_path, pitch, base_params)
            print(f"[✓] rvc_v2 完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
            return output_wav

        work_dir = ctx.job_dir / f"rvc_sections_{output_wav.stem}"
        work_dir.mkdir(parents=True, exist_ok=True)
        base_out = work_dir / "base.wav"
        _run_applio_infer(source_wav, base_out, pth_path, index_path, pitch, base_params)

        src_y, src_sr = sf.read(str(source_wav), dtype="float32")
        base_y, out_sr = sf.read(str(base_out), dtype="float32")
        if base_y.ndim == 1:
            base_y = base_y[:, None]
        result = base_y.copy()
        n_out = base_y.shape[0]
        n_src = src_y.shape[0]
        cf = max(1, int(round(out_sr * 0.08)))
        pad_sec = 1.5

        for idx, sec in enumerate(sections):
            st = sec.get("type")
            ov = overrides.get(st)
            if not isinstance(ov, dict):
                continue
            s_sec = float(sec["start_sec"])
            e_sec = float(sec["end_sec"])
            if e_sec - s_sec < 0.5:
                continue

            # 仅切出当前覆盖段（前后各留 1.5s 上下文防边界毛刺）送入 Applio 推理，耗时大幅缩短
            p0_sec = max(0.0, s_sec - pad_sec)
            p1_sec = min(n_src / src_sr, e_sec + pad_sec)
            src_slice = src_y[int(round(p0_sec * src_sr)) : int(round(p1_sec * src_sr))]
            slice_in = work_dir / f"slice_{idx}_{st}_in.wav"
            slice_out = work_dir / f"slice_{idx}_{st}_out.wav"
            sf.write(str(slice_in), src_slice, src_sr, subtype="PCM_16")

            merged = {**base_params, **ov}
            sec_pitch = int(merged.pop("pitch", pitch))
            print(f"[*] [RVC v2 局部切片覆盖: {st} {s_sec:.1f}s~{e_sec:.1f}s]")
            _run_applio_infer(slice_in, slice_out, pth_path, index_path, sec_pitch, merged)

            ov_y, ov_sr = sf.read(str(slice_out), dtype="float32")
            if ov_sr != out_sr:
                import librosa

                if ov_y.ndim == 1:
                    ov_y = librosa.resample(ov_y, orig_sr=ov_sr, target_sr=out_sr)
                else:
                    ov_y = np.stack(
                        [librosa.resample(ov_y[:, c], orig_sr=ov_sr, target_sr=out_sr) for c in range(ov_y.shape[1])],
                        axis=1,
                    )
                ov_sr = out_sr
            if ov_y.ndim == 1:
                ov_y = ov_y[:, None]
            trim_head = int(round((s_sec - p0_sec) * ov_sr))
            s0 = max(0, int(round(s_sec * out_sr)))
            s1 = min(n_out, int(round(e_sec * out_sr)))
            seg_len = s1 - s0
            seg = ov_y[trim_head : trim_head + seg_len, : base_y.shape[1]]
            if seg.shape[0] < seg_len:
                seg = np.vstack([seg, np.zeros((seg_len - seg.shape[0], seg.shape[1]), dtype=np.float32)])

            mask = np.ones(seg_len, dtype=np.float32)
            f_len = min(cf, seg_len // 4)
            if f_len > 1:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, f_len, dtype=np.float32)))
                if s0 > 0:
                    mask[:f_len] = ramp
                if s1 < n_out:
                    mask[-f_len:] = ramp[::-1]
            m = mask[:, None]
            result[s0:s1] = result[s0:s1] * (1.0 - m) + seg * m

        out_arr = result[:, 0] if result.shape[1] == 1 else result
        sf.write(str(output_wav), out_arr.astype(np.float32), out_sr, subtype="FLOAT")
        print(f"[✓] rvc_v2 分段切片转换完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
        return output_wav
