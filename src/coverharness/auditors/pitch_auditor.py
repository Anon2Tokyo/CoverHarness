#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/pitch_auditor.py - 转换后 F0 音准与八度跳变定位质检插件
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _to_mono
from ..utils.f0 import extract_f0_contour
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


def _extract_clean_f0(y_22k, sr: int = 22050, fmin: float = 70.0, fmax: float = 1150.0):
    """通过统一高精度 F0 层提取基频轨迹，同时返回 RMS、频谱平坦度与过零率用于过滤清音/气声。"""
    import librosa
    import numpy as np

    f0_smooth, _conf, backend = extract_f0_contour(
        y_22k, sr=sr, fmin=fmin, fmax=fmax, hop_length=512, target_sr=22050
    )
    rms = librosa.feature.rms(y=y_22k, frame_length=2048, hop_length=512)[0]
    flat = librosa.feature.spectral_flatness(y=y_22k, n_fft=2048, hop_length=512)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y_22k, frame_length=2048, hop_length=512)[0]
    n = min(len(f0_smooth), len(rms), len(flat), len(zcr))
    return (
        f0_smooth[:n].astype(np.float32),
        rms[:n].astype(np.float32),
        flat[:n].astype(np.float32),
        zcr[:n].astype(np.float32),
        backend,
    )


@AUDITORS.register("pitch_f0_auditor")
class PitchF0Auditor(AuditorPlugin):
    """对比转换干声与原唱（叠加目标 pitch）的 F0 轨迹，量化音分误差并定位跑调/八度跳变区间"""

    description = "F0 音准质检：计算全曲音分 RMSE、跑调帧占比，并精确定位八度跳变/劈音时间段"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import librosa
        import numpy as np
        import soundfile as sf

        conv_path = Path(targets["converted_wav"])
        src_path = Path(targets.get("source_wav", ctx.clean_vocals_wav))
        cfg = params or {}
        pitch_semi = int(targets.get("pitch", cfg.get("pitch", 0)))
        off_pitch_cents = float(cfg.get("off_pitch_cents", 40.0))
        max_off_pitch_pct = float(cfg.get("max_off_pitch_pct", 12.0))
        max_rmse_cents = float(cfg.get("max_rmse_cents", 45.0))

        conv_y, csr = sf.read(str(conv_path), dtype="float32")
        src_y, ssr = sf.read(str(src_path), dtype="float32")
        conv_m = librosa.resample(_to_mono(conv_y), orig_sr=csr, target_sr=22050) if csr != 22050 else _to_mono(conv_y)
        src_m = librosa.resample(_to_mono(src_y), orig_sr=ssr, target_sr=22050) if ssr != 22050 else _to_mono(src_y)

        n = min(len(conv_m), len(src_m))
        conv_m, src_m = conv_m[:n], src_m[:n]
        if n < 4096:
            return {"passed": True, "warnings": [], "metrics": {"skipped": "音频过短无法评估 F0"}}

        src_f0, src_rms, src_flat, src_zcr, f0_backend = _extract_clean_f0(src_m, sr=22050)
        conv_f0, conv_rms, conv_flat, conv_zcr, _ = _extract_clean_f0(conv_m, sr=22050)
        nf = min(len(src_f0), len(conv_f0))
        src_f0, src_rms, src_flat, src_zcr = src_f0[:nf], src_rms[:nf], src_flat[:nf], src_zcr[:nf]
        conv_f0, conv_rms, conv_flat, conv_zcr = conv_f0[:nf], conv_rms[:nf], conv_flat[:nf], conv_zcr[:nf]

        src_th = max(float(np.percentile(src_rms, 90)) * 0.16, 0.01)
        conv_th = max(float(np.percentile(conv_rms, 90)) * 0.16, 0.01)
        voiced = (
            (src_rms >= src_th)
            & (conv_rms >= conv_th)
            & (src_flat < 0.15)
            & (conv_flat < 0.15)
            & (src_zcr < 0.22)
            & (conv_zcr < 0.22)
            & np.isfinite(src_f0)
            & np.isfinite(conv_f0)
            & (src_f0 >= 75.0)
            & (src_f0 <= 1050.0)
            & (conv_f0 >= 75.0)
            & (conv_f0 <= 1120.0)
        )

        if int(voiced.sum()) < 10:
            return {"passed": True, "warnings": [], "metrics": {"skipped": "有效有声帧不足"}}

        # 支持按段落/span_overrides 的分段目标音高校验（不再强行假设全曲单一 pitch）
        frame_sec = 512.0 / 22050.0
        frame_pitch = np.full(nf, float(pitch_semi), dtype=np.float32)
        pitch_schedule = targets.get("pitch_schedule") or []
        for item in pitch_schedule:
            if not isinstance(item, dict):
                continue
            f0_i = max(0, int(round(float(item.get("start_sec", 0.0)) / frame_sec)))
            f1_i = min(nf, int(round(float(item.get("end_sec", 0.0)) / frame_sec)))
            if f1_i > f0_i and "pitch" in item:
                frame_pitch[f0_i:f1_i] = float(item["pitch"])

        expected_f0 = src_f0 * (2.0 ** (frame_pitch / 12.0))
        cents_err = np.zeros(nf, dtype=np.float32)
        cents_err[voiced] = 1200.0 * np.log2(np.maximum(conv_f0[voiced], 1e-3) / np.maximum(expected_f0[voiced], 1e-3))

        v_err = cents_err[voiced]
        abs_v_err = np.abs(v_err)
        rmse_cents = round(float(np.sqrt(np.mean(v_err ** 2))), 2)
        median_abs_cents = round(float(np.median(abs_v_err)), 2)
        off_pitch_pct = round(float(np.mean(abs_v_err > off_pitch_cents) * 100.0), 2)

        # 定位持续 >= 0.12s 的八度跳变 (>= 950 cents) 或严重跑调 (>= 150 cents) 区间
        min_frames = max(3, int(round(0.12 / frame_sec)))
        jump_mask = voiced & (np.abs(cents_err) >= 950.0)
        severe_mask = voiced & (np.abs(cents_err) >= 150.0) & (~jump_mask)

        def _collect_spans(mask, span_type: str) -> List[Dict[str, Any]]:
            spans: List[Dict[str, Any]] = []
            start = None
            for i, flag in enumerate(mask):
                if flag and start is None:
                    start = i
                elif not flag and start is not None:
                    if i - start >= min_frames:
                        spans.append(
                            {
                                "start_sec": round(start * frame_sec, 2),
                                "end_sec": round(i * frame_sec, 2),
                                "mean_cents_err": round(float(np.mean(cents_err[start:i])), 1),
                                "type": span_type,
                            }
                        )
                    start = None
            if start is not None and (nf - start) >= min_frames:
                spans.append(
                    {
                        "start_sec": round(start * frame_sec, 2),
                        "end_sec": round(nf * frame_sec, 2),
                        "mean_cents_err": round(float(np.mean(cents_err[start:nf])), 1),
                        "type": span_type,
                    }
                )
            return spans

        octave_jump_spans = _collect_spans(jump_mask, "octave_jump")
        severe_drift_spans = _collect_spans(severe_mask, "severe_pitch_drift")

        engine = str(targets.get("engine") or (targets.get("convert_cfg") or {}).get("engine") or "").lower()
        is_seedvc = engine == "seed_vc"
        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        if octave_jump_spans:
            warnings.append(
                f"检测到 {len(octave_jump_spans)} 处疑似八度跳变/劈音区间（如 {octave_jump_spans[0]['start_sec']}s~"
                f"{octave_jump_spans[0]['end_sec']}s），建议对局部段落通过 span_overrides 更换参考或重跑修复"
            )
            repair_hints.append(
                {
                    "param_path": "convert.span_overrides",
                    "action": "add_span_patch",
                    "suggested_delta": (
                        {"diffusion_steps": 50, "cfg_rate": 0.62}
                        if is_seedvc
                        else {"f0_method": "crepe", "index_rate": 0.25}
                    ),
                    "bounds": [0.50, 0.80] if is_seedvc else [0.15, 0.45],
                    "reason": (
                        f"检测到 {len(octave_jump_spans)} 处八度跳变区间，建议用 convert.span_overrides 局部提高 diffusion_steps 或切换匹配该音高的 ref_key"
                        if is_seedvc
                        else f"检测到 {len(octave_jump_spans)} 处八度跳变区间，建议用 convert.span_overrides 局部切换 f0_method 或引擎"
                    ),
                    "spans": [{"start_sec": s["start_sec"], "end_sec": s["end_sec"]} for s in octave_jump_spans[:5]],
                }
            )
        if off_pitch_pct > max_off_pitch_pct:
            warnings.append(
                f"跑调帧占比 {off_pitch_pct:.1f}% 超过阈值 {max_off_pitch_pct:.1f}% (|误差| > {off_pitch_cents:.0f} cents)，"
                f"建议检查移调 Key 是否超出角色舒适音域"
            )
            repair_hints.append(
                {
                    "param_path": "convert.pitch",
                    "action": "review_key_alignment",
                    "suggested_delta": 0,
                    "bounds": [-12, 12],
                    "reason": f"跑调帧占比 {off_pitch_pct:.1f}% 偏高，核对 song_profile.pitch_profile.low_register_relief_pitch",
                    "spans": [{"start_sec": s["start_sec"], "end_sec": s["end_sec"]} for s in severe_drift_spans[:5]],
                }
            )
        if rmse_cents > max_rmse_cents and not octave_jump_spans:
            warnings.append(
                f"全曲 F0 音分 RMSE={rmse_cents:.1f} cents 偏高 (阈值 <= {max_rmse_cents:.1f} cents)"
            )
            repair_hints.append(
                {
                    "param_path": "convert.params.f0_smooth_cutoff_hz" if is_seedvc else "convert.params.f0_method",
                    "action": "set",
                    "suggested_delta": 10.0 if is_seedvc else "rmvpe",
                    "bounds": [8.0, 12.0] if is_seedvc else ["rmvpe", "crepe", "swiftf0"],
                    "reason": (
                        f"全曲 F0 RMSE={rmse_cents:.1f} cents 偏高，建议确认开启科学桥接生理 F0 滤波 (f0_smooth_cutoff_hz=10.0) 与合理 diffusion_steps"
                        if is_seedvc
                        else f"全曲 F0 RMSE={rmse_cents:.1f} cents 偏高，建议核对音高提取后端"
                    ),
                    "spans": [],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "f0_backend": f0_backend,
                "target_pitch_semitones": pitch_semi,
                "pitch_rmse_cents": rmse_cents,
                "median_abs_cents": median_abs_cents,
                "off_pitch_frame_pct": off_pitch_pct,
                "octave_jump_spans": octave_jump_spans,
                "severe_drift_spans": severe_drift_spans,
            },
        }
