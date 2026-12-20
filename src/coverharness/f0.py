#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/f0.py - 统一高精度基频 (F0) 提取、八度毛刺抑制与颤音分析层

分级后端策略（优雅降级，零强依赖）：
  1. swift_f0（若环境已安装，CPU ~180x 实时，显式优化八度准确率 OA）
  2. yin_octave_guarded（默认零新增依赖：22.05kHz YIN + 活跃帧孤立八度跳变中值抑制）
  3. pyin（显式请求时可用）
"""

from typing import Any, Dict, Tuple


def _suppress_isolated_octave_glitches(f0, voiced_hint):
    """对孤立的 1-2 帧 ±12 半音（八度）YIN 跳变毛刺做局部中值修复，保留真实旋律与长滑音。"""
    import numpy as np
    from scipy.ndimage import median_filter

    arr = f0.astype(np.float32, copy=True)
    n = len(arr)
    if n < 5:
        return arr

    # 先在全局有效频段内用 5 帧中值作参考基准，仅修正孤立跳变 >= 10.5 半音的单/双帧毛刺
    med5 = median_filter(arr, size=5)
    valid = voiced_hint & np.isfinite(arr) & (arr > 30.0) & np.isfinite(med5) & (med5 > 30.0)
    if np.any(valid):
        semi_diff = np.zeros(n, dtype=np.float32)
        semi_diff[valid] = np.abs(12.0 * np.log2(arr[valid] / med5[valid]))
        glitches = valid & (semi_diff >= 10.5)
        arr[glitches] = med5[glitches]

    return median_filter(arr, size=3).astype(np.float32)


_SWIFTF0_DETECTOR = None


def _get_swiftf0_detector():
    global _SWIFTF0_DETECTOR
    if _SWIFTF0_DETECTOR is None:
        from swift_f0 import SwiftF0  # type: ignore

        _SWIFTF0_DETECTOR = SwiftF0()
    return _SWIFTF0_DETECTOR


def extract_f0_contour(
    y_mono,
    sr: int,
    fmin: float = 70.0,
    fmax: float = 1150.0,
    hop_length: int = 512,
    target_sr: int = 22050,
    prefer_backend: str = "auto",
) -> Tuple[Any, Any, str]:
    """
    提取统一时间网格（target_sr / hop_length）上的基频轨迹与置信度。
    返回: (f0_hz, confidence_0_to_1, backend_name)
    """
    import librosa
    import numpy as np

    y_work = librosa.resample(y_mono, orig_sr=sr, target_sr=target_sr) if sr != target_sr else y_mono.astype(np.float32)
    rms = librosa.feature.rms(y=y_work, frame_length=2048, hop_length=hop_length)[0]
    n_frames = len(rms)
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), "empty"

    frame_times = np.arange(n_frames, dtype=np.float32) * (hop_length / float(target_sr))
    rms_th = max(float(np.percentile(rms, 90)) * 0.12, 0.008)
    voiced_hint = rms >= rms_th

    # 1. 优先尝试可选 SwiftF0（兼容 v0.3+ detect() 与旧版 detect_from_array()）
    if prefer_backend in ("auto", "swift_f0"):
        try:
            detector = _get_swiftf0_detector()
            y_16k = librosa.resample(y_mono, orig_sr=sr, target_sr=16000) if sr != 16000 else y_mono.astype(np.float32)
            if hasattr(detector, "detect"):
                res = detector.detect(y_16k, 16000, fmin=fmin, fmax=fmax)
            else:
                res = detector.detect_from_array(y_16k, 16000)
            t_sw = np.asarray(res.timestamps, dtype=np.float32)
            p_sw = np.asarray(res.pitch_hz, dtype=np.float32)
            c_sw = np.asarray(res.confidence, dtype=np.float32)
            if len(t_sw) >= 2:
                f0_interp = np.interp(frame_times, t_sw, p_sw).astype(np.float32)
                conf_interp = np.interp(frame_times, t_sw, c_sw).astype(np.float32)
                return f0_interp, conf_interp, "swift_f0"
        except Exception:
            if prefer_backend == "swift_f0":
                pass  # 优雅降级到内置抗八度 YIN

    # 2. 可选 pYIN
    if prefer_backend == "pyin":
        try:
            f0_pyin, voiced_flag, voiced_probs = librosa.pyin(
                y_work, fmin=fmin, fmax=fmax, sr=target_sr, frame_length=2048, hop_length=hop_length
            )
            m = min(len(f0_pyin), n_frames)
            f0_arr = np.nan_to_num(f0_pyin[:m], nan=0.0).astype(np.float32)
            prob_arr = np.nan_to_num(voiced_probs[:m], nan=0.0).astype(np.float32)
            return f0_arr, prob_arr, "pyin"
        except Exception:
            pass

    # 3. 默认高精度抗八度 YIN（快、零额外依赖）
    f0_raw = librosa.yin(y_work, fmin=fmin, fmax=fmax, sr=target_sr, frame_length=2048, hop_length=hop_length)
    m = min(len(f0_raw), n_frames)
    f0_raw = f0_raw[:m].astype(np.float32)
    f0_clean = _suppress_isolated_octave_glitches(f0_raw, voiced_hint[:m])
    conf = (voiced_hint[:m] & np.isfinite(f0_clean) & (f0_clean >= fmin) & (f0_clean <= fmax)).astype(np.float32)
    return f0_clean, conf, "yin_octave_guarded"


def estimate_vibrato(f0_hz, voiced_mask, frame_sec: float) -> Dict[str, Any]:
    """
    从连续长音（>= 0.55s）的 F0 音分调制谱估算歌唱颤音速率（4.0–8.5 Hz）与半幅深度（cents）。
    """
    import numpy as np

    n = min(len(f0_hz), len(voiced_mask))
    if n < 20 or frame_sec <= 0:
        return {"measured": False, "vibrato_rate_hz": 0.0, "vibrato_extent_cents": 0.0, "vibrato_frame_pct": 0.0}

    min_run = max(12, int(round(0.55 / frame_sec)))
    fs_f0 = 1.0 / frame_sec
    rates = []
    extents = []
    vib_frames = 0
    total_voiced = int(np.sum(voiced_mask[:n]))

    i = 0
    while i < n:
        if not voiced_mask[i]:
            i += 1
            continue
        j = i
        while j < n and voiced_mask[j] and f0_hz[j] > 30.0:
            j += 1
        run_len = j - i
        if run_len >= min_run:
            seg = f0_hz[i:j].astype(np.float64)
            cents = 1200.0 * np.log2(np.maximum(seg, 1.0) / float(np.median(seg)))
            # 用线性去趋势分离持续滑音与周期颤音
            t_idx = np.arange(run_len, dtype=np.float64)
            poly = np.polyfit(t_idx, cents, 1)
            mod = cents - np.polyval(poly, t_idx)
            # 过滤非单音长乐句（若大幅跳音则跳过）
            if float(np.percentile(np.abs(mod), 90)) <= 220.0:
                n_fft = max(64, 1 << int(np.ceil(np.log2(run_len * 2))))
                spec = np.abs(np.fft.rfft(mod * np.hanning(run_len), n=n_fft)) ** 2
                freqs = np.fft.rfftfreq(n_fft, d=frame_sec)
                vib_band = (freqs >= 4.0) & (freqs <= 8.5)
                if np.any(vib_band):
                    sub_spec = spec[vib_band]
                    sub_freqs = freqs[vib_band]
                    pk_i = int(np.argmax(sub_spec))
                    pk_val = float(sub_spec[pk_i])
                    mean_val = float(np.mean(spec[(freqs >= 1.5) & (freqs <= 12.0)])) + 1e-9
                    # 有效颤音：调制峰显著且幅度在自然歌唱范围 (18~160 cents)
                    rms_cents = float(np.sqrt(np.mean(mod ** 2)))
                    est_extent = rms_cents * 1.414  # 正弦峰值半幅 ≈ √2 * RMS
                    if pk_val / mean_val >= 3.2 and 18.0 <= est_extent <= 160.0:
                        rates.append(float(sub_freqs[pk_i]))
                        extents.append(est_extent)
                        vib_frames += run_len
        i = j

    if not rates:
        return {
            "measured": False,
            "vibrato_rate_hz": 0.0,
            "vibrato_extent_cents": 0.0,
            "vibrato_frame_pct": 0.0,
        }

    return {
        "measured": True,
        "vibrato_rate_hz": round(float(np.median(rates)), 2),
        "vibrato_extent_cents": round(float(np.median(extents)), 1),
        "vibrato_frame_pct": round(float(vib_frames / max(total_voiced, 1) * 100.0), 1),
    }
