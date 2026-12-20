#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/dsp/ir_bank.py - 内置物理声学空间脉冲响应 (IR) 生成与加载库
支持加载外部商业 .wav IR 文件，或确定性合成高密度立体声 Room / Plate / Hall / Chamber IR。
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


IR_PRESETS: Dict[str, Dict[str, float]] = {
    "intimate_room": {
        "rt60_sec": 0.65,
        "early_ms": 18.0,
        "hf_damp": 0.55,
        "lf_rolloff_hz": 180.0,
        "hf_rolloff_hz": 6800.0,
        "stereo_decorr": 0.65,
        "seed": 101,
    },
    "vocal_plate": {
        "rt60_sec": 1.35,
        "early_ms": 10.0,
        "hf_damp": 0.35,
        "lf_rolloff_hz": 220.0,
        "hf_rolloff_hz": 8500.0,
        "stereo_decorr": 0.85,
        "seed": 202,
    },
    "warm_chamber": {
        "rt60_sec": 1.55,
        "early_ms": 24.0,
        "hf_damp": 0.60,
        "lf_rolloff_hz": 200.0,
        "hf_rolloff_hz": 5500.0,
        "stereo_decorr": 0.78,
        "seed": 303,
    },
    "studio_hall": {
        "rt60_sec": 2.20,
        "early_ms": 34.0,
        "hf_damp": 0.50,
        "lf_rolloff_hz": 180.0,
        "hf_rolloff_hz": 6200.0,
        "stereo_decorr": 0.92,
        "seed": 404,
    },
}


def _normalize_ir_passband(
    ir: np.ndarray,
    sr: int,
    lo_hz: float = 300.0,
    hi_hz: float = 3800.0,
) -> np.ndarray:
    """
    按人声核心通带 (300-3800Hz) 的均方幅频响应 |H(f)| 做 0dB 单位增益归一化。
    避免对带通滤波后的 IR 做全频带 L2 归一化导致人声通带被错误放大 +4.5~+6dB。
    """
    if ir.ndim == 1:
        ir = np.stack([ir, ir], axis=1)
    n_samples = ir.shape[0]
    if n_samples < 32:
        return ir.astype(np.float32)

    n_fft = 1 << int(np.ceil(np.log2(max(n_samples, 1024))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    nyq = sr * 0.5
    hi_eff = min(hi_hz, nyq * 0.85)
    lo_eff = min(lo_hz, hi_eff * 0.5)
    mask = (freqs >= lo_eff) & (freqs <= hi_eff)

    band_powers = []
    for ch in range(ir.shape[1]):
        H = np.abs(np.fft.rfft(ir[:, ch].astype(np.float64), n=n_fft))
        if np.any(mask):
            band_powers.append(float(np.mean(H[mask] ** 2)))
        else:
            band_powers.append(float(np.mean(H ** 2)))
    pb_gain = float(np.sqrt(max(float(np.mean(band_powers)), 1e-12)))
    return (ir / pb_gain).astype(np.float32)


def _tame_ir_spectral_peaks(ir: np.ndarray, max_peak_over_local_db: float = 5.5) -> np.ndarray:
    """
    温和抑制合成随机噪声 IR 中的窄带随机共振尖峰（防止 Rayleigh 分布产生 +15~18dB 嗡鸣共振），
    使用 2x 零填充 FFT 避免时域循环混叠，并在尾端施加平滑淡出窗。
    """
    n_samples = ir.shape[0]
    if n_samples < 256:
        return ir.astype(np.float32)

    from scipy.ndimage import uniform_filter1d

    n_fft = 1 << int(np.ceil(np.log2(n_samples * 2)))
    max_ratio = float(10.0 ** (max_peak_over_local_db / 20.0))
    out = np.zeros_like(ir, dtype=np.float32)
    win_bins = max(9, min(121, n_fft // 512))

    for ch in range(ir.shape[1]):
        spec = np.fft.rfft(ir[:, ch].astype(np.float64), n=n_fft)
        mag = np.abs(spec)
        local_rms = np.sqrt(uniform_filter1d(mag ** 2, size=win_bins) + 1e-18)
        cap = local_rms * max_ratio
        # 超出局部均方根 +5.5dB 的随机尖峰做平滑软削波，保持相位完全不变
        excess = np.maximum(mag - cap, 0.0)
        new_mag = np.where(mag > cap, cap + local_rms * 0.35 * np.tanh(excess / (local_rms + 1e-12)), mag)
        scale = new_mag / (mag + 1e-18)
        y = np.fft.irfft(spec * scale, n=n_fft)[:n_samples]
        out[:, ch] = y.astype(np.float32)

    fade = min(max(64, n_samples // 20), 2205)
    if fade > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        out[-fade:, :] *= ramp[:, None]
    return out


def synthesize_stereo_ir(
    preset: str = "vocal_plate",
    sr: int = 44100,
    rt60_override: Optional[float] = None,
) -> np.ndarray:
    """
    确定性合成具有早期反射、双耳去相关与频率相关衰减的立体声脉冲响应 (shape: [N, 2], float32)。
    """
    from scipy.signal import butter, sosfilt

    cfg = IR_PRESETS.get(preset, IR_PRESETS["vocal_plate"])
    rt60 = float(rt60_override) if (rt60_override and rt60_override > 0.15) else float(cfg["rt60_sec"])
    rt60 = max(0.25, min(rt60, 4.5))
    dur = min(rt60 * 1.15, 5.0)
    n_samples = max(int(round(sr * dur)), int(sr * 0.3))

    rng = np.random.default_rng(int(cfg["seed"]))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    # 低中频与高频分别采用不同衰减时间常数（真实房间高频吸收更快）
    tau_low = rt60 / 6.9078
    tau_high = (rt60 * max(0.28, 1.0 - float(cfg["hf_damp"]) * 0.65)) / 6.9078
    env_low = np.exp(-t / max(tau_low, 1e-4)).astype(np.float32)
    env_high = np.exp(-t / max(tau_high, 1e-4)).astype(np.float32)

    # 软起音包络，避免与直达声重叠产生金属梳状滤波
    onset = np.minimum(1.0, t / max(float(cfg["early_ms"]) / 1000.0, 0.005)).astype(np.float32)

    # 生成双耳部分去相关的高斯扩散尾音
    decorr = float(cfg["stereo_decorr"])
    common = rng.standard_normal(n_samples).astype(np.float32)
    diff_l = rng.standard_normal(n_samples).astype(np.float32)
    diff_r = rng.standard_normal(n_samples).astype(np.float32)
    w_c = float(np.sqrt(max(0.0, 1.0 - decorr)))
    w_d = float(np.sqrt(max(0.0, decorr)))
    noise_l = w_c * common + w_d * diff_l
    noise_r = w_c * common + w_d * diff_r

    nyq = sr * 0.5
    split_hz = min(2200.0, nyq * 0.45)
    sos_lo = butter(2, split_hz / nyq, btype="low", output="sos")
    sos_hi = butter(2, split_hz / nyq, btype="high", output="sos")

    ir = np.zeros((n_samples, 2), dtype=np.float32)
    for ch, nz in enumerate((noise_l, noise_r)):
        lo_tail = sosfilt(sos_lo, nz).astype(np.float32) * env_low
        hi_tail = sosfilt(sos_hi, nz).astype(np.float32) * env_high
        ir[:, ch] = (lo_tail + hi_tail) * onset

    # 叠加离散早期反射 (6 个素数分布的早期反射点)
    tap_ms = [4.3, 8.9, 13.7, 19.3, 27.1, 35.9]
    for idx, ms in enumerate(tap_ms):
        pos_l = int(round(sr * (ms + 0.35 * idx) / 1000.0))
        pos_r = int(round(sr * (ms + 0.75 * (idx % 3 + 1)) / 1000.0))
        amp = 0.22 * (0.76 ** idx) * (1.0 if idx % 2 == 0 else -1.0)
        if 0 <= pos_l < n_samples:
            ir[pos_l, 0] += amp
        if 0 <= pos_r < n_samples:
            ir[pos_r, 1] += amp * 0.95

    # 抑制随机窄带共振尖峰，再施加 Abbey Road 高低切塑形
    ir = _tame_ir_spectral_peaks(ir, max_peak_over_local_db=5.5)

    lf = float(cfg["lf_rolloff_hz"])
    hf = min(float(cfg["hf_rolloff_hz"]), nyq * 0.92)
    if 20.0 < lf < nyq * 0.5:
        ir = sosfilt(butter(2, lf / nyq, btype="high", output="sos"), ir, axis=0).astype(np.float32)
    if lf < hf < nyq * 0.95:
        ir = sosfilt(butter(2, hf / nyq, btype="low", output="sos"), ir, axis=0).astype(np.float32)

    # 按人声核心通带单位增益归一化，保证 wet_level 与实际湿干比严格一致
    return _normalize_ir_passband(ir, sr=sr, lo_hz=max(lf * 1.2, 280.0), hi_hz=min(hf * 0.8, 3800.0))


def load_or_synthesize_ir(
    ir_preset: str = "vocal_plate",
    ir_path: Optional[str] = None,
    sr: int = 44100,
    rt60_override: Optional[float] = None,
) -> Tuple[np.ndarray, str]:
    """优先加载外部 .wav IR，否则按 preset 确定性合成标准立体声 IR。"""
    if ir_path:
        p = Path(ir_path).expanduser()
        if p.is_file():
            import librosa
            import soundfile as sf

            ir_y, ir_sr = sf.read(str(p), dtype="float32")
            if ir_y.ndim == 1:
                ir_y = np.stack([ir_y, ir_y], axis=1)
            if ir_sr != sr:
                ch0 = librosa.resample(ir_y[:, 0], orig_sr=ir_sr, target_sr=sr)
                ch1 = librosa.resample(ir_y[:, 1], orig_sr=ir_sr, target_sr=sr)
                ir_y = np.stack([ch0, ch1], axis=1).astype(np.float32)
            return _normalize_ir_passband(ir_y, sr=sr), f"file:{p.name}"

    return synthesize_stereo_ir(preset=ir_preset, sr=sr, rt60_override=rt60_override), f"preset:{ir_preset}"
