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
    early_samples = max(1, int(round(sr * float(cfg["early_ms"]) / 1000.0)))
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

    # 整体高低切（Abbey Road 风格空间塑形）
    lf = float(cfg["lf_rolloff_hz"])
    hf = min(float(cfg["hf_rolloff_hz"]), nyq * 0.92)
    if 20.0 < lf < nyq * 0.5:
        ir = sosfilt(butter(2, lf / nyq, btype="high", output="sos"), ir, axis=0).astype(np.float32)
    if lf < hf < nyq * 0.95:
        ir = sosfilt(butter(2, hf / nyq, btype="low", output="sos"), ir, axis=0).astype(np.float32)

    # 能量归一化（保证卷积后湿声 RMS 与输入信号同量级，wet_level 语义一致）
    energy = float(np.sqrt(np.mean(np.sum(ir ** 2, axis=0)))) + 1e-9
    ir = (ir / energy).astype(np.float32)
    return ir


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
            energy = float(np.sqrt(np.mean(np.sum(ir_y ** 2, axis=0)))) + 1e-9
            return (ir_y / energy).astype(np.float32), f"file:{p.name}"

    return synthesize_stereo_ir(preset=ir_preset, sr=sr, rt60_override=rt60_override), f"preset:{ir_preset}"
