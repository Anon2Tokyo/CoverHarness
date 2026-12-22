#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/utils/audio.py - 零业务耦合、无 import 副作用的音频与系统工具层

重量级依赖（soxr / torch / librosa / soundfile / scipy / numpy）均在函数内部延迟导入。
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np

    from ..schema.config import CoverHarnessConfig
    from ..schema.manifest import AudioArtifact


def log_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78, flush=True)


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|“”‘’\'`\r\n\t]+', "_", name).strip(" ._")
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned or "untitled_track"


def is_url(source: str) -> bool:
    return bool(re.match(r"^(https?|ftp)://", source.strip(), re.IGNORECASE))


def resolve_ffmpeg(cfg: Optional[CoverHarnessConfig] = None) -> Tuple[str, str]:
    """定位 ffmpeg / ffprobe（显式配置/环境变量 -> 便携 engine/bin 或 Applio -> 系统 PATH）。"""
    from ..schema.config import get_config

    active = cfg if cfg is not None else get_config()
    env_ff = os.environ.get("COVERHARNESS_FFMPEG") or active.binaries.ffmpeg or ""
    env_fp = os.environ.get("COVERHARNESS_FFPROBE") or active.binaries.ffprobe or ""

    bin_dir = active.bin_dir
    applio_dir = active._resolve_path(active.backends.applio_dir)

    candidates_ffmpeg = [
        Path(env_ff) if env_ff else None,
        bin_dir / "ffmpeg.exe",
        applio_dir / "ffmpeg.exe",
        bin_dir / "ffmpeg",
        applio_dir / "ffmpeg",
    ]
    candidates_ffprobe = [
        Path(env_fp) if env_fp else None,
        bin_dir / "ffprobe.exe",
        applio_dir / "ffprobe.exe",
        bin_dir / "ffprobe",
        applio_dir / "ffprobe",
    ]
    ffmpeg_bin = next((str(p) for p in candidates_ffmpeg if p and p.is_file()), None) or shutil.which("ffmpeg")
    ffprobe_bin = next((str(p) for p in candidates_ffprobe if p and p.is_file()), None) or shutil.which("ffprobe")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg into PATH or set COVERHARNESS_FFMPEG / [binaries].ffmpeg in coverharness.toml."
        )
    return ffmpeg_bin, (ffprobe_bin or ffmpeg_bin)


def get_audio_duration(audio_path: Path, ffprobe_bin: Optional[str] = None) -> Optional[float]:
    if ffprobe_bin:
        try:
            cmd = [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(res.stdout.strip())
        except Exception:
            pass
    try:
        import soundfile as sf

        return float(sf.info(str(audio_path)).duration)
    except Exception:
        return None


def free_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def sha256_file(path: Path) -> str:
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def audio_artifact_from_file(path: Path) -> AudioArtifact:
    import soundfile as sf

    from ..schema.manifest import AudioArtifact as _AudioArtifact

    p = Path(path).expanduser().resolve()
    info = sf.info(str(p))
    channels = 2 if info.channels >= 2 else 1
    duration_ms = int(round(float(info.duration) * 1000.0))
    return _AudioArtifact(
        uri=p,
        sample_rate=int(info.samplerate),
        channels=channels,
        duration_ms=duration_ms,
        sha256=sha256_file(p),
    )


def resample_audio(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """高保真重采样（支持 1D (N,) 与 2D (N, C) float32 数组）。优先 soxr VHQ，回退 scipy.signal.resample_poly。"""
    import numpy as np

    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"采样率必须为正整数: orig_sr={orig_sr}, target_sr={target_sr}")

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"仅支持 1D 或 2D 音频数组，收到 ndim={arr.ndim}")
    if arr.shape[0] == 0 or orig_sr == target_sr:
        return arr.copy()

    try:
        import soxr

        return np.asarray(soxr.resample(arr, int(orig_sr), int(target_sr), quality="VHQ"), dtype=np.float32)
    except ImportError:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(target_sr), int(orig_sr))
        up = int(target_sr) // divisor
        down = int(orig_sr) // divisor
        return np.asarray(resample_poly(arr, up, down, axis=0), dtype=np.float32)


def find_nearest_zero_crossing(y: np.ndarray, idx: int, window_samples: int = 256) -> int:
    """在 [idx - window_samples, idx + window_samples] 内返回最接近零电平的过零点样本下标（边界安全）。"""
    import numpy as np

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 2:
        mono = arr.mean(axis=1)
    elif arr.ndim == 1:
        mono = arr
    else:
        raise ValueError(f"仅支持 1D 或 2D 音频数组，收到 ndim={arr.ndim}")

    n = mono.shape[0]
    if n == 0:
        return 0
    center = max(0, min(n - 1, int(idx)))
    win = max(0, int(window_samples))
    lo = max(0, center - win)
    hi = min(n - 1, center + win)
    if lo == hi:
        return lo

    seg = mono[lo : hi + 1]
    zero_candidates = []
    for offset in range(len(seg)):
        if seg[offset] == 0.0:
            zero_candidates.append(lo + offset)
    for offset in range(len(seg) - 1):
        a = seg[offset]
        b = seg[offset + 1]
        if (a < 0.0 < b) or (a > 0.0 > b):
            pick = lo + offset if abs(a) <= abs(b) else lo + offset + 1
            zero_candidates.append(pick)

    if zero_candidates:
        return min(zero_candidates, key=lambda i: (float(abs(mono[i])), abs(i - center)))

    best_rel = int(np.argmin(np.abs(seg)))
    return lo + best_rel


def compute_ltas_db(
    y: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    n_bands: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算对数分布频带的长期平均功率谱（LTAS），返回 (center_freqs_hz, band_power_db)。"""
    import numpy as np

    if sr <= 0:
        raise ValueError(f"采样率必须为正整数: sr={sr}")
    if n_bands < 2:
        raise ValueError(f"n_bands 必须 >= 2: n_bands={n_bands}")

    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2:
        mono = arr.mean(axis=1)
    elif arr.ndim == 1:
        mono = arr
    else:
        raise ValueError(f"仅支持 1D 或 2D 音频数组，收到 ndim={arr.ndim}")

    fft_len = max(16, int(n_fft))
    freqs = np.fft.rfftfreq(fft_len, d=1.0 / float(sr))
    f_lo = max(40.0, float(freqs[1]) if len(freqs) > 1 else 40.0)
    f_hi = max(f_lo * 2.0, float(sr) * 0.48)
    edges = np.geomspace(f_lo, f_hi, int(n_bands) + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])

    if mono.shape[0] == 0:
        return centers.astype(np.float32), np.full(int(n_bands), -120.0, dtype=np.float32)

    if mono.shape[0] < fft_len:
        padded = np.zeros(fft_len, dtype=np.float64)
        padded[: mono.shape[0]] = mono
        win = np.hanning(fft_len)
        psd = (np.abs(np.fft.rfft(padded * win, n=fft_len)) ** 2) / max(float(np.sum(win ** 2)), 1e-12)
    else:
        hop = max(1, fft_len // 2)
        win = np.hanning(fft_len)
        win_energy = max(float(np.sum(win ** 2)), 1e-12)
        accum = np.zeros(len(freqs), dtype=np.float64)
        count = 0
        for start in range(0, mono.shape[0] - fft_len + 1, hop):
            frame = mono[start : start + fft_len] * win
            accum += np.abs(np.fft.rfft(frame, n=fft_len)) ** 2
            count += 1
        psd = accum / (max(count, 1) * win_energy)

    band_power = np.empty(int(n_bands), dtype=np.float64)
    for idx in range(int(n_bands)):
        mask = (freqs >= edges[idx]) & (freqs < edges[idx + 1])
        if np.any(mask):
            band_power[idx] = float(np.mean(psd[mask]))
        else:
            band_power[idx] = float(np.interp(centers[idx], freqs, psd))

    band_db = 10.0 * np.log10(np.maximum(band_power, 1e-12))
    return centers.astype(np.float32), band_db.astype(np.float32)


def apply_ltas_match(
    target_y: np.ndarray,
    ref_y: np.ndarray,
    sr: int,
    max_gain_db: float = 6.0,
    strength: float = 0.8,
) -> np.ndarray:
    """对 target_y 执行平滑零相位 LTAS 长期平均频谱对齐（支持 1D/2D float32，限幅 ±max_gain_db）。"""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import oaconvolve

    arr = np.asarray(target_y, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"仅支持 1D 或 2D 音频数组，收到 ndim={arr.ndim}")
    if arr.shape[0] == 0:
        return arr.copy()

    max_db = max(0.0, float(max_gain_db))
    amt = max(0.0, min(1.0, float(strength)))
    if max_db == 0.0 or amt == 0.0:
        return arr.copy()

    centers_t, ltas_t = compute_ltas_db(arr, sr=sr)
    centers_r, ltas_r = compute_ltas_db(ref_y, sr=sr)

    # 减去中位偏置，专注拉齐频谱倾斜/音色底色而非粗暴改变整体音量
    delta_db = (ltas_r.astype(np.float64) - ltas_t.astype(np.float64))
    delta_db -= float(np.median(delta_db))
    delta_db = gaussian_filter1d(delta_db, sigma=1.2)
    delta_db = np.clip(delta_db * amt, -max_db, max_db)

    n_fft_fir = 4096
    fir_taps = 2049  # 奇数长度 + 实数正幅度谱 => 严格对称零相位 Type-I FIR
    half = fir_taps // 2
    freqs = np.fft.rfftfreq(n_fft_fir, d=1.0 / float(sr))

    log_freqs = np.log2(np.maximum(freqs, 1.0))
    log_centers = np.log2(np.maximum(centers_t.astype(np.float64), 1.0))
    interp_db = np.interp(log_freqs, log_centers, delta_db, left=delta_db[0], right=delta_db[-1])
    interp_db = np.clip(interp_db, -max_db, max_db)
    gain_lin = np.power(10.0, interp_db / 20.0)

    impulse = np.fft.fftshift(np.fft.irfft(gain_lin, n=n_fft_fir))
    center_idx = n_fft_fir // 2
    kernel = impulse[center_idx - half : center_idx + half + 1] * np.hanning(fir_taps)
    kernel = kernel.astype(np.float64)

    if arr.ndim == 1:
        return np.asarray(oaconvolve(arr.astype(np.float64), kernel, mode="same"), dtype=np.float32)

    out = np.empty_like(arr, dtype=np.float32)
    for ch in range(arr.shape[1]):
        out[:, ch] = np.asarray(oaconvolve(arr[:, ch].astype(np.float64), kernel, mode="same"), dtype=np.float32)
    return out
