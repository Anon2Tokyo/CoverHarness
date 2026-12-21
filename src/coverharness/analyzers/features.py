#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/analyzers/features.py - V3 全景声学与乐理特征提取库

为 song_profile.json、profile-character 自动角色建档与母带质检提供统一物理计算：
  1. 曲调与大小调识别（Krumhansl-Schmuckler Chroma 模板匹配）
  2. 发声强度、频谱倾斜、H1-H2、HNR 与共振峰质心（Vocal Tract / 亮度代理）
  3. 全曲齿音主峰与换气声（Breath）分布
  4. ERB/临界频带人声-伴奏 Mid 通道掩蔽热力图
  5. ITU-R BS.1770-4 风格全曲母带指纹（LUFS / LRA / 4x True Peak / PSR / 相位相关性 / LTAS）
  6. 节拍测算（可选 beat_this 优先，回退 librosa 抗倍频稳健估计）
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Schmuckler 经典大/小调音级权重模板
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def _safe_db(val: float, floor: float = 1e-9) -> float:
    return 20.0 * math.log10(max(float(val), floor))


def estimate_key_scale(y_mono, sr: int) -> Dict[str, Any]:
    """基于色度直方图 (Chroma) 与 Krumhansl-Schmuckler 模板识别曲调与大小调。"""
    import librosa
    import numpy as np

    if y_mono is None or len(y_mono) < max(4096, sr // 2):
        return {"measured": False}
    try:
        y_22k = librosa.resample(y_mono, orig_sr=sr, target_sr=22050) if sr != 22050 else y_mono.astype(np.float32)
        chroma = librosa.feature.chroma_stft(y=y_22k, sr=22050, n_fft=4096, hop_length=1024)
        profile = np.mean(chroma, axis=1).astype(np.float64)
        if float(np.std(profile)) < 1e-6:
            return {"measured": False}

        maj_tpl = np.array(_KS_MAJOR, dtype=np.float64)
        min_tpl = np.array(_KS_MINOR, dtype=np.float64)

        best_corr = -2.0
        second_corr = -2.0
        best_tonic = 0
        best_mode = "major"

        for shift in range(12):
            for mode, tpl in (("major", maj_tpl), ("minor", min_tpl)):
                rotated = np.roll(tpl, shift)
                corr = float(np.corrcoef(profile, rotated)[0, 1])
                if corr > best_corr:
                    second_corr = best_corr
                    best_corr = corr
                    best_tonic = shift
                    best_mode = mode
                elif corr > second_corr:
                    second_corr = corr

        tonic_name = _PITCH_CLASSES[best_tonic]
        return {
            "measured": True,
            "key": f"{tonic_name} {best_mode}",
            "tonic": tonic_name,
            "mode": best_mode,
            "correlation": round(best_corr, 3),
            "confidence": round(max(0.0, min(1.0, (best_corr - max(second_corr, 0.0)) * 4.0 + best_corr * 0.5)), 3),
        }
    except Exception:
        return {"measured": False}


def analyze_vocal_effort(
    y_mono,
    sr: int,
    f0_hz=None,
    voiced_mask=None,
    frame_sec: float = 512.0 / 22050.0,
) -> Dict[str, Any]:
    """
    测算人声发声强度与音色生理特征（全曲/全角色通用）：
      - spectral_tilt_db_per_oct: 250Hz–4000Hz 频谱滚降斜率（气声 ~ -12 dB/oct，强爆发 ~ -6 dB/oct）
      - h1_h2_db: 基频与二次谐波电平差（正值偏大=气声/头声，接近0或负值=实声/胸声挤压）
      - hnr_db: 自相关谐噪比（衡量声带闭合清晰度 vs 气声/颗粒噪声）
      - formant_centroid_hz: 400–3800Hz 活跃浊音区加权频谱质心（声道长度/明亮度代理）
      - effort_label: soft_breathy | balanced_modal | strong_belt
    """
    import numpy as np

    if y_mono is None or len(y_mono) < 4096:
        return {"measured": False}

    n_fft = 2048
    hop = max(256, int(round(frame_sec * sr)))
    n_frames = (len(y_mono) - n_fft) // hop + 1
    if n_frames < 4:
        return {"measured": False}

    frames = np.lib.stride_tricks.as_strided(
        y_mono.astype(np.float32, copy=False),
        shape=(n_frames, n_fft),
        strides=(y_mono.astype(np.float32, copy=False).strides[0] * hop, y_mono.astype(np.float32, copy=False).strides[0]),
    )
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_th = max(float(np.percentile(frame_rms, 85)) * 0.15, 0.008)
    active = frame_rms >= rms_th

    if voiced_mask is not None and len(voiced_mask) > 0:
        # 将 voiced_mask 对齐到当前帧数
        idx_map = np.clip(np.round(np.linspace(0, len(voiced_mask) - 1, n_frames)).astype(int), 0, len(voiced_mask) - 1)
        v_aligned = np.asarray(voiced_mask, dtype=bool)[idx_map]
        f0_aligned = np.asarray(f0_hz, dtype=np.float32)[idx_map] if f0_hz is not None else None
        active = active & v_aligned
    else:
        f0_aligned = None

    act_idx = np.where(active)[0]
    if len(act_idx) < 4:
        return {"measured": False}

    # 抽样上限 600 帧保证 CPU 速度极快
    if len(act_idx) > 600:
        act_idx = act_idx[np.linspace(0, len(act_idx) - 1, 600, dtype=int)]

    win = np.hanning(n_fft).astype(np.float32)
    sel = frames[act_idx] * win[None, :]
    spec_mag = np.abs(np.fft.rfft(sel, axis=1))
    spec_pow = spec_mag ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # 1. Spectral tilt (250Hz - 4000Hz 按 1/2 倍频程子带均值 PSD 回归，避免高音谐波间隙的空 bin 扭曲斜率)
    mean_psd = np.mean(spec_pow, axis=0)
    band_edges = [250.0, 354.0, 500.0, 707.0, 1000.0, 1414.0, 2000.0, 2828.0, 4000.0]
    band_x: List[float] = []
    band_y: List[float] = []
    peak_psd = float(np.max(mean_psd[(freqs >= 200.0) & (freqs <= 4000.0)])) + 1e-12
    floor_psd = peak_psd * 1e-5  # -50 dB 相对底噪地板，防纯合成信号空频带掉到 -120dB
    for b0, b1 in zip(band_edges[:-1], band_edges[1:]):
        bm = (freqs >= b0) & (freqs < b1)
        if np.any(bm):
            val = max(float(np.mean(mean_psd[bm])), floor_psd)
            band_x.append(math.log2(math.sqrt(b0 * b1)))
            band_y.append(10.0 * math.log10(val))
    if len(band_x) >= 4:
        tilt_slope = float(np.polyfit(np.array(band_x), np.array(band_y), 1)[0])
    else:
        tilt_slope = -9.0

    # 2. Formant centroid (400Hz - 3800Hz)
    fmt_mask = (freqs >= 400.0) & (freqs <= 3800.0)
    fmt_mag = np.mean(spec_mag[:, fmt_mask], axis=0)
    fmt_centroid = float(np.sum(freqs[fmt_mask] * fmt_mag) / (np.sum(fmt_mag) + 1e-12))

    # 3. H1-H2 & Autocorrelation HNR
    h1_h2_vals: List[float] = []
    hnr_vals: List[float] = []
    df = sr / float(n_fft)

    for k, fi in enumerate(act_idx):
        f0_val = float(f0_aligned[fi]) if f0_aligned is not None else 0.0
        if 75.0 <= f0_val <= 950.0:
            # H1 vs H2 peak within ±12% of f0 and 2*f0
            b1_lo = max(1, int(round(f0_val * 0.88 / df)))
            b1_hi = min(len(freqs) - 1, int(round(f0_val * 1.12 / df)) + 1)
            b2_lo = max(1, int(round(f0_val * 1.88 / df)))
            b2_hi = min(len(freqs) - 1, int(round(f0_val * 2.12 / df)) + 1)
            if b1_hi > b1_lo and b2_hi > b2_lo:
                h1 = float(np.max(spec_mag[k, b1_lo:b1_hi]))
                h2 = float(np.max(spec_mag[k, b2_lo:b2_hi]))
                if h1 > 1e-7 and h2 > 1e-7:
                    h1_h2_vals.append(20.0 * math.log10(h1 / h2))

            # Autocorrelation HNR around expected lag sr / f0
            lag = int(round(sr / f0_val))
            frame_raw = frames[fi]
            if 10 <= lag < n_fft // 2:
                e0 = float(np.dot(frame_raw, frame_raw)) + 1e-12
                lo_l = max(2, lag - 3)
                hi_l = min(n_fft - 1, lag + 4)
                r_max = max(
                    float(np.dot(frame_raw[:-l], frame_raw[l:])) / (float(np.sqrt(np.dot(frame_raw[:-l], frame_raw[:-l]) * np.dot(frame_raw[l:], frame_raw[l:]))) + 1e-12)
                    for l in range(lo_l, hi_l)
                )
                r_max = max(0.01, min(0.9995, r_max))
                hnr_vals.append(10.0 * math.log10(r_max / (1.0 - r_max)))

    h1_h2_med = round(float(np.median(h1_h2_vals)), 2) if h1_h2_vals else None
    hnr_med = round(float(np.clip(np.median(hnr_vals), -5.0, 35.0)), 2) if hnr_vals else None
    active_rms_db = round(_safe_db(float(np.sqrt(np.mean(frame_rms[act_idx] ** 2)))), 2)

    # 综合推断发声强度标签（纯物理：频谱斜率 + H1-H2 + 响度）
    if tilt_slope <= -11.0 or (h1_h2_med is not None and h1_h2_med >= 8.5 and tilt_slope <= -9.5):
        effort_label = "soft_breathy"
    elif tilt_slope >= -7.2 or (h1_h2_med is not None and h1_h2_med <= 1.5 and active_rms_db >= -18.0):
        effort_label = "strong_belt"
    else:
        effort_label = "balanced_modal"

    return {
        "measured": True,
        "active_rms_db": active_rms_db,
        "spectral_tilt_db_per_oct": round(tilt_slope, 2),
        "h1_h2_db": h1_h2_med,
        "hnr_db": hnr_med,
        "formant_centroid_hz": round(fmt_centroid, 1),
        "effort_label": effort_label,
    }


def analyze_sibilance_and_breath(
    y_mono,
    sr: int,
    voiced_mask=None,
) -> Dict[str, Any]:
    """全曲精准齿音中心频点（5.8–9.2kHz）与非浊音换气声（Breath）能量分布分析。"""
    import numpy as np
    from scipy.signal import butter, sosfilt

    if y_mono is None or len(y_mono) < 4096 or sr * 0.5 <= 9500.0:
        return {"measured": False}

    nyq = sr * 0.5
    sos_sib = butter(2, [5800.0 / nyq, 9200.0 / nyq], btype="band", output="sos")
    sos_body = butter(2, [350.0 / nyq, 2500.0 / nyq], btype="band", output="sos")
    sos_hi = butter(2, [2000.0 / nyq, min(10000.0, nyq * 0.9) / nyq], btype="band", output="sos")
    sos_lo = butter(2, [100.0 / nyq, 600.0 / nyq], btype="band", output="sos")

    y_sib = sosfilt(sos_sib, y_mono).astype(np.float32)
    y_body = sosfilt(sos_body, y_mono).astype(np.float32)
    y_hi = sosfilt(sos_hi, y_mono).astype(np.float32)
    y_lo = sosfilt(sos_lo, y_mono).astype(np.float32)

    hop = max(1, int(sr * 0.02))  # 20ms
    nf = len(y_mono) // hop
    if nf < 10:
        return {"measured": False}

    full_rms = np.sqrt(np.mean(y_mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    sib_rms = np.sqrt(np.mean(y_sib[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    body_rms = np.sqrt(np.mean(y_body[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    hi_rms = np.sqrt(np.mean(y_hi[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    lo_rms = np.sqrt(np.mean(y_lo[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)

    act = body_rms >= max(float(np.percentile(body_rms, 85)) * 0.15, 0.008)
    if int(act.sum()) < 5:
        return {"measured": False}

    body_med = float(np.median(body_rms[act]))
    sib_crest_db = round(_safe_db(float(np.percentile(sib_rms[act], 95))) - _safe_db(body_med), 2)
    sib_burst_mask = act & (sib_rms >= body_med * 0.35)
    sib_burst_pct = round(float(np.sum(sib_burst_mask) / max(int(act.sum()), 1) * 100.0), 1)

    # 全曲活跃齿音突发帧加窗 PSD 精确定位主峰频率
    top_th = float(np.percentile(sib_rms[act], 80))
    burst_idx = np.where(act & (sib_rms >= top_th))[0]
    if len(burst_idx) > 600:
        burst_idx = burst_idx[np.linspace(0, len(burst_idx) - 1, 600, dtype=int)]
    win_fft = min(2048, max(512, hop * 2))
    hann = np.hanning(win_fft).astype(np.float32)
    psd_acc = np.zeros(win_fft // 2 + 1, dtype=np.float64)
    for fi in burst_idx:
        c0 = min(int(fi * hop), len(y_sib) - win_fft)
        if c0 >= 0:
            psd_acc += np.abs(np.fft.rfft(y_sib[c0 : c0 + win_fft] * hann)) ** 2
    freqs_s = np.fft.rfftfreq(win_fft, d=1.0 / sr)
    m_band = (freqs_s >= 5800.0) & (freqs_s <= 9200.0)
    peak_hz = float(freqs_s[m_band][int(np.argmax(psd_acc[m_band]))]) if np.any(m_band) and float(np.sum(psd_acc)) > 0 else 7200.0

    # 非浊音气口检测：非强基频段 + 中低电平 + 高频气流能量高于低频基音能量
    p85_full = float(np.percentile(full_rms, 85))
    if voiced_mask is not None and len(voiced_mask) > 0:
        idx_map = np.clip(np.round(np.linspace(0, len(voiced_mask) - 1, nf)).astype(int), 0, len(voiced_mask) - 1)
        unvoiced = ~np.asarray(voiced_mask, dtype=bool)[idx_map]
    else:
        unvoiced = full_rms < p85_full * 0.35

    breath_mask = (
        unvoiced
        & (full_rms >= 0.004)
        & (full_rms < max(p85_full * 0.35, 0.02))
        & (hi_rms > lo_rms * 1.15)
    )
    breath_pct = round(float(np.mean(breath_mask) * 100.0), 1)
    voc_med_db = _safe_db(float(np.median(full_rms[act])))
    if int(breath_mask.sum()) >= 3:
        breath_rms_db = round(_safe_db(float(np.median(full_rms[breath_mask]))), 2)
        breath_rel_db = round(breath_rms_db - voc_med_db, 2)
    else:
        breath_rms_db = -90.0
        breath_rel_db = -60.0

    return {
        "measured": True,
        "sibilance_peak_hz": round(peak_hz, 1),
        "sibilance_crest_db": sib_crest_db,
        "sibilance_burst_pct": sib_burst_pct,
        "breath_frame_pct": breath_pct,
        "breath_median_rms_db": breath_rms_db,
        "breath_to_vocal_db": breath_rel_db,
    }


def analyze_erb_masking(voc_mono, inst_y, sr: int) -> Dict[str, Any]:
    """
    心理声学关键频带人声 vs 伴奏 Mid 通道掩蔽热力图（ERB/临界频带逻辑）：
    测量人声活跃帧上，伴奏中置 (Mid) 能量减去人声能量的差值（正值=伴奏压过人声，急需动态挖槽）。
    """
    import numpy as np

    if voc_mono is None or inst_y is None or len(voc_mono) < 4096:
        return {"measured": False}

    inst_mid = 0.5 * (inst_y[:, 0] + inst_y[:, 1]) if (inst_y.ndim == 2 and inst_y.shape[1] >= 2) else inst_y
    n = min(len(voc_mono), len(inst_mid))
    if n < 4096:
        return {"measured": False}

    n_fft = 4096
    hop = 1024
    nf = (n - n_fft) // hop + 1
    if nf < 4:
        return {"measured": False}

    vm = voc_mono[:n].astype(np.float32, copy=False)
    im = inst_mid[:n].astype(np.float32, copy=False)
    v_frames = np.lib.stride_tricks.as_strided(vm, shape=(nf, n_fft), strides=(vm.strides[0] * hop, vm.strides[0]))
    i_frames = np.lib.stride_tricks.as_strided(im, shape=(nf, n_fft), strides=(im.strides[0] * hop, im.strides[0]))

    v_rms = np.sqrt(np.mean(v_frames ** 2, axis=1) + 1e-12)
    act = v_rms >= max(float(np.percentile(v_rms, 85)) * 0.15, 0.01)
    if int(act.sum()) < 4:
        return {"measured": False}

    act_idx = np.where(act)[0]
    if len(act_idx) > 600:
        act_idx = act_idx[np.linspace(0, len(act_idx) - 1, 600, dtype=int)]

    win = np.hanning(n_fft).astype(np.float32)
    v_psd = np.mean(np.abs(np.fft.rfft(v_frames[act_idx] * win[None, :], axis=1)) ** 2, axis=0)
    i_psd = np.mean(np.abs(np.fft.rfft(i_frames[act_idx] * win[None, :], axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    band_defs = [
        ("warmth_150_350", 150.0, 350.0),
        ("mud_350_600", 350.0, 600.0),
        ("nasal_600_1500", 600.0, 1500.0),
        ("presence_1500_3500", 1500.0, 3500.0),
        ("brilliance_3500_6000", 3500.0, 6000.0),
    ]
    bands: Dict[str, Any] = {}
    hotspots: List[str] = []
    worst_conflict = -20.0

    for name, f_lo, f_hi in band_defs:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        v_e = float(np.sum(v_psd[m])) + 1e-12
        i_e = float(np.sum(i_psd[m])) + 1e-12
        v_db = 10.0 * math.log10(v_e)
        i_db = 10.0 * math.log10(i_e)
        diff = round(i_db - v_db, 2)
        bands[name] = {
            "vocal_band_db": round(v_db, 2),
            "inst_mid_band_db": round(i_db, 2),
            "inst_minus_vocal_db": diff,
        }
        if name in ("mud_350_600", "nasal_600_1500", "presence_1500_3500", "brilliance_3500_6000"):
            worst_conflict = max(worst_conflict, diff)
            if diff >= -2.0:
                hotspots.append(name)

    # 根据最严重的中频冲突给出安全范围内的动态挖槽深度建议 (1.5~3.5 dB)
    rec_duck = round(float(max(1.5, min(3.5, 2.0 + (worst_conflict + 2.0) * 0.25))), 2)
    return {
        "measured": True,
        "bands": bands,
        "hotspot_bands": hotspots,
        "worst_mid_conflict_db": round(worst_conflict, 2),
        "recommended_max_duck_db": rec_duck,
    }


def _k_weight_sos(sr: int):
    """生成近似 ITU-R BS.1770-4 两级 K-weighting 滤波器（+4dB 高架 + 38Hz 高通）。"""
    import numpy as np
    from scipy.signal import butter

    # Stage 1: RBJ High-Shelf (+4.0 dB @ 1681.97 Hz, Q = 0.7072)
    f0 = 1681.974450955533
    gain_db = 3.999843853973347
    q = 0.7071752369554196
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    sqrt_A = math.sqrt(A)

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + 2.0 * sqrt_A * alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - 2.0 * sqrt_A * alpha
    shelf_sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)

    # Stage 2: 2nd-order High-Pass @ 38.14 Hz
    hp_sos = butter(2, min(38.13547087602444 / (0.5 * sr), 0.45), btype="high", output="sos")
    return np.vstack([shelf_sos, hp_sos])


def analyze_master_fingerprint(wav_path: Path) -> Dict[str, Any]:
    """
    计算音频（原曲参考或成品母带）的完整客观母带指纹（纯 NumPy/SciPy，零外部进程开销）：
      - integrated_lufs (ITU-R BS.1770-4 K-weighted + 双门控)
      - lra_lu (EBU Tech 3342: 3s 短时响度 P95 - P10)
      - true_peak_dbtp (4x 超采样真峰值)
      - psr_db (Peak-to-Short-Term Ratio: True Peak - P95_short_term_lufs)
      - phase_corr_full / phase_corr_low_150hz (立体声单声道兼容性)
      - ltas_tilt_db (2–8kHz 相对 100–500Hz 长时平均频谱斜率)
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, resample_poly, sosfilt

    if not wav_path.is_file():
        return {"measured": False}
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.size == 0 or sr < 8000:
        return {"measured": False}

    is_stereo = y.ndim == 2 and y.shape[1] >= 2
    ch_arr = y[:, :2].astype(np.float64) if is_stereo else y.reshape(-1, 1).astype(np.float64)
    n = ch_arr.shape[0]
    if n < int(sr * 0.5):
        return {"measured": False}

    # 1. K-weighted Integrated LUFS (400ms block, 100ms hop)
    sos_k = _k_weight_sos(sr)
    yk = np.column_stack([sosfilt(sos_k, ch_arr[:, c]) for c in range(ch_arr.shape[1])])
    blk = max(1, int(round(0.4 * sr)))
    hop = max(1, int(round(0.1 * sr)))
    nb = (n - blk) // hop + 1
    block_lufs: List[float] = []
    block_z: List[float] = []
    for i in range(nb):
        s0 = i * hop
        seg = yk[s0 : s0 + blk]
        z_sum = float(np.sum(np.mean(seg ** 2, axis=0)))
        l_val = -0.691 + 10.0 * math.log10(max(z_sum, 1e-12))
        block_lufs.append(l_val)
        block_z.append(z_sum)

    b_lufs = np.array(block_lufs, dtype=np.float64)
    b_z = np.array(block_z, dtype=np.float64)
    abs_mask = b_lufs > -70.0
    if np.any(abs_mask):
        ungated_lufs = -0.691 + 10.0 * math.log10(max(float(np.mean(b_z[abs_mask])), 1e-12))
        rel_mask = abs_mask & (b_lufs > ungated_lufs - 10.0)
        int_lufs = -0.691 + 10.0 * math.log10(max(float(np.mean(b_z[rel_mask])), 1e-12)) if np.any(rel_mask) else ungated_lufs
    else:
        int_lufs = -70.0

    # 2. Short-term (3.0s, 0.5s hop) -> LRA (EBU Tech 3342) & P95 Short-Term
    st_blk = max(1, int(round(3.0 * sr)))
    st_hop = max(1, int(round(0.5 * sr)))
    st_vals: List[float] = []
    if n >= st_blk:
        ns = (n - st_blk) // st_hop + 1
        for i in range(ns):
            s0 = i * st_hop
            z_sum = float(np.sum(np.mean(yk[s0 : s0 + st_blk] ** 2, axis=0)))
            st_vals.append(-0.691 + 10.0 * math.log10(max(z_sum, 1e-12)))
    else:
        st_vals = list(block_lufs)

    st_arr = np.array(st_vals, dtype=np.float64)
    st_abs = st_arr[st_arr > -70.0]
    if len(st_abs) >= 2:
        st_mean_lufs = -0.691 + 10.0 * math.log10(max(float(np.mean(10.0 ** ((st_abs + 0.691) / 10.0))), 1e-12))
        st_rel = st_abs[st_abs >= st_mean_lufs - 20.0]
        if len(st_rel) >= 2:
            lra_lu = float(np.percentile(st_rel, 95) - np.percentile(st_rel, 10))
            st_p95 = float(np.percentile(st_rel, 95))
        else:
            lra_lu = 0.0
            st_p95 = float(np.max(st_abs))
    else:
        lra_lu = 0.0
        st_p95 = int_lufs

    # 3. 4x Oversampled True Peak (分块防内存峰值)
    max_tp_lin = 1e-9
    chunk_len = sr * 4
    for s0 in range(0, n, chunk_len):
        sub = ch_arr[s0 : min(n, s0 + chunk_len)]
        if len(sub) < 16:
            max_tp_lin = max(max_tp_lin, float(np.max(np.abs(sub))))
            continue
        # 仅在样本峰值接近或高于当前最大值 70% 时做 4x 重采样提速
        if float(np.max(np.abs(sub))) >= max_tp_lin * 0.70:
            up = resample_poly(sub, 4, 1, axis=0)
            max_tp_lin = max(max_tp_lin, float(np.max(np.abs(up))))
    tp_dbtp = 20.0 * math.log10(max(max_tp_lin, 1e-9))
    psr_db = tp_dbtp - st_p95

    # 4. Stereo Phase Correlation (Full & <150Hz)
    if is_stereo:
        L = ch_arr[:, 0]
        R = ch_arr[:, 1]
        corr_full = float(np.dot(L, R) / (math.sqrt(float(np.dot(L, L) * np.dot(R, R))) + 1e-12))
        sos_lp = butter(2, min(150.0 / (0.5 * sr), 0.45), btype="low", output="sos")
        Ll = sosfilt(sos_lp, L)
        Rl = sosfilt(sos_lp, R)
        corr_low = float(np.dot(Ll, Rl) / (math.sqrt(float(np.dot(Ll, Ll) * np.dot(Rl, Rl))) + 1e-12))
    else:
        corr_full = 1.0
        corr_low = 1.0

    # 5. Macro LTAS Tilt (2-8kHz vs 100-500Hz)
    mono = np.mean(ch_arr, axis=1).astype(np.float32)
    n_fft = 4096
    hop_f = 2048
    if len(mono) >= n_fft:
        nf_m = (len(mono) - n_fft) // hop_f + 1
        step = max(1, nf_m // 400)
        idx_m = np.arange(0, nf_m, step)
        win = np.hanning(n_fft).astype(np.float32)
        psd_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for fi in idx_m:
            s0 = int(fi * hop_f)
            psd_acc += np.abs(np.fft.rfft(mono[s0 : s0 + n_fft] * win)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        lo_e = float(np.sum(psd_acc[(freqs >= 100.0) & (freqs <= 500.0)])) + 1e-12
        hi_e = float(np.sum(psd_acc[(freqs >= 2000.0) & (freqs <= 8000.0)])) + 1e-12
        ltas_tilt = 10.0 * math.log10(hi_e / lo_e)
    else:
        ltas_tilt = 0.0

    return {
        "measured": True,
        "integrated_lufs": round(int_lufs, 2),
        "lra_lu": round(lra_lu, 2),
        "short_term_p95_lufs": round(st_p95, 2),
        "true_peak_dbtp": round(tp_dbtp, 2),
        "psr_db": round(psr_db, 2),
        "phase_corr_full": round(corr_full, 3),
        "phase_corr_low_150hz": round(corr_low, 3),
        "ltas_tilt_db": round(ltas_tilt, 2),
    }


def estimate_tempo_profile(inst_mono, sr: int) -> Dict[str, Any]:
    """测算曲目 BPM 及节拍音符毫秒表：优先可选 beat_this，默认回退 librosa 稳健估计。"""
    import librosa
    import numpy as np

    if inst_mono is None or len(inst_mono) < max(4096, sr * 2):
        return {"measured": False}

    bpm = 0.0
    backend = "librosa"

    # 1. 可选 CPJKU/beat_this（若环境已安装）
    try:
        from beat_this.inference import Audio2Beats  # type: ignore

        tracker = Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)
        beats, _downbeats = tracker(inst_mono.astype(np.float32), sr)
        beats_arr = np.asarray(beats, dtype=np.float64)
        if len(beats_arr) >= 4:
            ibis = np.diff(beats_arr)
            med_ibi = float(np.median(ibis[(ibis > 0.25) & (ibis < 1.5)]))
            if med_ibi > 0:
                bpm = 60.0 / med_ibi
                backend = "beat_this"
    except Exception:
        pass

    # 2. 默认回退 librosa.beat.beat_track
    if not (45.0 <= bpm <= 220.0):
        try:
            inst_22k = librosa.resample(inst_mono, orig_sr=sr, target_sr=22050) if sr != 22050 else inst_mono
            tempo_est, _ = librosa.beat.beat_track(y=inst_22k, sr=22050)
            bpm = float(np.atleast_1d(tempo_est)[0])
            backend = "librosa"
        except Exception:
            return {"measured": False}

    if not (45.0 <= bpm <= 220.0):
        return {"measured": False}

    beat_ms = 60000.0 / bpm
    return {
        "measured": True,
        "tempo_backend": backend,
        "tempo_bpm": round(bpm, 1),
        "beat_ms": round(beat_ms, 1),
        "delay_1_4_ms": round(beat_ms, 1),
        "delay_1_8_ms": round(beat_ms / 2.0, 1),
        "delay_1_8d_ms": round(beat_ms * 0.75, 1),
        "pre_delay_1_16_ms": round(beat_ms / 4.0, 1),
        "pre_delay_1_32_ms": round(beat_ms / 8.0, 1),
    }


def match_ref_for_acoustic_features(
    target_f0_p50_hz: float,
    target_f0_p90_hz: float,
    h1_h2_db: float,
    spectral_tilt_db_per_oct: float,
    refs_profile: Dict[str, Any],
    allowed_keys: Optional[List[str]] = None,
    section_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    基于【目标音高 (log2 F0) × 声带闭合度 (H1-H2) × 频谱倾斜】的多维声学距离，
    从角色 refs_profile 中挑选最匹配的参考干声 ref_key（全歌、全语种、全角色通用）。

    关键声学防错：
      - 高音 + 强闭合（低 H1-H2，如摇滚/爆发副歌）-> 优先匹配 belt / high
      - 高音 + 气声假声（高 H1-H2，如中国风戏腔/轻声头声）-> 避免误切怒音，优先匹配 soft / falsetto / mid
    """
    if not isinstance(refs_profile, dict) or not refs_profile:
        return {"ref_key": "default", "distance": 0.0, "confidence": 0.0, "reason": "no_refs_profile"}

    canonical_order = ["soft", "falsetto", "mid", "default", "belt", "high"]
    ordered_keys = [k for k in canonical_order if k in refs_profile] + [
        k for k in refs_profile.keys() if k not in canonical_order
    ]
    if allowed_keys:
        allow_set = set(allowed_keys)
        ordered_keys = [k for k in ordered_keys if k in allow_set]
    if not ordered_keys:
        return {"ref_key": "default", "distance": 0.0, "confidence": 0.0, "reason": "no_allowed_refs"}

    # 去重指向完全相同文件的别名（如 high -> ref_belt.wav），保留排序靠前的主键
    seen_files = set()
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    for k in ordered_keys:
        rp = refs_profile.get(k)
        if not isinstance(rp, dict):
            continue
        f_tag = str(rp.get("file") or k)
        if f_tag in seen_files:
            continue
        seen_files.add(f_tag)
        candidates.append((k, rp))
    if not candidates:
        return {"ref_key": ordered_keys[0], "distance": 0.0, "confidence": 0.0, "reason": "fallback_first"}

    scores: List[Tuple[float, str, str]] = []
    for rk, rp in candidates:
        re = rp.get("effort") or {}
        if not re.get("measured"):
            continue
        ref_p50 = float(rp.get("f0_p50_hz") or 0.0)
        ref_p90 = float(rp.get("f0_p90_hz") or 0.0)
        ref_h12 = float(re.get("h1_h2_db", 3.0))
        ref_tilt = float(re.get("spectral_tilt_db_per_oct", -6.0))

        # 1. 对数音高距离（半音）
        d_pitch = 0.0
        if target_f0_p50_hz > 40.0 and ref_p50 > 40.0:
            d50 = abs(12.0 * math.log2(target_f0_p50_hz / ref_p50))
            if target_f0_p90_hz > 40.0 and ref_p90 > 40.0:
                d90 = abs(12.0 * math.log2(target_f0_p90_hz / ref_p90))
                d_pitch = (0.65 * d50 + 0.35 * d90) / 3.5
                # 高音大幅超出参考 P90 时增加向上外推惩罚（防极限高音发薄）
                excess_st = 12.0 * math.log2(target_f0_p90_hz / ref_p90) - 2.5
                if excess_st > 0.0:
                    d_pitch += 0.25 * (excess_st / 3.0)
            else:
                d_pitch = d50 / 3.5

        # 2. 声带闭合度（H1-H2）距离 + 强气声/强挤压反相惩罚（防假声误切怒音）
        d_h12 = abs(float(h1_h2_db) - ref_h12) / 6.0
        glottal_penalty = 0.0
        if float(h1_h2_db) >= 9.0 and ref_h12 <= 1.0:
            glottal_penalty = 1.4
        elif float(h1_h2_db) <= 0.5 and ref_h12 >= 10.0:
            glottal_penalty = 1.4

        # 3. 频谱倾斜距离
        d_tilt = abs(float(spectral_tilt_db_per_oct) - ref_tilt) / 3.5

        # 4. M11.3: 伴奏密度平滑阻尼（sparse 稀疏伴奏段如纯钢琴独奏对极限 high 档施加平滑阻尼，防断崖式变尖割裂）
        sparse_damping = 1.8 if (section_type == "sparse" and rk == "high") else 0.0

        total = 1.0 * d_pitch + 1.35 * d_h12 + 0.45 * d_tilt + glottal_penalty + sparse_damping
        reason = (
            f"d_pitch={d_pitch:.2f}, d_h1h2={d_h12:.2f}, d_tilt={d_tilt:.2f}"
            + (f", glottal_pen={glottal_penalty:.1f}" if glottal_penalty > 0 else "")
            + (f", sparse_damp={sparse_damping:.1f}" if sparse_damping > 0 else "")
        )
        scores.append((total, rk, reason))

    if not scores:
        return {"ref_key": candidates[0][0], "distance": 0.0, "confidence": 0.0, "reason": "no_measured_effort"}

    scores.sort(key=lambda x: x[0])
    best_dist, best_k, best_reason = scores[0]
    if len(scores) >= 2:
        margin = scores[1][0] - best_dist
        conf = round(max(0.0, min(1.0, margin / (margin + 0.8))), 3)
    else:
        conf = 1.0
    return {
        "ref_key": best_k,
        "distance": round(best_dist, 3),
        "confidence": conf,
        "reason": best_reason,
    }


def analyze_phrase_routing(
    voc_mono,
    sr: int,
    f0_hz,
    voiced_mask,
    f0_frame_sec: float,
    target_pitch: int,
    character_profile: Optional[Dict[str, Any]] = None,
    min_silence_sec: float = 0.45,
    min_phrase_sec: float = 1.8,
    max_phrase_sec: float = 16.0,
    sections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    基于静音谷切分乐句，逐句计算【移调后目标音高 × 发声闭合度 (H1-H2) × 频谱倾斜】，
    并与角色 refs_profile 做双维声学距离匹配，输出 phrase_routing_map。
    """
    import numpy as np

    if voc_mono is None or len(voc_mono) < max(4096, sr):
        return {"measured": False, "phrases": [], "ref_buckets": {}}

    char_ap = (character_profile or {}).get("acoustic_profile") or {}
    refs_prof = char_ap.get("refs_profile") if isinstance(char_ap, dict) else None
    has_refs = isinstance(refs_prof, dict) and len(refs_prof) > 0

    hop = max(1, int(round(0.02 * sr)))
    n_frames = len(voc_mono) // hop
    if n_frames < 10:
        return {"measured": False, "phrases": [], "ref_buckets": {}}

    rms = np.sqrt(np.mean(voc_mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    rms_th = max(float(np.percentile(rms, 85)) * 0.12, 0.008)
    active = rms >= rms_th

    # 填补短于 min_silence_sec 的静音间隙，得到自然乐句区间
    min_sil_frames = max(1, int(round(min_silence_sec / 0.02)))
    filled = active.copy()
    i = 0
    while i < n_frames:
        if not filled[i]:
            j = i
            while j < n_frames and not filled[j]:
                j += 1
            if i > 0 and j < n_frames and (j - i) < min_sil_frames:
                filled[i:j] = True
            i = j
        else:
            i += 1

    raw_phrases: List[List[float]] = []
    in_seg = False
    s_idx = 0
    for idx, flag in enumerate(filled):
        if flag and not in_seg:
            s_idx = idx
            in_seg = True
        elif not flag and in_seg:
            if (idx - s_idx) * 0.02 >= 0.35:
                raw_phrases.append([s_idx * 0.02, idx * 0.02])
            in_seg = False
    if in_seg and (n_frames - s_idx) * 0.02 >= 0.35:
        raw_phrases.append([s_idx * 0.02, len(voc_mono) / float(sr)])

    if not raw_phrases:
        return {"measured": False, "phrases": [], "ref_buckets": {}}

    # 合并过短碎句（< min_phrase_sec）到较近的相邻乐句（间距 <= 2.5s）
    merged_phrases: List[List[float]] = []
    for seg in raw_phrases:
        if (
            merged_phrases
            and (seg[1] - seg[0] < min_phrase_sec or merged_phrases[-1][1] - merged_phrases[-1][0] < min_phrase_sec)
            and (seg[0] - merged_phrases[-1][1] <= 2.5)
        ):
            merged_phrases[-1][1] = seg[1]
        else:
            merged_phrases.append(list(seg))

    # 防粘连切分 1：在 structure.sections 的 sparse<->dense 切换边界优先拆开（就近贴合 ±0.6s 内局部能量谷）
    smooth_k = 5  # ~100ms 滑动平滑 RMS 用于定位自然气口/句间低谷
    rms_smooth = (
        np.convolve(rms, np.ones(smooth_k, dtype=np.float32) / float(smooth_k), mode="same")
        if len(rms) >= smooth_k
        else rms.copy()
    )

    def _find_energy_valley_sec(lo_sec: float, hi_sec: float) -> float:
        i0 = max(0, int(round(lo_sec / 0.02)))
        i1 = min(len(rms_smooth), int(round(hi_sec / 0.02)))
        if i1 <= i0:
            return 0.5 * (lo_sec + hi_sec)
        rel_idx = int(np.argmin(rms_smooth[i0:i1]))
        return float((i0 + rel_idx) * 0.02)

    sec_split_phrases: List[List[float]] = []
    sec_boundaries: List[float] = []
    if sections and len(sections) > 1:
        for k in range(len(sections) - 1):
            t_cur = str(sections[k].get("type", ""))
            t_nxt = str(sections[k + 1].get("type", ""))
            if t_cur != t_nxt:
                sec_boundaries.append(float(sections[k].get("end_sec", 0.0)))

    for seg in merged_phrases:
        cur = [list(seg)]
        for b_sec in sec_boundaries:
            nxt_list: List[List[float]] = []
            for s0, e0 in cur:
                if (b_sec - s0) >= max(min_phrase_sec, 1.5) and (e0 - b_sec) >= max(min_phrase_sec, 1.5):
                    v_sec = _find_energy_valley_sec(max(s0 + 1.2, b_sec - 0.6), min(e0 - 1.2, b_sec + 0.6))
                    nxt_list.append([s0, v_sec])
                    nxt_list.append([v_sec, e0])
                else:
                    nxt_list.append([s0, e0])
            cur = nxt_list
        sec_split_phrases.extend(cur)

    # 防粘连切分 2：超长连续乐句（> max_phrase_sec）按局部最低能量谷递归切分为自然乐句尺度
    max_p = max(float(max_phrase_sec), min_phrase_sec * 2.5)
    min_sub = max(min_phrase_sec * 2.0, min(6.0, max_p * 0.4))
    final_phrases: List[List[float]] = []
    queue: List[List[float]] = list(sec_split_phrases)
    while queue:
        s0, e0 = queue.pop(0)
        if (e0 - s0) > max_p and (e0 - s0) >= 2.0 * min_sub:
            # 优先在靠近中段的 [s0 + min_sub, e0 - min_sub] 搜索能量最低谷，避免切出畸短碎片
            mid_lo = s0 + min_sub
            mid_hi = e0 - min_sub
            # 若整段极长（> 2 * max_p），先在 [s0 + min_sub, s0 + max_p] 内切下第一句，保证均匀推进
            if (e0 - s0) > 2.0 * max_p:
                mid_hi = min(mid_hi, s0 + max_p)
            cut_sec = _find_energy_valley_sec(mid_lo, mid_hi)
            if (cut_sec - s0) >= min_phrase_sec and (e0 - cut_sec) >= min_phrase_sec:
                queue.insert(0, [cut_sec, e0])
                queue.insert(0, [s0, cut_sec])
                continue
        final_phrases.append([s0, e0])
    merged_phrases = final_phrases

    scale_p = 2.0 ** (float(target_pitch) / 12.0)
    f0_arr = np.asarray(f0_hz, dtype=np.float32) if f0_hz is not None else np.zeros(0, dtype=np.float32)
    v_arr = np.asarray(voiced_mask, dtype=bool) if voiced_mask is not None else np.zeros(0, dtype=bool)

    phrases_out: List[Dict[str, Any]] = []
    for s_sec, e_sec in merged_phrases:
        a0 = max(0, int(round(s_sec * sr)))
        a1 = min(len(voc_mono), int(round(e_sec * sr)))
        if a1 - a0 < 4096:
            continue
        f0_i0 = max(0, int(round(s_sec / f0_frame_sec))) if f0_frame_sec > 0 else 0
        f0_i1 = min(len(f0_arr), int(round(e_sec / f0_frame_sec))) if f0_frame_sec > 0 else 0
        pf0 = f0_arr[f0_i0:f0_i1]
        pv = v_arr[f0_i0:f0_i1]
        valid_f0 = pf0[pv] if (len(pf0) > 0 and len(pv) == len(pf0)) else np.zeros(0, dtype=np.float32)
        if len(valid_f0) >= 4:
            src_p50 = float(np.percentile(valid_f0, 50))
            src_p90 = float(np.percentile(valid_f0, 90))
        else:
            src_p50 = 0.0
            src_p90 = 0.0

        eff = analyze_vocal_effort(
            voc_mono[a0:a1],
            sr,
            f0_hz=pf0 if len(pf0) > 0 else None,
            voiced_mask=pv if len(pv) > 0 else None,
            frame_sec=f0_frame_sec,
        )
        h12 = float(eff.get("h1_h2_db", 3.0)) if eff.get("measured") else 3.0
        tilt = float(eff.get("spectral_tilt_db_per_oct", -6.0)) if eff.get("measured") else -6.0
        proj_p50 = src_p50 * scale_p
        proj_p90 = src_p90 * scale_p

        # 根据 structure.sections 判断该乐句主体所处的伴奏密度 (sparse / dense)
        sec_type_for_phrase: Optional[str] = None
        if sections:
            best_ov = 0.0
            for sec in sections:
                ov = min(e_sec, float(sec.get("end_sec", 0.0))) - max(s_sec, float(sec.get("start_sec", 0.0)))
                if ov > best_ov:
                    best_ov = ov
                    sec_type_for_phrase = str(sec.get("type", "dense"))

        if has_refs:
            m = match_ref_for_acoustic_features(
                proj_p50,
                proj_p90,
                h12,
                tilt,
                refs_prof,
                section_type=sec_type_for_phrase,
            )
            rec_key = m["ref_key"]
            dist = m["distance"]
            conf = m["confidence"]
        else:
            rec_key = "default"
            dist = 0.0
            conf = 0.0

        phrases_out.append(
            {
                "start_sec": round(s_sec, 2),
                "end_sec": round(e_sec, 2),
                "section_type": sec_type_for_phrase or "dense",
                "src_f0_p50_hz": round(src_p50, 1),
                "src_f0_p90_hz": round(src_p90, 1),
                "projected_f0_p50_hz": round(proj_p50, 1),
                "projected_f0_p90_hz": round(proj_p90, 1),
                "h1_h2_db": round(h12, 2),
                "spectral_tilt_db_per_oct": round(tilt, 2),
                "effort_label": str(eff.get("effort_label", "balanced_modal")) if eff.get("measured") else "unknown",
                "recommended_ref_key": rec_key,
                "match_distance": dist,
                "match_confidence": conf,
            }
        )

    # 合并相邻且同 section_type、同推荐 ref_key、音高相近 (<=2.5st) 且总时长不超过 max_phrase_sec 的乐句
    # 严禁跨 sparse<->dense 合并或粘连成超长巨无霸乐句（避免手动改 Key 重算路由时丢失局部高潮 F0 信息）
    consolidated: List[Dict[str, Any]] = []
    for p in phrases_out:
        can_merge = False
        if consolidated:
            prev = consolidated[-1]
            same_ref = prev["recommended_ref_key"] == p["recommended_ref_key"]
            same_sec = prev["section_type"] == p["section_type"]
            close_gap = (p["start_sec"] - prev["end_sec"]) <= 4.0
            within_max = (p["end_sec"] - prev["start_sec"]) <= max_p
            p50_a, p50_b = float(prev.get("src_f0_p50_hz") or 0.0), float(p.get("src_f0_p50_hz") or 0.0)
            close_pitch = True
            if p50_a > 40.0 and p50_b > 40.0:
                close_pitch = abs(12.0 * float(np.log2(p50_b / p50_a))) <= 2.5
            can_merge = same_ref and same_sec and close_gap and within_max and close_pitch
        if can_merge:
            prev = consolidated[-1]
            prev_dur = max(0.1, prev["end_sec"] - prev["start_sec"])
            cur_dur = max(0.1, p["end_sec"] - p["start_sec"])
            w_prev, w_cur = prev_dur / (prev_dur + cur_dur), cur_dur / (prev_dur + cur_dur)
            prev["end_sec"] = p["end_sec"]
            prev["src_f0_p50_hz"] = round(prev["src_f0_p50_hz"] * w_prev + p["src_f0_p50_hz"] * w_cur, 1)
            prev["projected_f0_p50_hz"] = round(prev["projected_f0_p50_hz"] * w_prev + p["projected_f0_p50_hz"] * w_cur, 1)
            prev["projected_f0_p90_hz"] = round(max(prev["projected_f0_p90_hz"], p["projected_f0_p90_hz"]), 1)
            prev["src_f0_p90_hz"] = round(max(prev["src_f0_p90_hz"], p["src_f0_p90_hz"]), 1)
        else:
            consolidated.append(dict(p))

    ref_buckets: Dict[str, List[List[float]]] = {}
    for p in consolidated:
        ref_buckets.setdefault(p["recommended_ref_key"], []).append([p["start_sec"], p["end_sec"]])

    return {
        "measured": bool(consolidated),
        "target_pitch_used": int(target_pitch),
        "phrase_count": len(consolidated),
        "ref_buckets": ref_buckets,
        "phrases": consolidated,
    }


def analyze_harmony_polyphony(
    bg_mono,
    sr: int,
    vocal_mono=None,
    src_f0_p50_hz: float = 0.0,
    target_f0_p50_hz: float = 0.0,
) -> Dict[str, Any]:
    """
    评估和声轨 (backing_vocals.wav) 的多声部/复调复杂度与原唱泄漏风险，判断和声路由策略：
      - 单声部干净和声：主音级集中 (polyphony_score < 0.42) -> convert_harmony_safe=True, recommended='converted'
      - 多声部和弦/混声叠唱：强行转单音模型易劈音 -> convert_harmony_safe=False；
        若同时属于高响度原唱叠唱 (峰值窗口 >= 主唱 -6dB) 或跨音域/跨性别翻唱 (>= 4.5st)，
        则严禁保留原唱和声 (original_harmony_leak_risk='high')，推荐 source='none' + 副歌 vocal_stereo_doubler。
    """
    import librosa
    import numpy as np

    # 测算和声相对主唱的整体与局部峰值窗口（5s 滑窗 P90）电平差，专抓「主歌无和声、副歌叠唱比主唱还响」场景
    harm_to_voc_db: Optional[float] = None
    harm_peak_to_voc_db: Optional[float] = None
    if bg_mono is not None and vocal_mono is not None and len(bg_mono) >= sr and len(vocal_mono) >= sr:
        n_cmp = min(len(bg_mono), len(vocal_mono))
        bg_c = bg_mono[:n_cmp].astype(np.float32)
        vo_c = vocal_mono[:n_cmp].astype(np.float32)
        bg_all_rms = float(np.sqrt(np.mean(bg_c ** 2)))
        vo_all_rms = float(np.sqrt(np.mean(vo_c ** 2)))
        if vo_all_rms > 1e-6:
            harm_to_voc_db = round(_safe_db(bg_all_rms) - _safe_db(vo_all_rms), 2)
        win_n = max(1, int(sr * 5.0))
        hop_n = max(1, int(sr * 2.5))
        if n_cmp >= win_n:
            diffs = []
            for s0 in range(0, n_cmp - win_n + 1, hop_n):
                b_seg = bg_c[s0 : s0 + win_n]
                v_seg = vo_c[s0 : s0 + win_n]
                br = float(np.sqrt(np.mean(b_seg ** 2)))
                vr = float(np.sqrt(np.mean(v_seg ** 2)))
                if br >= 0.012 and vr >= 0.012:
                    diffs.append(_safe_db(br) - _safe_db(vr))
            if diffs:
                harm_peak_to_voc_db = round(float(np.percentile(diffs, 90)), 2)

    cross_reg_st = 0.0
    if src_f0_p50_hz > 40.0 and target_f0_p50_hz > 40.0:
        cross_reg_st = round(abs(12.0 * float(np.log2(target_f0_p50_hz / src_f0_p50_hz))), 2)
    is_cross_register = bool(cross_reg_st >= 4.5)
    is_prominent_orig = bool(
        (harm_peak_to_voc_db is not None and harm_peak_to_voc_db >= -6.0)
        or (harm_to_voc_db is not None and harm_to_voc_db >= -8.0)
    )

    if bg_mono is None or len(bg_mono) < max(4096, sr // 2):
        return {
            "measured": False,
            "polyphony_score": 0.0,
            "active_pitch_classes_median": 0.0,
            "effective_pitch_classes_median": 0.0,
            "multi_voice_frame_pct": 0.0,
            "convert_harmony_safe": False,
            "harmony_to_vocal_db": harm_to_voc_db,
            "harmony_peak_window_to_vocal_db": harm_peak_to_voc_db,
            "cross_register_semitones": cross_reg_st,
            "original_harmony_leak_risk": "low",
            "recommended_harmony_source": "none",
            "reason": "和声轨过短或为空",
        }

    y_22k = librosa.resample(bg_mono.astype(np.float32), orig_sr=sr, target_sr=22050) if sr != 22050 else bg_mono.astype(np.float32)
    n_fft = 4096
    hop = 1024
    if len(y_22k) < n_fft:
        return {
            "measured": False,
            "polyphony_score": 0.0,
            "active_pitch_classes_median": 0.0,
            "effective_pitch_classes_median": 0.0,
            "multi_voice_frame_pct": 0.0,
            "convert_harmony_safe": False,
            "harmony_to_vocal_db": harm_to_voc_db,
            "harmony_peak_window_to_vocal_db": harm_peak_to_voc_db,
            "cross_register_semitones": cross_reg_st,
            "original_harmony_leak_risk": "low",
            "recommended_harmony_source": "none",
            "reason": "和声轨帧数不足",
        }

    rms = librosa.feature.rms(y=y_22k, frame_length=n_fft, hop_length=hop)[0]
    rms_th = max(float(np.percentile(rms, 85)) * 0.22, 0.008)
    active_idx = np.where(rms >= rms_th)[0]
    if len(active_idx) < 4:
        return {
            "measured": False,
            "polyphony_score": 0.0,
            "active_pitch_classes_median": 0.0,
            "effective_pitch_classes_median": 0.0,
            "multi_voice_frame_pct": 0.0,
            "convert_harmony_safe": False,
            "harmony_to_vocal_db": harm_to_voc_db,
            "harmony_peak_window_to_vocal_db": harm_peak_to_voc_db,
            "cross_register_semitones": cross_reg_st,
            "original_harmony_leak_risk": "low",
            "recommended_harmony_source": "none",
            "reason": "无足够活跃和声唱段",
        }

    chroma = librosa.feature.chroma_stft(y=y_22k, sr=22050, n_fft=n_fft, hop_length=hop)
    n_f = min(chroma.shape[1], len(rms))
    active_idx = active_idx[active_idx < n_f]
    if len(active_idx) < 4:
        return {
            "measured": False,
            "polyphony_score": 0.0,
            "active_pitch_classes_median": 0.0,
            "effective_pitch_classes_median": 0.0,
            "multi_voice_frame_pct": 0.0,
            "convert_harmony_safe": False,
            "harmony_to_vocal_db": harm_to_voc_db,
            "harmony_peak_window_to_vocal_db": harm_peak_to_voc_db,
            "cross_register_semitones": cross_reg_st,
            "original_harmony_leak_risk": "low",
            "recommended_harmony_source": "none",
            "reason": "无足够活跃和声帧",
        }

    # 抽样上限 500 帧保持 CPU 极速
    if len(active_idx) > 500:
        active_idx = active_idx[np.linspace(0, len(active_idx) - 1, 500, dtype=int)]

    # 平方锐化突出真实声部基音、压低单音高次谐波微弱溢出
    c_act = np.maximum(chroma[:, active_idx].astype(np.float64), 0.0) ** 2
    col_max = np.max(c_act, axis=0) + 1e-12
    col_sum = np.sum(c_act, axis=0) + 1e-12

    strong_counts = np.sum(c_act >= (0.28 * col_max[None, :]), axis=0).astype(np.float64)
    probs = c_act / col_sum[None, :]
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=0)
    eff_pcs = np.exp(entropy)

    med_strong = float(np.median(strong_counts))
    med_eff = float(np.median(eff_pcs))
    multi_frac = float(np.mean(strong_counts >= 2.0))

    poly_score = float(
        np.clip(
            ((med_eff - 1.45) / 2.35) * 0.55 + ((med_strong - 1.0) / 2.0) * 0.30 + multi_frac * 0.25,
            0.0,
            1.0,
        )
    )
    safe = bool(poly_score < 0.42 and multi_frac < 0.45)
    leak_risk = "high" if (is_prominent_orig or is_cross_register) else ("medium" if (harm_peak_to_voc_db is not None and harm_peak_to_voc_db >= -10.0) else "low")
    if safe:
        rec_src = "converted"
        reason = "和声轨以干净单声部为主，可安全开启 convert_harmony=true 转成角色自唱和声"
    elif leak_risk == "high":
        rec_src = "none"
        reason = (
            f"检测到复调和声且存在高原唱泄漏风险（局部峰值和声/主唱={harm_peak_to_voc_db}dB, 跨音域={cross_reg_st:.1f}st）；"
            "严禁保留高电平原唱和声，建议设 mix.harmony.source='none' 并在副歌按需启用 vocal_stereo_doubler 用角色自身声线补足宽度"
        )
    else:
        rec_src = "original"
        reason = "检测到多声部轻氛围和声且与目标音域接近，可保留移调原唱和声但需压低增益 (gain_db <= -8.0, mid_scale <= 0.65) 防原唱抢戏"

    return {
        "measured": True,
        "polyphony_score": round(poly_score, 3),
        "active_pitch_classes_median": round(med_strong, 2),
        "effective_pitch_classes_median": round(med_eff, 2),
        "multi_voice_frame_pct": round(multi_frac * 100.0, 1),
        "convert_harmony_safe": safe,
        "harmony_to_vocal_db": harm_to_voc_db,
        "harmony_peak_window_to_vocal_db": harm_peak_to_voc_db,
        "cross_register_semitones": cross_reg_st,
        "original_harmony_leak_risk": leak_risk,
        "recommended_harmony_source": rec_src,
        "reason": reason,
    }
