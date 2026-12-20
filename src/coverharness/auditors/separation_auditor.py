#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/separation_auditor.py - 输入源质量与分轨干净度（人声残留/削波/带宽）质检插件
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _db, _to_mono
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


def inspect_audio_source_quality(wav_path: Path) -> Dict[str, Any]:
    """检测输入音源的有效高频截止频率（识别低码率二压）与数字削波比例。"""
    import numpy as np
    import soundfile as sf

    if not wav_path.is_file():
        return {"measured": False}
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.size == 0:
        return {"measured": False}

    clipped_pct = round(float(np.mean(np.abs(y) >= 0.998) * 100.0), 4)
    ym = _to_mono(y)
    seg = ym[: min(len(ym), sr * 30)]
    n_fft = 4096
    hop = 1024
    if len(seg) < n_fft:
        return {"measured": True, "clipped_pct": clipped_pct, "effective_cutoff_hz": round(sr * 0.45, 0)}

    n_frames = (len(seg) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        seg, shape=(n_frames, n_fft), strides=(seg.strides[0] * hop, seg.strides[0])
    )
    win = np.hanning(n_fft).astype(np.float32)
    psd = np.mean(np.abs(np.fft.rfft(frames * win[None, :], axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    ref_mask = (freqs >= 1000.0) & (freqs <= 4000.0)
    ref_db = 10.0 * float(np.log10(max(float(np.mean(psd[ref_mask])), 1e-12)))

    # 从 20kHz 向下扫描，找到能量高于参考区 -55dB 的最高有效频点
    cutoff_hz = 20000.0
    for f_top in range(min(20000, int(sr * 0.48)), 8000, -500):
        m = (freqs >= f_top - 500) & (freqs <= f_top)
        if np.any(m):
            band_db = 10.0 * float(np.log10(max(float(np.mean(psd[m])), 1e-12)))
            if band_db >= ref_db - 55.0:
                cutoff_hz = float(f_top)
                break

    return {
        "measured": True,
        "sample_rate": sr,
        "clipped_pct": clipped_pct,
        "effective_cutoff_hz": round(cutoff_hz, 0),
        "is_low_bitrate_suspect": bool(cutoff_hz < 15500.0),
    }


@AUDITORS.register("separation_auditor")
class SeparationAuditor(AuditorPlugin):
    """检测输入源带宽/削波，以及分轨后伴奏中是否残留原唱中频（Vocal Bleed）"""

    description = "分轨质检：输入源有效高频带宽与削波预检 + 伴奏轨原唱中频残留相关性评估"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfilt

        cfg = params or {}
        max_bleed_corr = float(cfg.get("max_bleed_corr", 0.16))
        max_clipped_pct = float(cfg.get("max_clipped_pct", 0.5))

        input_wav = Path(targets.get("input_wav", ctx.input_wav))
        voc_wav = Path(targets.get("vocal_wav", ctx.clean_vocals_wav))
        inst_wav = Path(targets.get("inst_wav", ctx.instrumental_base_wav))

        src_q = inspect_audio_source_quality(input_wav)
        bleed_corr = 0.0
        bleed_measured = False

        if voc_wav.is_file() and inst_wav.is_file():
            vy, vsr = sf.read(str(voc_wav), dtype="float32")
            iy, isr = sf.read(str(inst_wav), dtype="float32")
            vm = _to_mono(vy)
            im = _to_mono(iy)
            n = min(len(vm), len(im))
            if vsr == isr and n >= vsr:
                nyq = vsr * 0.5
                sos = butter(2, [350.0 / nyq, min(3500.0, nyq * 0.9) / nyq], btype="band", output="sos")
                vb = sosfilt(sos, vm[:n]).astype(np.float32)
                ib = sosfilt(sos, im[:n]).astype(np.float32)
                hop = max(1, int(vsr * 0.02))
                nf = n // hop
                v_rms = np.sqrt(np.mean(vb[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                i_rms = np.sqrt(np.mean(ib[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                act = v_rms >= max(float(np.percentile(v_rms, 85)) * 0.15, 0.01)
                if int(act.sum()) >= 10:
                    # 在人声活跃帧计算人声与伴奏中频波形的绝对归一化互相关（专抓同相原唱残留）
                    va = vb[: nf * hop].reshape(nf, hop)[act].ravel()
                    ia = ib[: nf * hop].reshape(nf, hop)[act].ravel()
                    denom = float(np.linalg.norm(va) * np.linalg.norm(ia)) + 1e-9
                    bleed_corr = round(abs(float(np.dot(va, ia))) / denom, 4)
                    bleed_measured = True

        warnings: List[str] = []
        if src_q.get("is_low_bitrate_suspect"):
            warnings.append(
                f"输入音源有效高频截止约 {src_q['effective_cutoff_hz']:.0f} Hz（疑似低码率二压音频），建议尽量换用无损/高码率音源"
            )
        if src_q.get("measured") and float(src_q.get("clipped_pct", 0.0)) > max_clipped_pct:
            warnings.append(
                f"输入音源削波样本占比 {src_q['clipped_pct']:.2f}% (阈值 <= {max_clipped_pct:.2f}%)，分离与转换可能残留爆音"
            )
        if bleed_measured and bleed_corr > max_bleed_corr:
            warnings.append(
                f"伴奏轨 350-3500Hz 与主唱同相残留相关性偏高 ({bleed_corr:.3f} > {max_bleed_corr:.2f})，"
                f"升调后可能出现原唱幽灵声，建议做二遍 Debleed 或检查分离模型"
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "metrics": {
                "source_quality": src_q,
                "bleed_measured": bleed_measured,
                "inst_vocal_bleed_corr": bleed_corr,
            },
        }
