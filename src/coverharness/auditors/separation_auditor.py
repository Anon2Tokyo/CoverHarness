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
    n_fft = 4096
    hop = 1024
    if len(ym) < n_fft:
        return {"measured": True, "sample_rate": sr, "clipped_pct": clipped_pct, "effective_cutoff_hz": round(sr * 0.45, 0), "is_low_bitrate_suspect": False}

    # 全曲分层抽样（<=60s 全量扫描；>60s 均匀取 6 段 10s 活跃窗），消除仅扫前 30s 静音/前奏盲区
    if len(ym) <= sr * 60:
        slices = [ym]
    else:
        win_len = sr * 10
        starts = np.linspace(0, len(ym) - win_len, 6, dtype=int)
        slices = [ym[s : s + win_len] for s in starts]
        active_slices = [sl for sl in slices if float(np.sqrt(np.mean(sl ** 2))) >= 0.005]
        if active_slices:
            slices = active_slices

    win = np.hanning(n_fft).astype(np.float32)
    psd_sum = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    total_frames = 0
    for seg in slices:
        if len(seg) < n_fft:
            continue
        n_frames = (len(seg) - n_fft) // hop + 1
        if n_frames <= 0:
            continue
        frames = np.lib.stride_tricks.as_strided(
            seg, shape=(n_frames, n_fft), strides=(seg.strides[0] * hop, seg.strides[0])
        )
        psd_sum += np.sum(np.abs(np.fft.rfft(frames * win[None, :], axis=1)) ** 2, axis=0)
        total_frames += n_frames
    psd = psd_sum / max(total_frames, 1)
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


def detect_solo_backing_spans(
    vocals_wav: Path,
    backing_wav: Path,
    min_duration_sec: float = 1.2,
    bridge_gap_sec: float = 0.65,
    backing_rel_ratio: float = 0.22,
    lead_silence_ratio: float = 0.08,
    dominance_ratio: float = 5.0,
) -> List[Dict[str, Any]]:
    """
    检测 Karaoke 模型将独唱/说唱/戏腔段落误分入 backing_vocals.wav 的区间：
    同时满足（1）主唱近乎静音；（2）和声轨能量接近正常主唱电平；（3）和声显著压倒主唱（>=14dB）且持续 >= min_duration_sec。
    """
    import numpy as np
    import soundfile as sf

    if not (vocals_wav.is_file() and backing_wav.is_file()):
        return []
    vy, vsr = sf.read(str(vocals_wav), dtype="float32")
    by, bsr = sf.read(str(backing_wav), dtype="float32")
    if vsr != bsr or vy.size == 0 or by.size == 0:
        return []

    vm = _to_mono(vy)
    bm = _to_mono(by)
    n = min(len(vm), len(bm))
    hop = max(1, int(round(vsr * 0.05)))  # 50ms 帧
    nf = n // hop
    if nf < 4:
        return []

    v_rms = np.sqrt(np.mean(vm[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    b_rms = np.sqrt(np.mean(bm[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)

    lead_active_th = max(float(np.percentile(v_rms, 85)) * 0.20, 0.01)
    lead_active = v_rms >= lead_active_th
    if int(lead_active.sum()) < 5:
        return []
    lead_ref = float(np.median(v_rms[lead_active]))

    back_loud_th = max(lead_ref * backing_rel_ratio, 0.015)
    lead_quiet_th = max(lead_ref * lead_silence_ratio, 0.003)

    raw_mask = (b_rms >= back_loud_th) & (v_rms <= lead_quiet_th) & (b_rms >= v_rms * dominance_ratio)
    if not np.any(raw_mask):
        return []

    # 桥接短于 bridge_gap_sec 的词间停顿/气口，避免说唱句内被切碎
    frame_sec = hop / float(vsr)
    max_gap_frames = max(1, int(round(bridge_gap_sec / frame_sec)))
    mask = raw_mask.copy()
    idx = np.where(mask)[0]
    for k in range(len(idx) - 1):
        gap = idx[k + 1] - idx[k] - 1
        if 0 < gap <= max_gap_frames:
            # 仅当气口期间主唱依然静音时才桥接，避免把真主唱切进来
            if np.all(v_rms[idx[k] + 1 : idx[k + 1]] <= lead_quiet_th * 1.5):
                mask[idx[k] + 1 : idx[k + 1]] = True

    min_frames = max(2, int(round(min_duration_sec / frame_sec)))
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
                        "duration_sec": round((i - start) * frame_sec, 2),
                        "backing_rms_db": round(_db(float(np.median(b_rms[start:i]))), 1),
                        "lead_rms_db": round(_db(float(np.median(v_rms[start:i]))), 1),
                    }
                )
            start = None
    if start is not None and (nf - start) >= min_frames:
        spans.append(
            {
                "start_sec": round(start * frame_sec, 2),
                "end_sec": round(nf * frame_sec, 2),
                "duration_sec": round((nf - start) * frame_sec, 2),
                "backing_rms_db": round(_db(float(np.median(b_rms[start:nf]))), 1),
                "lead_rms_db": round(_db(float(np.median(v_rms[start:nf]))), 1),
            }
        )
    return spans


@AUDITORS.register("separation_auditor")
class SeparationAuditor(AuditorPlugin):
    """检测输入源带宽/削波，以及分轨后伴奏中是否残留原唱中频（Vocal Bleed）与主唱误分入和声轨问题"""

    description = "分轨质检：输入源有效高频带宽与削波预检 + 伴奏轨原唱中频残留 + 独唱/说唱误分入和声轨检测"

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
        repair_hints: List[Dict[str, Any]] = []
        if src_q.get("is_low_bitrate_suspect"):
            warnings.append(
                f"输入音源有效高频截止约 {src_q['effective_cutoff_hz']:.0f} Hz（疑似低码率二压音频），建议尽量换用无损/高码率音源"
            )
            repair_hints.append(
                {
                    "param_path": "prep.source",
                    "action": "replace_source",
                    "suggested_delta": "lossless_or_320k",
                    "bounds": [],
                    "reason": f"音源有效截止频率仅 {src_q['effective_cutoff_hz']:.0f} Hz",
                    "spans": [],
                }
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
            repair_hints.append(
                {
                    "param_path": "prep.debleed_inst",
                    "action": "set",
                    "suggested_delta": True,
                    "bounds": [False, True],
                    "reason": f"伴奏原唱中频残留相关性 {bleed_corr:.3f} > {max_bleed_corr:.2f}，建议重跑 prep --debleed-inst",
                    "spans": [],
                }
            )

        lead_wav = Path(targets.get("lead_vocal_wav", ctx.vocals_wav))
        backing_wav = Path(targets.get("backing_wav", ctx.backing_vocals_wav))
        solo_backing_spans = detect_solo_backing_spans(lead_wav, backing_wav)
        solo_backing_total_sec = round(sum(float(s["duration_sec"]) for s in solo_backing_spans), 2)
        if solo_backing_spans and solo_backing_total_sec >= 1.0:
            preview = ", ".join(f"{s['start_sec']:.1f}~{s['end_sec']:.1f}s" for s in solo_backing_spans[:3])
            warnings.append(
                f"检测到 {len(solo_backing_spans)} 处疑似独唱/说唱段落被误分入和声轨（总计 {solo_backing_total_sec:.1f}s，如 {preview}），"
                f"请启用 solo_backing_rescue 或检查 Karaoke 分离结果"
            )
            repair_hints.append(
                {
                    "param_path": "prep.rescue_solo_backing",
                    "action": "set",
                    "suggested_delta": True,
                    "bounds": [False, True],
                    "reason": f"检测到 {solo_backing_total_sec:.1f}s 疑似独唱误入和声轨",
                    "spans": [{"start_sec": s["start_sec"], "end_sec": s["end_sec"]} for s in solo_backing_spans[:5]],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "source_quality": src_q,
                "bleed_measured": bleed_measured,
                "inst_vocal_bleed_corr": bleed_corr,
                "solo_backing_spans": solo_backing_spans,
                "solo_backing_total_sec": solo_backing_total_sec,
            },
        }
