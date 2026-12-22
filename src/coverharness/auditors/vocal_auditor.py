#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/vocal_auditor.py - 干声自动质检插件 -> vocal_audit.json
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _band_energies_db, _db, _to_mono
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


@AUDITORS.register("vocal_artifact_auditor")
class VocalArtifactAuditor(AuditorPlugin):
    """检测转换干声的干涩刺耳偏移 (2.5-6.5kHz)、静音段拖音残留与动态范围异常"""

    description = "干声质检：2.5-6.5kHz 刺耳偏移、静音残留 RMS 拖音检测、动态范围对标"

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
        max_harsh_delta = float(cfg.get("max_harsh_delta_db", 2.5))
        max_fatigue_delta = float(cfg.get("max_fatigue_2k_4k2_delta_db", 3.0))
        max_sil_rms_db = float(cfg.get("max_silence_rms_db", -46.0))
        max_sib_crest_db = float(cfg.get("max_sibilance_crest_db", -4.0))
        max_sib_delta = float(cfg.get("max_sibilance_delta_db", 3.5))

        conv_y, csr = sf.read(str(conv_path), dtype="float32")
        src_y, ssr = sf.read(str(src_path), dtype="float32")
        conv_m = _to_mono(conv_y)
        src_m = _to_mono(src_y)
        if csr != ssr:
            conv_m = librosa.resample(conv_m, orig_sr=csr, target_sr=ssr)
            csr = ssr

        n = min(len(conv_m), len(src_m))
        conv_m, src_m = conv_m[:n], src_m[:n]

        # 1. 4 频段频谱对比（重点盯防 2.5-6.5kHz 干涩刺耳区）
        src_spec = _band_energies_db(src_m, csr)
        conv_spec = _band_energies_db(conv_m, csr)
        harsh_delta = round(
            conv_spec.get("presence_harsh_2500_6500_rel_db", 0.0)
            - src_spec.get("presence_harsh_2500_6500_rel_db", 0.0),
            2,
        )
        warmth_delta = round(
            conv_spec.get("warmth_150_350_rel_db", 0.0)
            - src_spec.get("warmth_150_350_rel_db", 0.0),
            2,
        )

        # 1.5 M11.4: 2.0-4.2kHz 听觉疲劳窄带相对能量偏移（专抓被宽带 2.5-6.5kHz 均值掩盖的刺耳尖峰）
        def _fatigue_2k_4k2_rel_db(y_arr, rate: int) -> float:
            if len(y_arr) < 4096 or rate < 10000:
                return 0.0
            n_fft_f = 4096
            hop_f = 1024
            nf_f = max(1, (len(y_arr) - n_fft_f) // hop_f)
            frames_f = np.lib.stride_tricks.as_strided(
                y_arr,
                shape=(nf_f, n_fft_f),
                strides=(y_arr.strides[0] * hop_f, y_arr.strides[0]),
            )
            r_f = np.sqrt(np.mean(frames_f ** 2, axis=1) + 1e-12)
            act_f = r_f >= max(float(np.percentile(r_f, 85)) * 0.15, 0.01)
            if int(act_f.sum()) < 3:
                act_f = np.ones(nf_f, dtype=bool)
            win_f = np.hanning(n_fft_f).astype(np.float32)
            psd_f = np.mean(np.abs(np.fft.rfft(frames_f[act_f] * win_f[None, :], axis=1)) ** 2, axis=0)
            freqs_f = np.fft.rfftfreq(n_fft_f, d=1.0 / rate)
            e_fat = float(np.sum(psd_f[(freqs_f >= 2000.0) & (freqs_f <= 4200.0)])) + 1e-12
            e_body = float(np.sum(psd_f[(freqs_f >= 350.0) & (freqs_f <= 1800.0)])) + 1e-12
            return round(10.0 * float(np.log10(e_fat / e_body)), 2)

        fatigue_2k_4k2_delta = round(_fatigue_2k_4k2_rel_db(conv_m, csr) - _fatigue_2k_4k2_rel_db(src_m, csr), 2)

        # 2. 原唱静音段残留（专抓 Seed-VC 拖音、呼吸杂音与底噪）
        hop = max(1, int(csr * 0.02))
        nf = n // hop
        src_rms = np.sqrt(np.mean(src_m[: nf * hop].reshape(nf, hop) ** 2, axis=1))
        conv_rms = np.sqrt(np.mean(conv_m[: nf * hop].reshape(nf, hop) ** 2, axis=1))
        sil_mask = src_rms < 0.005
        act_mask = src_rms >= 0.025

        if np.any(sil_mask):
            sil_leak_rms_db = round(_db(float(np.sqrt(np.mean(conv_rms[sil_mask] ** 2)))), 2)
            sil_leak_peak_db = round(_db(float(np.max(conv_rms[sil_mask]))), 2)
        else:
            sil_leak_rms_db = -90.0
            sil_leak_peak_db = -90.0

        # 3. 活跃唱段动态范围 (P90 - P20) 对比
        if np.any(act_mask):
            src_dyn = round(
                _db(float(np.percentile(src_rms[act_mask], 90)))
                - _db(float(np.percentile(src_rms[act_mask], 20))),
                2,
            )
            conv_dyn = round(
                _db(float(np.percentile(conv_rms[act_mask], 90)))
                - _db(float(np.percentile(conv_rms[act_mask], 20))),
                2,
            )
            conv_active_rms_db = round(_db(float(np.sqrt(np.mean(conv_rms[act_mask] ** 2)))), 2)
        else:
            src_dyn = conv_dyn = 0.0
            conv_active_rms_db = -90.0

        # 4. 6-9kHz 齿音瞬态尖峰检测 (Sibilance Crest & Peak Hz)
        def _sibilance_metrics(y_arr, rate):
            from scipy.signal import butter, sosfilt

            nyq = rate * 0.5
            if nyq <= 9500.0 or len(y_arr) < 4096:
                return -90.0, 7200.0
            sos_sib = butter(2, [5800.0 / nyq, 9200.0 / nyq], btype="band", output="sos")
            sos_body = butter(2, [350.0 / nyq, 2500.0 / nyq], btype="band", output="sos")
            y_sib = sosfilt(sos_sib, y_arr).astype(np.float32)
            y_body = sosfilt(sos_body, y_arr).astype(np.float32)
            h_s = max(1, int(rate * 0.02))
            nf_s = len(y_arr) // h_s
            sib_rms = np.sqrt(np.mean(y_sib[: nf_s * h_s].reshape(nf_s, h_s) ** 2, axis=1) + 1e-12)
            body_rms = np.sqrt(np.mean(y_body[: nf_s * h_s].reshape(nf_s, h_s) ** 2, axis=1) + 1e-12)
            act_s = body_rms >= max(float(np.percentile(body_rms, 85)) * 0.15, 0.008)
            if int(act_s.sum()) < 5:
                return -90.0, 7200.0
            crest_db = round(_db(float(np.percentile(sib_rms[act_s], 95))) - _db(float(np.median(body_rms[act_s]))), 2)
            # 全曲活跃齿音突发帧（P80 以上）加窗平均 PSD，精确定位主峰频率（消除仅扫前 30s 盲区）
            sib_top_th = float(np.percentile(sib_rms[act_s], 80))
            burst_idx = np.where(act_s & (sib_rms >= sib_top_th))[0]
            if len(burst_idx) > 600:
                burst_idx = burst_idx[np.linspace(0, len(burst_idx) - 1, 600, dtype=int)]
            win_fft = min(2048, max(512, h_s * 2))
            hann_s = np.hanning(win_fft).astype(np.float32)
            psd_acc = np.zeros(win_fft // 2 + 1, dtype=np.float64)
            valid_cnt = 0
            for fi in burst_idx:
                c0 = int(fi * h_s)
                c1 = c0 + win_fft
                if c1 > len(y_sib):
                    c0 = max(0, len(y_sib) - win_fft)
                    c1 = c0 + win_fft
                if c1 <= len(y_sib):
                    psd_acc += np.abs(np.fft.rfft(y_sib[c0:c1] * hann_s)) ** 2
                    valid_cnt += 1
            if valid_cnt > 0:
                freqs_s = np.fft.rfftfreq(win_fft, d=1.0 / rate)
                m_band = (freqs_s >= 5800.0) & (freqs_s <= 9200.0)
                peak_hz = float(freqs_s[m_band][int(np.argmax(psd_acc[m_band]))]) if np.any(m_band) else 7200.0
            else:
                peak_hz = 7200.0
            return crest_db, round(peak_hz, 1)

        src_sib_crest, _ = _sibilance_metrics(src_m, csr)
        conv_sib_crest, conv_sib_peak_hz = _sibilance_metrics(conv_m, csr)
        sib_delta_db = round(conv_sib_crest - src_sib_crest, 2) if src_sib_crest > -80.0 else 0.0

        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        info_only_notes: List[str] = []

        # 对比原唱频段差值全部降级为 info_only_notes（防止跨性别/女声自然更亮被误杀）
        if harsh_delta > max_harsh_delta:
            info_only_notes.append(
                f"[info_only] 干声 2.5-6.5kHz 相对原唱偏移 {harsh_delta:+.2f} dB (参考值 <= {max_harsh_delta:+.1f} dB，已降级不拦截)"
            )
        if fatigue_2k_4k2_delta > max_fatigue_delta:
            info_only_notes.append(
                f"[info_only] 干声 2.0-4.2kHz 窄带相对原唱偏移 {fatigue_2k_4k2_delta:+.2f} dB (参考值 <= {max_fatigue_delta:+.1f} dB，已降级不拦截)"
            )
        if warmth_delta < -3.0:
            info_only_notes.append(
                f"[info_only] 干声 150-350Hz 中低频相对原唱偏移 {warmth_delta:+.2f} dB（已降级不拦截）"
            )
        if sib_delta_db > max_sib_delta:
            info_only_notes.append(
                f"[info_only] 干声 6-9kHz 齿音相对原唱差值 {sib_delta_db:+.2f} dB (参考值 <= {max_sib_delta:+.1f} dB，已降级不拦截)"
            )

        # 仅保留 2 项绝对硬排雷门禁置 passed = False
        if sil_leak_rms_db > max_sil_rms_db:
            warnings.append(
                f"原唱静音段残留杂音/拖音 RMS={sil_leak_rms_db:.1f} dBFS (阈值 <= {max_sil_rms_db:.1f} dBFS)，"
                f"建议收紧 gate_close_threshold 或降低 rms_mix_rate"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[source_soft_gate].enabled",
                    "action": "set",
                    "suggested_delta": True,
                    "bounds": [False, True],
                    "reason": f"静音段残留 RMS={sil_leak_rms_db:.1f} dBFS，确保启用 source_soft_gate 清理气尾底噪",
                    "spans": [],
                }
            )
        if conv_sib_crest > max_sib_crest_db:
            warnings.append(
                f"干声 6-9kHz 绝对齿音瞬态峰值过高 ({conv_sib_crest:+.2f} dB > {max_sib_crest_db:+.1f} dB，主峰约 {conv_sib_peak_hz:.0f} Hz)，"
                f"建议启用 dynamic_deesser (center_hz='auto', max_reduction_db=-4.0)"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[dynamic_deesser].center_hz",
                    "action": "set",
                    "suggested_delta": round(conv_sib_peak_hz, 0),
                    "bounds": [5800.0, 9200.0],
                    "reason": f"6-9kHz 绝对齿音峰值 {conv_sib_crest:+.2f} dB > {max_sib_crest_db:+.1f} dB，锁定主峰 {conv_sib_peak_hz:.0f} Hz 启用 dynamic_deesser",
                    "spans": [],
                }
            )

        passed = len(warnings) == 0
        return {
            "passed": passed,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "info_only_notes": info_only_notes,
            "metrics": {
                "harsh_2500_6500_delta_db": harsh_delta,
                "fatigue_2k_4k2_delta_db": fatigue_2k_4k2_delta,
                "warmth_150_350_delta_db": warmth_delta,
                "sibilance_6k_9k_crest_db": conv_sib_crest,
                "sibilance_6k_9k_delta_db": sib_delta_db,
                "sibilance_peak_hz": conv_sib_peak_hz,
                "silence_leak_rms_db": sil_leak_rms_db,
                "silence_leak_peak_db": sil_leak_peak_db,
                "source_dynamic_range_db": src_dyn,
                "converted_dynamic_range_db": conv_dyn,
                "converted_active_rms_db": conv_active_rms_db,
                "converted_spectral": conv_spec,
            },
        }
