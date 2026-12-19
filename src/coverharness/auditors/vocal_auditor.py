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
        max_sil_rms_db = float(cfg.get("max_silence_rms_db", -46.0))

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

        warnings: List[str] = []
        if harsh_delta > max_harsh_delta:
            warnings.append(
                f"干声 2.5-6.5kHz 存在感/刺耳区偏高 {harsh_delta:+.2f} dB (阈值 <= {max_harsh_delta:+.1f} dB)，"
                f"建议在 mix.vocal_eq_dynamics 中削减 presence_db 或降低 RVC index_rate"
            )
        if warmth_delta < -3.0:
            warnings.append(
                f"干声 150-350Hz 中低频暖度偏薄 {warmth_delta:+.2f} dB，建议在 mix 中适当提升 warm_db (+1.0~+2.5 dB)"
            )
        if sil_leak_rms_db > max_sil_rms_db:
            warnings.append(
                f"原唱静音段残留杂音/拖音 RMS={sil_leak_rms_db:.1f} dBFS (阈值 <= {max_sil_rms_db:.1f} dBFS)，"
                f"建议收紧 gate_close_threshold 或降低 rms_mix_rate"
            )

        passed = len(warnings) == 0
        return {
            "passed": passed,
            "warnings": warnings,
            "metrics": {
                "harsh_2500_6500_delta_db": harsh_delta,
                "warmth_150_350_delta_db": warmth_delta,
                "silence_leak_rms_db": sil_leak_rms_db,
                "silence_leak_peak_db": sil_leak_peak_db,
                "source_dynamic_range_db": src_dyn,
                "converted_dynamic_range_db": conv_dyn,
                "converted_active_rms_db": conv_active_rms_db,
                "converted_spectral": conv_spec,
            },
        }
