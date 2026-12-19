#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/roughness_auditor.py - 干声声码器干涩/颗粒感客观质检插件
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _to_mono
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


@AUDITORS.register("vocal_roughness_auditor")
class VocalRoughnessAuditor(AuditorPlugin):
    """测量 1-5kHz 频谱平坦度与谐波平滑度，量化 40kHz 声码器干涩/颗粒感并给出润色建议"""

    description = "干涩度质检：对比原唱与转换干声 1-5kHz 频谱平坦度，量化声码器颗粒感"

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
        max_flat_ratio = float((params or {}).get("max_flatness_ratio", 1.85))

        conv_y, csr = sf.read(str(conv_path), dtype="float32")
        src_y, ssr = sf.read(str(src_path), dtype="float32")
        conv_m = _to_mono(conv_y)
        src_m = _to_mono(src_y)
        if csr != 22050:
            conv_m = librosa.resample(conv_m, orig_sr=csr, target_sr=22050)
        if ssr != 22050:
            src_m = librosa.resample(src_m, orig_sr=ssr, target_sr=22050)

        def _midhigh_flatness(y) -> float:
            S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
            freqs = librosa.fft_frequencies(sr=22050, n_fft=2048)
            rms = np.sqrt(np.mean(S, axis=0))
            active = rms >= max(float(np.percentile(rms, 85)) * 0.15, 1e-4)
            if int(active.sum()) < 5:
                return 0.0
            band = S[(freqs >= 1000.0) & (freqs <= 5000.0)][:, active] + 1e-12
            geo = np.exp(np.mean(np.log(band), axis=0))
            arith = np.mean(band, axis=0)
            return float(np.median(geo / arith))

        src_flat = _midhigh_flatness(src_m)
        conv_flat = _midhigh_flatness(conv_m)
        ratio = round(conv_flat / max(src_flat, 1e-9), 3)

        warnings: List[str] = []
        if ratio > max_flat_ratio:
            warnings.append(
                f"转换干声 1-5kHz 颗粒/干涩度偏高 (平坦度比值 {ratio:.2f}x > {max_flat_ratio:.2f}x)，"
                f"建议在 mix.vocal_chain 中启用 tube_warmth (mix=0.25~0.35) 或关闭前级硬门限"
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "metrics": {
                "source_midhigh_flatness": round(src_flat, 5),
                "converted_midhigh_flatness": round(conv_flat, 5),
                "roughness_flatness_ratio": ratio,
            },
        }
