#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/roughness_auditor.py - 干声声码器干涩/颗粒感客观质检插件
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _to_mono
from ..character import normalize_character_profile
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
        cfg = params or {}
        max_flat_ratio = float(cfg.get("max_flatness_ratio", 1.85))
        bad_span_ratio_th = float(cfg.get("bad_span_ratio_threshold", 2.8))

        # 角色特质护栏：摇滚/怒音/撕裂感角色天生谐波粗糙度偏高，放宽阈值防止误杀角色灵魂
        char_profile = normalize_character_profile(targets.get("character_profile") or {})
        traits_str = str(char_profile.get("acoustic_traits", "")).lower()
        is_gritty_char = any(k in traits_str for k in ("grit", "raspy", "growl", "rock", "怒音", "撕裂", "颗粒", "摇滚"))
        if is_gritty_char:
            max_flat_ratio += 0.35
            bad_span_ratio_th += 0.55

        conv_y, csr = sf.read(str(conv_path), dtype="float32")
        src_y, ssr = sf.read(str(src_path), dtype="float32")
        conv_m = _to_mono(conv_y)
        src_m = _to_mono(src_y)
        if csr != 22050:
            conv_m = librosa.resample(conv_m, orig_sr=csr, target_sr=22050)
        if ssr != 22050:
            src_m = librosa.resample(src_m, orig_sr=ssr, target_sr=22050)

        n = min(len(conv_m), len(src_m))
        conv_m, src_m = conv_m[:n], src_m[:n]

        def _frame_flatness_and_rms(y):
            S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
            freqs = librosa.fft_frequencies(sr=22050, n_fft=2048)
            rms = np.sqrt(np.mean(S, axis=0))
            band = S[(freqs >= 1000.0) & (freqs <= 5000.0)] + 1e-12
            geo = np.exp(np.mean(np.log(band), axis=0))
            arith = np.mean(band, axis=0)
            return geo / arith, rms

        src_f, src_rms = _frame_flatness_and_rms(src_m)
        conv_f, conv_rms = _frame_flatness_and_rms(conv_m)
        nf = min(len(src_f), len(conv_f))
        src_f, src_rms, conv_f, conv_rms = src_f[:nf], src_rms[:nf], conv_f[:nf], conv_rms[:nf]

        src_active = src_rms >= max(float(np.percentile(src_rms, 85)) * 0.15, 1e-4)
        conv_active = conv_rms >= max(float(np.percentile(conv_rms, 85)) * 0.15, 1e-4)
        active = src_active & conv_active

        src_flat = float(np.median(src_f[active])) if int(active.sum()) >= 5 else 0.0
        conv_flat = float(np.median(conv_f[active])) if int(active.sum()) >= 5 else 0.0
        ratio = round(conv_flat / max(src_flat, 1e-9), 3) if src_flat > 0 else 1.0

        # 0.5s 滑窗（步长 0.25s）局部坏点定位（专抓单句声码器撕裂/金属电音）
        frame_sec = 512.0 / 22050.0
        win_f = max(4, int(round(0.50 / frame_sec)))
        hop_f = max(2, int(round(0.25 / frame_sec)))
        raw_bad: List[Dict[str, Any]] = []
        for s in range(0, max(1, nf - win_f + 1), hop_f):
            e = min(nf, s + win_f)
            a_seg = active[s:e]
            if int(a_seg.sum()) < max(3, win_f // 3):
                continue
            w_src = float(np.median(src_f[s:e][a_seg]))
            w_conv = float(np.median(conv_f[s:e][a_seg]))
            w_ratio = w_conv / max(w_src, 1e-9)
            if w_ratio > bad_span_ratio_th and w_conv > 0.04:
                raw_bad.append(
                    {
                        "start_sec": round(s * frame_sec, 2),
                        "end_sec": round(e * frame_sec, 2),
                        "flatness_ratio": round(w_ratio, 2),
                        "type": "local_vocoder_roughness",
                    }
                )

        # 合并重叠或相邻的局部坏点区间
        bad_spans: List[Dict[str, Any]] = []
        for item in raw_bad:
            if bad_spans and item["start_sec"] <= bad_spans[-1]["end_sec"] + 0.15:
                bad_spans[-1]["end_sec"] = max(bad_spans[-1]["end_sec"], item["end_sec"])
                bad_spans[-1]["flatness_ratio"] = max(bad_spans[-1]["flatness_ratio"], item["flatness_ratio"])
            else:
                bad_spans.append(item)

        engine = str(targets.get("engine") or (targets.get("convert_cfg") or {}).get("engine") or "").lower()
        is_seedvc = engine == "seed_vc"
        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        if ratio > max_flat_ratio:
            warnings.append(
                f"转换干声 1-5kHz 颗粒/干涩度偏高 (平坦度比值 {ratio:.2f}x > {max_flat_ratio:.2f}x)，"
                f"建议在 mix.vocal_chain 中启用 tube_warmth (mix=0.25~0.35) 或关闭前级硬门限"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[tube_warmth].mix",
                    "action": "increase",
                    "suggested_delta": 0.10,
                    "bounds": [0.15, 0.38],
                    "reason": f"1-5kHz 频谱平坦度比值 {ratio:.2f}x 偏高，增加电子管温润染色平滑声码器颗粒感",
                    "spans": [],
                }
            )
        if bad_spans:
            warnings.append(
                f"滑窗检测到 {len(bad_spans)} 处局部干涩/电音坏点（如 {bad_spans[0]['start_sec']}s~"
                f"{bad_spans[0]['end_sec']}s, ratio={bad_spans[0]['flatness_ratio']:.2f}x），可针对该区间局部重跑或切引擎"
            )
            repair_hints.append(
                {
                    "param_path": "convert.span_overrides",
                    "action": "add_span_patch",
                    "suggested_delta": (
                        {"diffusion_steps": 50, "cfg_rate": 0.62}
                        if is_seedvc
                        else {"f0_method": "crepe", "index_rate": 0.22}
                    ),
                    "bounds": [0.50, 0.80] if is_seedvc else [0.15, 0.35],
                    "reason": (
                        f"定位到 {len(bad_spans)} 处局部干涩坏点，建议通过 convert.span_overrides 提高 diffusion_steps 或更换该段 ref_key"
                        if is_seedvc
                        else f"定位到 {len(bad_spans)} 处局部声码器干涩坏点，建议通过 convert.span_overrides 局部重跑或切换 seed_vc"
                    ),
                    "spans": [{"start_sec": b["start_sec"], "end_sec": b["end_sec"]} for b in bad_spans[:5]],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "source_midhigh_flatness": round(src_flat, 5),
                "converted_midhigh_flatness": round(conv_flat, 5),
                "roughness_flatness_ratio": ratio,
                "gritty_character_guard": is_gritty_char,
                "bad_spans": bad_spans,
            },
        }
