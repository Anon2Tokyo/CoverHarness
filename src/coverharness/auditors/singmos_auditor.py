#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/singmos_auditor.py - 歌唱专用神经自然度 (SingMOS-Pro) 与可选 ASR 咬字清晰度质检插件

依赖按需加载、优雅降级：
  - SingMOS-Pro: torch.hub("South-Twilight/SingMOS:v1.1.2", "singmos_pro")，专门针对歌唱合成/翻唱训练 (ICASSP 2026)
  - 可选 ASR 咬字检查: faster_whisper / openai-whisper 对比原唱与转换干声的字符错误率 (CER)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _to_mono
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


def _normalized_cer(ref_text: str, hyp_text: str) -> float:
    """计算忽略标点空白后的标准字符编辑距离错误率 (CER)。"""
    import re

    a = re.sub(r"[\s\W_]+", "", (ref_text or "").lower())
    b = re.sub(r"[\s\W_]+", "", (hyp_text or "").lower())
    if not a:
        return 0.0
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(float(dp[n]) / float(m), 4)


@AUDITORS.register("singmos_auditor")
class SingMosAuditor(AuditorPlugin):
    """歌唱专用神经 MOS 自然度质检（SingMOS-Pro）+ 可选 ASR 咬字清晰度对比"""

    description = "歌唱神经质检 (SingMOS-Pro ICASSP 2026 + 可选 ASR CER)，评估歌唱自然度与咬字清晰度"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import librosa
        import numpy as np
        import soundfile as sf

        cfg = params or {}
        min_mos = float(cfg.get("min_singmos", 3.35))
        max_cer = float(cfg.get("max_asr_cer", 0.35))
        check_asr = bool(cfg.get("check_asr", False))
        conv_path = Path(targets["converted_wav"])
        src_path = Path(targets.get("source_wav", ctx.clean_vocals_wav))

        if not conv_path.is_file():
            return {"passed": True, "warnings": [], "repair_hints": [], "metrics": {"skipped": f"缺少音频: {conv_path}"}}

        y, sr = sf.read(str(conv_path), dtype="float32")
        ym = _to_mono(y)
        y_16k = librosa.resample(ym, orig_sr=sr, target_sr=16000) if sr != 16000 else ym.astype(np.float32)

        # 提取活跃唱段（最多分层抽样 30s）供 SingMOS 推理，避免长静音拉低评分
        hop = 160
        nf = len(y_16k) // hop
        if nf < 50:
            return {"passed": True, "warnings": [], "repair_hints": [], "metrics": {"skipped": "有效唱段过短"}}
        rms = np.sqrt(np.mean(y_16k[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        act_idx = np.where(rms >= max(float(np.percentile(rms, 85)) * 0.15, 0.008))[0]
        if len(act_idx) < 50:
            return {"passed": True, "warnings": [], "repair_hints": [], "metrics": {"skipped": "活跃唱段不足"}}
        if len(act_idx) > 3000:
            act_idx = act_idx[np.linspace(0, len(act_idx) - 1, 3000, dtype=int)]
        voiced_16k = np.concatenate([y_16k[i * hop : (i + 1) * hop] for i in act_idx]).astype(np.float32)

        score_fn = cfg.get("_score_fn")
        singmos_score: Optional[float] = None
        skip_reason: Optional[str] = None

        if callable(score_fn):
            singmos_score = round(float(score_fn(voiced_16k, 16000)), 3)
        else:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
                predictor = torch.hub.load(
                    "South-Twilight/SingMOS:v1.1.2",
                    "singmos_pro",
                    trust_repo=True,
                )
                predictor = predictor.to(device).eval()
                # 按 8s 窗口分块打分取中位数防止 OOM
                chunk_n = 16000 * 8
                scores: List[float] = []
                with torch.no_grad():
                    for s0 in range(0, len(voiced_16k), chunk_n):
                        seg = voiced_16k[s0 : min(len(voiced_16k), s0 + chunk_n)]
                        if len(seg) < 16000:
                            continue
                        wav_t = torch.from_numpy(seg).unsqueeze(0).to(device)
                        len_t = torch.tensor([len(seg)], dtype=torch.long, device=device)
                        sc = predictor(wav_t, len_t)
                        scores.append(float(sc.squeeze().cpu().item()))
                del predictor
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if scores:
                    singmos_score = round(float(np.median(scores)), 3)
            except Exception as exc:
                skip_reason = f"SingMOS-Pro 未加载/离线 ({exc})"

        # 可选 ASR 咬字清晰度对比
        asr_cer: Optional[float] = None
        asr_fn = cfg.get("_asr_fn")
        if check_asr and src_path.is_file():
            try:
                if callable(asr_fn):
                    ref_txt = str(asr_fn(src_path))
                    hyp_txt = str(asr_fn(conv_path))
                    asr_cer = _normalized_cer(ref_txt, hyp_txt)
                else:
                    from faster_whisper import WhisperModel  # type: ignore

                    model = WhisperModel(str(cfg.get("whisper_model", "small")), device="cpu", compute_type="int8")
                    ref_segs, _ = model.transcribe(str(src_path))
                    hyp_segs, _ = model.transcribe(str(conv_path))
                    ref_txt = "".join(s.text for s in ref_segs)
                    hyp_txt = "".join(s.text for s in hyp_segs)
                    asr_cer = _normalized_cer(ref_txt, hyp_txt)
            except Exception:
                asr_cer = None

        if singmos_score is None and asr_cer is None:
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "metrics": {
                    "skipped": skip_reason or "SingMOS-Pro 未安装",
                    "install_hint": "torch.hub.load('South-Twilight/SingMOS:v1.1.2', 'singmos_pro', trust_repo=True)",
                },
            }

        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        if singmos_score is not None and singmos_score < min_mos:
            warnings.append(
                f"SingMOS-Pro 歌唱自然度评分偏低 ({singmos_score:.2f} < {min_mos:.2f})，存在明显电音或音色不自然"
            )
            repair_hints.append(
                {
                    "param_path": "convert.params.index_rate",
                    "action": "decrease",
                    "suggested_delta": -0.15,
                    "bounds": [0.15, 0.65],
                    "reason": f"SingMOS-Pro={singmos_score:.2f} < {min_mos:.2f}，降低检索过拟合或对坏句切换 seed_vc/crepe",
                    "spans": [],
                }
            )
        if asr_cer is not None and asr_cer > max_cer:
            warnings.append(
                f"ASR 咬字清晰度偏差偏高 (CER={asr_cer:.2f} > {max_cer:.2f})，存在吃字或辅音含糊"
            )
            repair_hints.append(
                {
                    "param_path": "convert.params.protect",
                    "action": "decrease",
                    "suggested_delta": -0.10,
                    "bounds": [0.20, 0.45],
                    "reason": f"ASR CER={asr_cer:.2f} > {max_cer:.2f}，在 Applio 中调低 protect 可增强清辅音咬字保护",
                    "spans": [],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "singmos_pro_score": singmos_score,
                "min_singmos_threshold": min_mos,
                "asr_cer_vs_source": asr_cer,
            },
        }
