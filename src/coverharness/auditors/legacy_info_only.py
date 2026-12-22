#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/legacy_info_only.py - 降级后的信息记录型质检插件（仅写日志与 metrics，永不拦截）

根据 CoverHarness v2.0 架构约束，以下 3 个神经评分插件已降级为 info_only=True：
  - AudioboxMixAuditor (audiobox_mix_auditor)
  - SingMosAuditor (singmos_auditor)
  - Utmos22Auditor (utmos22_auditor)
所有插件强制恒返回 passed=True, warnings=[], repair_hints=[], info_only=True。
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _to_mono
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


def _normalized_cer(ref_text: str, hyp_text: str) -> float:
    """计算忽略标点空白后的标准字符编辑距离错误率 (CER)。"""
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


@AUDITORS.register("audiobox_mix_auditor")
class AudioboxMixAuditor(AuditorPlugin):
    """Meta Audiobox-Aesthetics 感知美学记录（已降级 info_only=True，永不拦截）"""

    info_only: bool = True
    description = "[info_only] 感知美学记录 (Audiobox-Aesthetics)：仅记录 PQ/CE 差值日志，不拦截 passed"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = params or {}
        max_pq_drop = float(cfg.get("max_pq_drop", 0.55))
        max_ce_drop = float(cfg.get("max_ce_drop", 0.65))

        mix_path = Path(targets.get("eval_wav") or targets["mix_path"])
        orig_path = Path(targets.get("orig_mix_path", ctx.input_wav))
        if not mix_path.is_file():
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": [f"[info_only] 缺少成品: {mix_path}"],
                "metrics": {"skipped": f"缺少成品: {mix_path}"},
            }

        predict_fn = cfg.get("_predict_fn")
        mix_scores: Optional[Dict[str, float]] = None
        orig_scores: Optional[Dict[str, float]] = None

        if callable(predict_fn):
            mix_scores = dict(predict_fn(mix_path))
            if orig_path.is_file():
                orig_scores = dict(predict_fn(orig_path))
        else:
            try:
                import soundfile as sf
                import torch
                from audiobox_aesthetics.infer import initialize_predictor  # type: ignore

                def _load_item(p: Path) -> Dict[str, Any]:
                    try:
                        y, sr = sf.read(str(p), dtype="float32", always_2d=True)
                        return {"path": torch.from_numpy(y.T.copy()), "sample_rate": int(sr)}
                    except Exception:
                        return {"path": str(p)}

                predictor = initialize_predictor()
                batch = [_load_item(mix_path)]
                if orig_path.is_file():
                    batch.append(_load_item(orig_path))
                preds = predictor.forward(batch)
                if preds:
                    mix_scores = {k: round(float(v), 3) for k, v in preds[0].items()}
                    if len(preds) >= 2:
                        orig_scores = {k: round(float(v), 3) for k, v in preds[1].items()}
            except Exception as exc:
                note = f"[info_only] audiobox_aesthetics 未安装或加载失败 ({exc})"
                return {
                    "passed": True,
                    "warnings": [],
                    "repair_hints": [],
                    "info_only": True,
                    "info_notes": [note],
                    "metrics": {
                        "skipped": f"audiobox_aesthetics 未安装或加载失败 ({exc})",
                        "install_hint": "pip install audiobox_aesthetics",
                    },
                }

        if not mix_scores:
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": ["[info_only] 未获得美学评分"],
                "metrics": {"skipped": "未获得美学评分"},
            }

        pq_mix = float(mix_scores.get("PQ", 0.0))
        ce_mix = float(mix_scores.get("CE", 0.0))
        pq_delta = round(pq_mix - float(orig_scores["PQ"]), 3) if (orig_scores and "PQ" in orig_scores) else None
        ce_delta = round(ce_mix - float(orig_scores["CE"]), 3) if (orig_scores and "CE" in orig_scores) else None

        info_notes: List[str] = [f"[info_only] Audiobox PQ={pq_mix:.2f}, CE={ce_mix:.2f}"]
        if pq_delta is not None and pq_delta < -max_pq_drop:
            info_notes.append(
                f"[info_only] Audiobox PQ 相对原曲变化 {pq_delta:+.2f} (成品 {pq_mix:.2f} vs 原曲 {orig_scores['PQ']:.2f}，仅记录不拦截)"
            )
        if ce_delta is not None and ce_delta < -max_ce_drop:
            info_notes.append(
                f"[info_only] Audiobox CE 相对原曲变化 {ce_delta:+.2f} (成品 {ce_mix:.2f} vs 原曲 {orig_scores['CE']:.2f}，仅记录不拦截)"
            )

        return {
            "passed": True,
            "warnings": [],
            "repair_hints": [],
            "info_only": True,
            "info_notes": info_notes,
            "metrics": {
                "mix_scores": mix_scores,
                "orig_scores": orig_scores,
                "pq_delta_vs_orig": pq_delta,
                "ce_delta_vs_orig": ce_delta,
            },
        }


@AUDITORS.register("singmos_auditor")
class SingMosAuditor(AuditorPlugin):
    """歌唱专用神经 MOS 自然度记录（SingMOS-Pro + 可选 ASR CER，已降级 info_only=True，永不拦截）"""

    info_only: bool = True
    description = "[info_only] 歌唱神经评分记录 (SingMOS-Pro + 可选 ASR CER)：仅写日志，不拦截 passed"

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
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": [f"[info_only] 缺少音频: {conv_path}"],
                "metrics": {"skipped": f"缺少音频: {conv_path}"},
            }

        y, sr = sf.read(str(conv_path), dtype="float32")
        ym = _to_mono(y)
        y_16k = librosa.resample(ym, orig_sr=sr, target_sr=16000) if sr != 16000 else ym.astype(np.float32)

        hop = 160
        nf = len(y_16k) // hop
        if nf < 50:
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": ["[info_only] 有效唱段过短"],
                "metrics": {"skipped": "有效唱段过短"},
            }
        rms = np.sqrt(np.mean(y_16k[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        act_idx = np.where(rms >= max(float(np.percentile(rms, 85)) * 0.15, 0.008))[0]
        if len(act_idx) < 50:
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": ["[info_only] 活跃唱段不足"],
                "metrics": {"skipped": "活跃唱段不足"},
            }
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
            note = f"[info_only] {skip_reason or 'SingMOS-Pro 未安装'}"
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": [note],
                "metrics": {
                    "skipped": skip_reason or "SingMOS-Pro 未安装",
                    "install_hint": "torch.hub.load('South-Twilight/SingMOS:v1.1.2', 'singmos_pro', trust_repo=True)",
                },
            }

        info_notes: List[str] = []
        if singmos_score is not None:
            info_notes.append(f"[info_only] SingMOS-Pro={singmos_score:.2f} (参考线 {min_mos:.2f}，已降级不拦截)")
        if asr_cer is not None:
            info_notes.append(f"[info_only] ASR CER={asr_cer:.2f} (参考线 {max_cer:.2f}，已降级不拦截)")

        return {
            "passed": True,
            "warnings": [],
            "repair_hints": [],
            "info_only": True,
            "info_notes": info_notes,
            "metrics": {
                "singmos_pro_score": singmos_score,
                "min_singmos_threshold": min_mos,
                "asr_cer_vs_source": asr_cer,
            },
        }


@AUDITORS.register("utmos22_auditor")
class Utmos22Auditor(AuditorPlugin):
    """UTMOS22 语音自然度记录（已降级 info_only=True，永不拦截）"""

    info_only: bool = True
    description = "[info_only] UTMOS22 自然度记录：仅写日志，不拦截 passed"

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
        target_wav = Path(targets.get("converted_wav") or targets.get("eval_wav") or targets.get("mix_path") or "")
        if not str(target_wav) or not target_wav.is_file():
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": [f"[info_only] 缺少音频: {target_wav}"],
                "metrics": {"skipped": f"缺少音频: {target_wav}"},
            }

        y, sr = sf.read(str(target_wav), dtype="float32")
        ym = _to_mono(y)
        y_16k = librosa.resample(ym, orig_sr=sr, target_sr=16000) if sr != 16000 else ym.astype(np.float32)

        score_fn = cfg.get("_score_fn")
        utmos_score: Optional[float] = None
        skip_reason: Optional[str] = None

        if callable(score_fn):
            utmos_score = round(float(score_fn(y_16k, 16000)), 3)
        else:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
                predictor = torch.hub.load(
                    "tarepan/SpeechMOS:v1.2.0",
                    "utmos22_strong",
                    trust_repo=True,
                )
                predictor = predictor.to(device).eval()
                wav_t = torch.from_numpy(y_16k).unsqueeze(0).to(device)
                with torch.no_grad():
                    sc = predictor(wav_t, 16000)
                utmos_score = round(float(sc.squeeze().cpu().item()), 3)
                del predictor
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:
                skip_reason = f"UTMOS22 未加载/离线 ({exc})"

        if utmos_score is None:
            note = f"[info_only] {skip_reason or 'UTMOS22 未安装'}"
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "info_only": True,
                "info_notes": [note],
                "metrics": {
                    "skipped": skip_reason or "UTMOS22 未安装",
                    "install_hint": "torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True)",
                },
            }

        return {
            "passed": True,
            "warnings": [],
            "repair_hints": [],
            "info_only": True,
            "info_notes": [f"[info_only] UTMOS22={utmos_score:.2f}（已降级不拦截）"],
            "metrics": {
                "utmos22_score": utmos_score,
            },
        }
