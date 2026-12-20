#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/audiobox_auditor.py - Meta Audiobox-Aesthetics 成品混音感知美学质检插件

对比成品混音与原曲参考的 PQ (Production Quality 制作质量) 与 CE (Content Enjoyment 听感愉悦度) 差值。
依赖按需加载（pip install audiobox_aesthetics），未安装时优雅跳过不阻断主流程。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


@AUDITORS.register("audiobox_mix_auditor")
class AudioboxMixAuditor(AuditorPlugin):
    """Meta Audiobox-Aesthetics 感知美学质检：对标原曲量化成品 PQ (制作质量) 与 CE (悦耳度) 差值"""

    description = "感知美学质检 (Audiobox-Aesthetics)：对比成品与原曲 PQ (制作质量) / CE (悦耳度)"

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
            return {"passed": True, "warnings": [], "repair_hints": [], "metrics": {"skipped": f"缺少成品: {mix_path}"}}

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
                    # 直接用 soundfile 载入张量，彻底绕过 torchaudio 2.11+ 对 torchcodec 的强依赖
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
                return {
                    "passed": True,
                    "warnings": [],
                    "repair_hints": [],
                    "metrics": {
                        "skipped": f"audiobox_aesthetics 未安装或加载失败 ({exc})",
                        "install_hint": "pip install audiobox_aesthetics",
                    },
                }

        if not mix_scores:
            return {"passed": True, "warnings": [], "repair_hints": [], "metrics": {"skipped": "未获得美学评分"}}

        pq_mix = float(mix_scores.get("PQ", 0.0))
        ce_mix = float(mix_scores.get("CE", 0.0))
        pq_delta = round(pq_mix - float(orig_scores["PQ"]), 3) if (orig_scores and "PQ" in orig_scores) else None
        ce_delta = round(ce_mix - float(orig_scores["CE"]), 3) if (orig_scores and "CE" in orig_scores) else None

        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        if pq_delta is not None and pq_delta < -max_pq_drop:
            warnings.append(
                f"Audiobox 制作质量 PQ 相对原曲下降 {pq_delta:+.2f} (成品 {pq_mix:.2f} vs 原曲 {orig_scores['PQ']:.2f})，建议检查混音融合度、齿音与动态"
            )
            repair_hints.append(
                {
                    "param_path": "mix.balance.sidechain_mode",
                    "action": "set",
                    "suggested_delta": "multiband_ms",
                    "bounds": ["multiband_ms", "ms_mid"],
                    "reason": f"PQ 相对原曲偏低 {pq_delta:+.2f}，优先检查频谱掩蔽挖槽与混响干湿比",
                    "spans": [],
                }
            )
        if ce_delta is not None and ce_delta < -max_ce_drop:
            warnings.append(
                f"Audiobox 听感愉悦度 CE 相对原曲下降 {ce_delta:+.2f} (成品 {ce_mix:.2f} vs 原曲 {orig_scores['CE']:.2f})，建议复核音色自然度与段落情感张力"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[tube_warmth].mix",
                    "action": "increase",
                    "suggested_delta": 0.08,
                    "bounds": [0.10, 0.38],
                    "reason": f"CE 相对原曲偏低 {ce_delta:+.2f}，适当增加模拟温润染色或微调主副歌动态对比",
                    "spans": [],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "mix_scores": mix_scores,
                "orig_scores": orig_scores,
                "pq_delta_vs_orig": pq_delta,
                "ce_delta_vs_orig": ce_delta,
            },
        }
