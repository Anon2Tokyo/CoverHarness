#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/judges/noop_judge.py - 纯离线确定性优选裁判（按 6 项硬排雷分数自动选 Top-1 与异源 Top-2）
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..core.guardrails import score_audit_card
from ..interfaces import JobContext, JudgePlugin
from ..registry import JUDGES
from ..schema.manifest import CandidateTake, PhraseSegment


def _candidate_score(candidate: CandidateTake) -> float:
    if candidate.audit is None:
        return float("-inf")
    return float(score_audit_card(candidate.audit))


@JUDGES.register("noop")
class NoopJudge(JudgePlugin):
    """纯离线无大模型兜底裁判：按 score_audit_card 选出 Top-1 主唱与异源 Top-2 叠唱轨。"""

    plugin_name = "noop"
    description = "纯离线确定性优选裁判（按 6 项硬排雷 score_audit_card 选 Top-1 与异源 Top-2）"

    def judge_phrase(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        candidates: List[CandidateTake],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        del ctx, params
        if not candidates:
            raise ValueError(f"乐句 {phrase.phrase_id} 候选列表为空，无法执行离线优选")

        passed = [c for c in candidates if c.audit is not None and c.audit.passed]
        pool = passed if passed else list(candidates)

        scored: List[Tuple[CandidateTake, float]] = [(c, _candidate_score(c)) for c in pool]
        scored.sort(key=lambda item: (-item[1], item[0].take_id))

        top1 = scored[0][0]
        top1_origin = (top1.engine, top1.seed)

        double_track: Optional[CandidateTake] = None
        if len(scored) >= 2:
            heterogeneous = next(
                (c for c, _s in scored[1:] if (c.engine, c.seed) != top1_origin),
                None,
            )
            double_track = heterogeneous if heterogeneous is not None else scored[1][0]

        rankings: List[Dict[str, Any]] = []
        for idx, (cand, score) in enumerate(scored):
            notes = (
                f"offline score_audit_card={score:.4f} (engine={cand.engine}, seed={cand.seed})"
                if cand.audit is not None
                else f"offline unaudited (engine={cand.engine}, seed={cand.seed})"
            )
            rankings.append(
                {
                    "take_id": cand.take_id,
                    "rank": idx + 1,
                    "notes": notes,
                }
            )
            if cand.audit is not None:
                cand.audit.judge_backend = "noop"
                cand.audit.judge_emotion_rank = idx + 1
                cand.audit.judge_emotion_notes = notes

        phrase.selected_take_id = top1.take_id
        phrase.double_track_take_id = double_track.take_id if double_track is not None else None

        return {
            "status": "committed",
            "judge_backend": "noop",
            "phrase_id": phrase.phrase_id,
            "selected_take_id": top1.take_id,
            "double_track_take_id": double_track.take_id if double_track is not None else None,
            "rankings": rankings,
        }
