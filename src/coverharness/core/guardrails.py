#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/core/guardrails.py - 排雷评分、回滚账本与自动修坏句 4 行因果处方表
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..schema.manifest import (
    AttemptRecord,
    AuditScoreCard,
    CandidateTake,
    LanguageCode,
    PhraseSegment,
    SongManifest,
)


def score_audit_card(card: AuditScoreCard) -> float:
    """基于 6 项排雷指标计算单一标量质量分（越高越好，passed=True 享有显著正向基分）。"""
    base = 100.0 if card.passed else 0.0
    sim = max(0.0, min(1.0, float(card.speaker_similarity)))
    sim_bonus = 50.0 * sim

    f0_penalty = 0.5 * max(0.0, float(card.f0_rmse_cents))
    octave_penalty = 25.0 * max(0, int(card.octave_jump_spans))
    rough_penalty = 15.0 * max(0, int(card.roughness_bad_spans))

    sib = float(card.sibilance_crest_db)
    sib_excess = max(0.0, sib + 4.0)
    sib_penalty = 2.0 * sib_excess + 0.1 * max(0.0, sib + 20.0)

    leak = float(card.silence_leak_rms_db)
    leak_excess = max(0.0, leak + 50.0)
    leak_penalty = 1.0 * leak_excess + 0.05 * max(0.0, leak + 80.0)

    score = base + sim_bonus - f0_penalty - octave_penalty - rough_penalty - sib_penalty - leak_penalty
    return round(score, 4)


class AttemptLedgerManager:
    """单句重试账本管理器：限制最大轮数并在连续劣化时自动回滚到历史最佳 Take。"""

    def __init__(
        self,
        max_rounds_per_phrase: int = 3,
        max_consecutive_degradations: int = 2,
    ) -> None:
        if max_rounds_per_phrase < 1:
            raise ValueError(f"max_rounds_per_phrase 必须 >= 1，收到 {max_rounds_per_phrase}")
        if max_consecutive_degradations < 1:
            raise ValueError(f"max_consecutive_degradations 必须 >= 1，收到 {max_consecutive_degradations}")
        self.max_rounds_per_phrase = int(max_rounds_per_phrase)
        self.max_consecutive_degradations = int(max_consecutive_degradations)

    def phrase_attempts(self, manifest: SongManifest, phrase_id: str) -> List[AttemptRecord]:
        return [rec for rec in manifest.attempt_ledger if rec.phrase_id == phrase_id]

    def can_retry(self, manifest: SongManifest, phrase_id: str) -> bool:
        attempts = self.phrase_attempts(manifest, phrase_id)
        if any(rec.rolled_back for rec in attempts):
            return False
        return len(attempts) < self.max_rounds_per_phrase

    def should_rollback(self, manifest: SongManifest, phrase_id: str) -> bool:
        active = [rec for rec in self.phrase_attempts(manifest, phrase_id) if not rec.rolled_back]
        if len(active) < self.max_consecutive_degradations:
            return False
        recent = active[-self.max_consecutive_degradations :]
        return all(rec.score_delta < 0.0 for rec in recent)

    def rollback_to_best(self, manifest: SongManifest, phrase_id: str) -> Optional[str]:
        phrase = manifest.get_phrase(phrase_id)
        if phrase is None:
            return None
        scored = [take for take in phrase.candidates if take.audit is not None]
        if not scored:
            return None
        best_take = max(scored, key=lambda t: score_audit_card(t.audit))  # type: ignore[arg-type]
        phrase.selected_take_id = best_take.take_id
        return best_take.take_id

    def record_attempt(
        self,
        manifest: SongManifest,
        phrase_id: str,
        action_reason: str,
        new_take: CandidateTake,
        prev_best_take: Optional[CandidateTake] = None,
    ) -> AttemptRecord:
        new_score = score_audit_card(new_take.audit) if new_take.audit is not None else 0.0
        if prev_best_take is not None:
            prev_score = score_audit_card(prev_best_take.audit) if prev_best_take.audit is not None else 0.0
            score_delta = round(new_score - prev_score, 4)
            prev_best_id: Optional[str] = prev_best_take.take_id
        else:
            score_delta = round(new_score, 4)
            prev_best_id = None

        phrase = manifest.get_phrase(phrase_id)
        if phrase is not None:
            if prev_best_take is not None and not any(t.take_id == prev_best_take.take_id for t in phrase.candidates):
                phrase.candidates.append(prev_best_take)
            if not any(t.take_id == new_take.take_id for t in phrase.candidates):
                phrase.candidates.append(new_take)

        record = AttemptRecord(
            attempt_seq=manifest.next_attempt_seq(),
            phrase_id=phrase_id,
            action_reason=action_reason,
            prev_best_take_id=prev_best_id,
            new_take_id=new_take.take_id,
            score_delta=score_delta,
            rolled_back=False,
        )
        manifest.attempt_ledger.append(record)

        if self.should_rollback(manifest, phrase_id):
            record.rolled_back = True
            self.rollback_to_best(manifest, phrase_id)
        elif phrase is not None and (prev_best_take is None or score_delta > 0.0 or phrase.selected_take_id is None):
            phrase.selected_take_id = new_take.take_id

        return record


def diagnose_and_prescribe(
    phrase: PhraseSegment,
    failed_card: AuditScoreCard,
    current_params: Dict[str, Any],
    judge_rejected: bool = False,
    *,
    max_rmse_cents: float = 45.0,
    min_similarity: float = 0.75,
    max_sibilance_crest_db: float = -4.0,
) -> Dict[str, Any]:
    """根据 ARCHITECTURE_V2.md 4 行因果表为单句生成确定性重修处方。"""
    issue_codes: List[str] = []
    target_engine: Optional[str] = None
    sub_persona: Optional[str] = None
    param_updates: Dict[str, Any] = {}
    mix_phrase_overrides: Dict[str, Any] = {}
    run_soulx_rescue = False
    pad_ms = max(int(phrase.pad_left_ms), int(phrase.pad_right_ms))
    num_new_seeds = 0
    apply_ltas_match = False
    reasons: List[str] = []

    # 1. 跑调 / 破音 / 掉八度
    if failed_card.octave_jump_spans > 0 or failed_card.f0_rmse_cents > max_rmse_cents:
        issue_codes.append("pitch_instability")
        target_engine = "yingmusic_svc"
        sub_persona = "belt"
        cur_steps = int(current_params.get("diffusion_steps", 40))
        param_updates["diffusion_steps"] = max(cur_steps + 16, 60)
        num_new_seeds = max(num_new_seeds, 6)
        reasons.append(
            f"检测到音准异常 (octave_jump_spans={failed_card.octave_jump_spans}, "
            f"f0_rmse_cents={failed_card.f0_rmse_cents:.1f} > {max_rmse_cents:.1f})，"
            "建议切换至 yingmusic_svc (belt，若未微调则 seed_vc 兜底)、"
            f"拉高 diffusion_steps={param_updates['diffusion_steps']} 并补抽 6 个新 Seed。"
        )

    # 2. 音色不像角色 / 漏原唱
    if failed_card.speaker_similarity < min_similarity:
        issue_codes.append("speaker_similarity_low")
        cur_index_rate = float(current_params.get("index_rate", 0.65))
        boosted_index_rate = round(min(0.85, max(0.78, cur_index_rate + 0.05)), 2)
        param_updates["index_rate"] = boosted_index_rate
        if phrase.lang != LanguageCode.JA:
            run_soulx_rescue = True
            reasons.append(
                f"声纹相似度偏低 ({failed_card.speaker_similarity:.3f} < {min_similarity:.2f}) "
                f"且语种为 {phrase.lang.value}，触发 SoulX-Singer 洗白并建议将 rvc_applio "
                f"index_rate 提升至 {boosted_index_rate:.2f}。"
            )
        else:
            run_soulx_rescue = False
            reasons.append(
                f"声纹相似度偏低 ({failed_card.speaker_similarity:.3f} < {min_similarity:.2f})，"
                "但日语乐句 (lang=ja) 严禁触发 SoulX-Singer；建议仅将 rvc_applio "
                f"index_rate 提升至 {boosted_index_rate:.2f}。"
            )

    # 3. 金属电音 / 齿音刺耳（严禁添加 tube_warmth）
    if failed_card.roughness_bad_spans > 0 or failed_card.sibilance_crest_db > max_sibilance_crest_db:
        issue_codes.append("timbre_artifact_or_sibilance")
        cur_denoise = float(current_params.get("denoise_strength", 0.0))
        cur_dereverb = float(current_params.get("dereverb_strength", 0.0))
        param_updates["denoise_strength"] = round(min(1.0, max(cur_denoise + 0.15, 0.35)), 2)
        param_updates["dereverb_strength"] = round(min(1.0, max(cur_dereverb + 0.15, 0.35)), 2)
        num_new_seeds = max(num_new_seeds, 3)
        mix_phrase_overrides["dynamic_deesser"] = {
            "enabled": True,
            "threshold_db": -26.0,
            "ratio": 4.5,
            "max_reduction_db": -6.0,
        }
        reasons.append(
            f"检测到局部电音/齿音问题 (roughness_bad_spans={failed_card.roughness_bad_spans}, "
            f"sibilance_crest_db={failed_card.sibilance_crest_db:.2f} > {max_sibilance_crest_db:.2f})，"
            "建议增强去混响与降噪、重抽 3 个 Seed，并在混音 phrase_overrides 中加强 dynamic_deesser（严禁添加 tube_warmth）。"
        )

    # 4. 情绪平淡 / 衔接断层（独立 Subagent 盲听打回）
    if judge_rejected:
        issue_codes.append("judge_rejected_flat_or_seam")
        pad_ms = max(pad_ms, 3000)
        num_new_seeds = max(num_new_seeds, 3)
        apply_ltas_match = True
        reasons.append(
            "盲听裁判打回（情绪平淡或衔接断层），建议将上下文 padding 从 2000ms 扩至 "
            f"{pad_ms}ms、补抽 3 个 Seed 并执行 LTAS 频谱底色对齐。"
        )

    return {
        "issue_codes": issue_codes,
        "target_engine": target_engine,
        "sub_persona": sub_persona,
        "param_updates": param_updates,
        "mix_phrase_overrides": mix_phrase_overrides,
        "run_soulx_rescue": run_soulx_rescue,
        "pad_ms": pad_ms,
        "num_new_seeds": num_new_seeds,
        "apply_ltas_match": apply_ltas_match,
        "reasons": reasons,
    }
