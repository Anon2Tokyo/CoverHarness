"""Pure-CPU unit tests for core/guardrails.py (task1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from coverharness.core.guardrails import (
    AttemptLedgerManager,
    diagnose_and_prescribe,
    score_audit_card,
)
from coverharness.schema.manifest import (
    AudioArtifact,
    AuditScoreCard,
    CandidateTake,
    LanguageCode,
    PhraseSegment,
    SongManifest,
)


def _artifact(name: str, ch: int = 1) -> AudioArtifact:
    return AudioArtifact(
        uri=Path(name),
        sample_rate=44100,
        channels=ch,  # type: ignore[arg-type]
        duration_ms=2500,
        sha256="c" * 64,
    )


def _card(
    *,
    passed: bool = True,
    sim: float = 0.86,
    f0_rmse_cents: float = 12.0,
    octave_jump_spans: int = 0,
    roughness_bad_spans: int = 0,
    sibilance_crest_db: float = -8.0,
    silence_leak_rms_db: float = -65.0,
) -> AuditScoreCard:
    return AuditScoreCard(
        speaker_similarity=sim,
        f0_rmse_cents=f0_rmse_cents,
        octave_jump_spans=octave_jump_spans,
        roughness_bad_spans=roughness_bad_spans,
        sibilance_crest_db=sibilance_crest_db,
        silence_leak_rms_db=silence_leak_rms_db,
        passed=passed,
    )


def _take(take_id: str, card: AuditScoreCard) -> CandidateTake:
    return CandidateTake(
        take_id=take_id,
        cache_key="d" * 64,
        backend="local_4060",
        engine="rvc_applio",
        sub_persona="clean",
        seed=1,
        params={"index_rate": 0.72},
        artifact=_artifact(f"{take_id}.wav"),
        audit=card,
    )


def _manifest_with_phrase(lang: LanguageCode = LanguageCode.ZH) -> SongManifest:
    phrase = PhraseSegment(
        phrase_id="p_001",
        core_start_ms=0,
        core_end_ms=2500,
        lang=lang,
        lyrics="test line",
        section_role="dense_chorus",
        f0_p50_hz=330.0,
        f0_p95_hz=550.0,
        energy_rms_db=-14.0,
        source_slice=_artifact("src.wav"),
    )
    return SongManifest(
        job_id="guardrail_job",
        character_id="demo_char",
        global_pitch_shift_semitones=0,
        stems={
            "lead_dry": _artifact("lead.wav"),
            "harmony_dry": _artifact("harm.wav", ch=2),
            "instrumental": _artifact("inst.wav", ch=2),
        },
        phrases=[phrase],
    )


def test_score_audit_card_monotonic_ordering():
    great = score_audit_card(_card(passed=True, sim=0.90, f0_rmse_cents=8.0))
    ok = score_audit_card(_card(passed=True, sim=0.78, f0_rmse_cents=28.0))
    fail_mild = score_audit_card(
        _card(passed=False, sim=0.72, f0_rmse_cents=50.0, roughness_bad_spans=1, sibilance_crest_db=-2.0)
    )
    fail_bad = score_audit_card(
        _card(
            passed=False,
            sim=0.55,
            f0_rmse_cents=120.0,
            octave_jump_spans=2,
            roughness_bad_spans=3,
            sibilance_crest_db=4.0,
            silence_leak_rms_db=-32.0,
        )
    )
    assert great > ok > fail_mild > fail_bad

    # Each individual metric degradation lowers the score
    base = score_audit_card(_card())
    assert score_audit_card(_card(sim=0.60)) < base
    assert score_audit_card(_card(f0_rmse_cents=40.0)) < base
    assert score_audit_card(_card(octave_jump_spans=1)) < base
    assert score_audit_card(_card(roughness_bad_spans=1)) < base
    assert score_audit_card(_card(sibilance_crest_db=-1.0)) < base
    assert score_audit_card(_card(silence_leak_rms_db=-38.0)) < base


def test_attempt_ledger_max_rounds_and_auto_rollback():
    # 1. Max 3 rounds limit when not degrading
    m1 = _manifest_with_phrase()
    mgr = AttemptLedgerManager(max_rounds_per_phrase=3, max_consecutive_degradations=2)
    t0 = _take("t0", _card(passed=True, sim=0.78, f0_rmse_cents=25.0))
    t1 = _take("t1", _card(passed=True, sim=0.82, f0_rmse_cents=20.0))
    t2 = _take("t2", _card(passed=True, sim=0.86, f0_rmse_cents=15.0))
    t3 = _take("t3", _card(passed=True, sim=0.90, f0_rmse_cents=10.0))

    assert mgr.can_retry(m1, "p_001") is True
    r1 = mgr.record_attempt(m1, "p_001", "round1", t1, prev_best_take=t0)
    assert r1.score_delta > 0 and r1.rolled_back is False
    assert mgr.can_retry(m1, "p_001") is True

    r2 = mgr.record_attempt(m1, "p_001", "round2", t2, prev_best_take=t1)
    assert r2.score_delta > 0 and r2.rolled_back is False
    assert mgr.can_retry(m1, "p_001") is True

    r3 = mgr.record_attempt(m1, "p_001", "round3", t3, prev_best_take=t2)
    assert r3.score_delta > 0 and r3.rolled_back is False
    assert mgr.can_retry(m1, "p_001") is False
    assert m1.get_phrase("p_001").selected_take_id == "t3"  # type: ignore[union-attr]
    assert len(mgr.phrase_attempts(m1, "p_001")) == 3

    # 2. 2 consecutive negative score_delta triggers rollback to best take and locks retries
    m2 = _manifest_with_phrase()
    best = _take("best", _card(passed=True, sim=0.89, f0_rmse_cents=10.0))
    worse1 = _take("worse1", _card(passed=True, sim=0.80, f0_rmse_cents=25.0))
    worse2 = _take("worse2", _card(passed=False, sim=0.70, f0_rmse_cents=50.0, roughness_bad_spans=1))
    phrase = m2.get_phrase("p_001")
    assert phrase is not None
    phrase.candidates.append(best)
    phrase.selected_take_id = "best"

    rec1 = mgr.record_attempt(m2, "p_001", "try_a", worse1, prev_best_take=best)
    assert rec1.score_delta < 0
    assert rec1.rolled_back is False
    assert mgr.should_rollback(m2, "p_001") is False
    assert mgr.can_retry(m2, "p_001") is True
    assert phrase.selected_take_id == "best"

    rec2 = mgr.record_attempt(m2, "p_001", "try_b", worse2, prev_best_take=best)
    assert rec2.score_delta < 0
    assert rec2.rolled_back is True
    assert phrase.selected_take_id == "best"
    assert mgr.can_retry(m2, "p_001") is False

    # 3. Initial attempt without prev_best_take records score_delta = new_score
    m3 = _manifest_with_phrase()
    rec_init = mgr.record_attempt(m3, "p_001", "initial", best, prev_best_take=None)
    assert rec_init.prev_best_take_id is None
    assert rec_init.score_delta == pytest.approx(score_audit_card(best.audit))  # type: ignore[arg-type]

    # 4. Invalid constructor args raise ValueError
    with pytest.raises(ValueError):
        AttemptLedgerManager(max_rounds_per_phrase=0)
    with pytest.raises(ValueError):
        AttemptLedgerManager(max_consecutive_degradations=0)


def test_diagnose_and_prescribe_all_four_causal_rows():
    zh_phrase = _manifest_with_phrase(LanguageCode.ZH).phrases[0]
    ja_phrase = _manifest_with_phrase(LanguageCode.JA).phrases[0]

    # Row 1: Pitch instability (octave jump or f0_rmse_cents > 45)
    rx1 = diagnose_and_prescribe(
        zh_phrase,
        _card(passed=False, octave_jump_spans=1, f0_rmse_cents=62.0),
        {"diffusion_steps": 40},
    )
    assert "pitch_instability" in rx1["issue_codes"]
    assert rx1["target_engine"] == "yingmusic_svc"
    assert rx1["sub_persona"] == "belt"
    assert rx1["param_updates"]["diffusion_steps"] > 40
    assert rx1["num_new_seeds"] == 6

    # Row 2a: Low speaker similarity on ZH -> triggers SoulX rescue + index_rate in [0.78, 0.85]
    rx2_zh = diagnose_and_prescribe(
        zh_phrase,
        _card(passed=False, sim=0.68),
        {"index_rate": 0.70},
    )
    assert "speaker_similarity_low" in rx2_zh["issue_codes"]
    assert rx2_zh["run_soulx_rescue"] is True
    assert 0.78 <= rx2_zh["param_updates"]["index_rate"] <= 0.85

    # Row 2b: Low speaker similarity on JA -> strictly forbids SoulX rescue!
    rx2_ja = diagnose_and_prescribe(
        ja_phrase,
        _card(passed=False, sim=0.68),
        {"index_rate": 0.92},
    )
    assert "speaker_similarity_low" in rx2_ja["issue_codes"]
    assert rx2_ja["run_soulx_rescue"] is False
    assert 0.78 <= rx2_ja["param_updates"]["index_rate"] <= 0.85

    # Row 3: Roughness bad spans / harsh sibilance -> de-esser enhanced, NEVER tube_warmth
    rx3 = diagnose_and_prescribe(
        zh_phrase,
        _card(passed=False, roughness_bad_spans=2, sibilance_crest_db=-2.0),
        {"denoise_strength": 0.2, "dereverb_strength": 0.2},
    )
    assert "timbre_artifact_or_sibilance" in rx3["issue_codes"]
    assert rx3["param_updates"]["denoise_strength"] > 0.2
    assert rx3["param_updates"]["dereverb_strength"] > 0.2
    assert rx3["num_new_seeds"] == 3
    assert "dynamic_deesser" in rx3["mix_phrase_overrides"]
    assert "tube_warmth" not in rx3["mix_phrase_overrides"]
    assert "tube_warmth" not in rx3["param_updates"]

    # Row 4: Judge rejected -> expand padding 2000 -> 3000ms, 3 new seeds, LTAS match
    rx4 = diagnose_and_prescribe(
        zh_phrase,
        _card(passed=True),
        {},
        judge_rejected=True,
    )
    assert "judge_rejected_flat_or_seam" in rx4["issue_codes"]
    assert rx4["pad_ms"] == 3000
    assert rx4["num_new_seeds"] == 3
    assert rx4["apply_ltas_match"] is True
