"""Pure-CPU tests for task5: 6 hard-gate auditors, toxic-metric demotion, legacy_info_only, and scorecard."""

from pathlib import Path
import json

import numpy as np
import soundfile as sf

import coverharness  # noqa: F401 - register built-in plugins
from coverharness.auditors import (
    AudioboxMixAuditor,
    SingMosAuditor,
    SpeakerSimilarityAuditor,
    Utmos22Auditor,
    aggregate_six_gate_scorecard,
)
from coverharness.interfaces import JobContext
from coverharness.registry import AUDITORS
from coverharness.schema.config import CoverHarnessConfig
from coverharness.schema.manifest import AuditScoreCard


def _make_ctx(tmp_path: Path, config: CoverHarnessConfig | None = None) -> JobContext:
    return JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe", config=config)


def test_auditor_registry_and_legacy_exports():
    names = set(AUDITORS.names())
    assert {
        "separation_auditor",
        "pitch_f0_auditor",
        "speaker_similarity_auditor",
        "post_dsp_speaker_similarity_auditor",
        "vocal_roughness_auditor",
        "vocal_artifact_auditor",
        "mix_reference_auditor",
        "audiobox_mix_auditor",
        "singmos_auditor",
        "utmos22_auditor",
    }.issubset(names)
    assert AudioboxMixAuditor.info_only is True
    assert SingMosAuditor.info_only is True
    assert Utmos22Auditor.info_only is True


def test_roughness_auditor_demotes_global_flatness_and_keeps_local_bad_spans(tmp_path: Path):
    sr = 44100
    dur = 3.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(101)

    src = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    # 1. Global elevated 1-5kHz flatness (ratio > max_flatness_ratio) but below local bad_span_ratio_threshold
    from scipy.signal import butter, sosfilt

    sos = butter(2, [1200.0 / (0.5 * sr), 4800.0 / (0.5 * sr)], btype="band", output="sos")
    mild_noise = sosfilt(sos, rng.standard_normal(n)).astype(np.float32)
    mild_noise = mild_noise / (float(np.sqrt(np.mean(mild_noise ** 2))) + 1e-9)
    conv_global = (src + 0.025 * mild_noise).astype(np.float32)

    src_wav = tmp_path / "src.wav"
    conv_global_wav = tmp_path / "conv_global.wav"
    sf.write(str(src_wav), src, sr, subtype="FLOAT")
    sf.write(str(conv_global_wav), conv_global, sr, subtype="FLOAT")

    ctx = _make_ctx(tmp_path)
    aud = AUDITORS.create("vocal_roughness_auditor")

    # Force low max_flatness_ratio to guarantee global ratio exceeds it while bad_spans stays empty
    rep_global = aud.audit(
        ctx,
        {"source_wav": src_wav, "converted_wav": conv_global_wav},
        {"max_flatness_ratio": 1.05, "bad_span_ratio_threshold": 999.0},
    )
    assert rep_global["passed"] is True
    assert rep_global["metrics"]["roughness_flatness_ratio"] > 1.05
    assert rep_global["metrics"]["bad_spans"] == []
    assert not any("tube_warmth" in json.dumps(h) for h in rep_global["repair_hints"])
    assert not any("tube_warmth" in w for w in rep_global["warnings"])
    assert any("info_only" in note for note in rep_global["info_only_notes"])

    # 2. Inject local burst noise -> bad_spans non-empty -> passed=False
    conv_burst = src.copy()
    b0, b1 = int(1.0 * sr), int(1.8 * sr)
    conv_burst[b0:b1] += 0.22 * rng.standard_normal(b1 - b0).astype(np.float32)
    conv_burst_wav = tmp_path / "conv_burst.wav"
    sf.write(str(conv_burst_wav), conv_burst, sr, subtype="FLOAT")

    rep_burst = aud.audit(ctx, {"source_wav": src_wav, "converted_wav": conv_burst_wav})
    assert rep_burst["passed"] is False
    assert len(rep_burst["metrics"]["bad_spans"]) >= 1
    assert not any("tube_warmth" in json.dumps(h) for h in rep_burst["repair_hints"])


def test_vocal_auditor_demotes_comparative_deltas_keeps_silence_and_abs_sibilance(tmp_path: Path):
    sr = 44100
    dur = 2.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    env = np.zeros(n, dtype=np.float32)
    env[int(0.4 * sr) : int(1.6 * sr)] = 1.0

    src = (env * 0.20 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32)
    # High harsh 2.5-6.5kHz & fatigue 2.0-4.2kHz deltas vs source, clean silence, low absolute sibilance
    conv_bright = (
        env * (0.20 * np.sin(2.0 * np.pi * 600.0 * t) + 0.12 * np.sin(2.0 * np.pi * 3200.0 * t))
    ).astype(np.float32)

    src_wav = tmp_path / "v_src.wav"
    bright_wav = tmp_path / "v_bright.wav"
    sf.write(str(src_wav), src, sr, subtype="FLOAT")
    sf.write(str(bright_wav), conv_bright, sr, subtype="FLOAT")

    ctx = _make_ctx(tmp_path)
    aud = AUDITORS.create("vocal_artifact_auditor")

    rep_bright = aud.audit(ctx, {"source_wav": src_wav, "converted_wav": bright_wav})
    assert rep_bright["passed"] is True
    assert rep_bright["warnings"] == []
    assert rep_bright["repair_hints"] == []
    assert rep_bright["metrics"]["harsh_2500_6500_delta_db"] > 2.5
    assert rep_bright["metrics"]["fatigue_2k_4k2_delta_db"] > 3.0
    assert any("2.5-6.5kHz" in n for n in rep_bright["info_only_notes"])
    assert any("2.0-4.2kHz" in n for n in rep_bright["info_only_notes"])

    # Silence leak > -46.0 dBFS -> passed=False
    conv_leak = src.copy()
    rng = np.random.default_rng(7)
    conv_leak[: int(0.35 * sr)] = 0.02 * rng.standard_normal(int(0.35 * sr)).astype(np.float32)
    leak_wav = tmp_path / "v_leak.wav"
    sf.write(str(leak_wav), conv_leak, sr, subtype="FLOAT")
    rep_leak = aud.audit(ctx, {"source_wav": src_wav, "converted_wav": leak_wav})
    assert rep_leak["passed"] is False
    assert rep_leak["metrics"]["silence_leak_rms_db"] > -46.0

    # Absolute sibilance crest > -4.0 dB -> passed=False
    conv_sib = (
        env * (0.18 * np.sin(2.0 * np.pi * 600.0 * t) + 0.18 * np.sin(2.0 * np.pi * 7600.0 * t))
    ).astype(np.float32)
    sib_wav = tmp_path / "v_sib.wav"
    sf.write(str(sib_wav), conv_sib, sr, subtype="FLOAT")
    rep_sib = aud.audit(ctx, {"source_wav": src_wav, "converted_wav": sib_wav})
    assert rep_sib["passed"] is False
    assert rep_sib["metrics"]["sibilance_6k_9k_crest_db"] > -4.0
    assert any("dynamic_deesser" in h["param_path"] for h in rep_sib["repair_hints"])


def test_similarity_auditor_backend_selection_and_fallback(tmp_path: Path, monkeypatch):
    sr = 16000
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    char_dir = tmp_path / "char"
    char_dir.mkdir()
    ref_p = char_dir / "ref_default.wav"
    conv_p = tmp_path / "conv.wav"
    sig = (0.2 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    sf.write(str(ref_p), sig, sr, subtype="FLOAT")
    sf.write(str(conv_p), sig, sr, subtype="FLOAT")

    char_prof = {"character": "c1", "_char_dir": str(char_dir), "refs": {"default": "ref_default.wav"}}
    cfg = CoverHarnessConfig(base_dir=tmp_path)
    ctx = _make_ctx(tmp_path, config=cfg)

    # 1. Mock _embed_fn -> embedding_backend == "mock_injected"
    aud = SpeakerSimilarityAuditor()
    rep_mock = aud.audit(
        ctx,
        {"converted_wav": conv_p, "character_profile": char_prof},
        {"_embed_fn": lambda _a: np.array([1.0, 0.0, 0.0], dtype=np.float32)},
        backend="auto",
    )
    assert rep_mock["passed"] is True
    assert rep_mock["metrics"]["embedding_backend"] == "mock_injected"

    # 2. backend="auto" without ERes2NetV2 ckpt falls back cleanly to CAMPPlus
    fake_seed = tmp_path / "seed_vc"
    (fake_seed / "modules" / "campplus").mkdir(parents=True)
    fake_camp_ckpt = fake_seed / "campplus_cn_common.bin"
    fake_camp_ckpt.write_bytes(b"mock")
    fake_eres_ckpt = tmp_path / "eres2netv2.pt"
    fake_eres_ckpt.write_bytes(b"mock")

    class _DummyModel:
        def load_state_dict(self, *_a, **_kw):
            return None

        def eval(self):
            return self

        def to(self, *_a, **_kw):
            return self

        def __call__(self, x):
            import torch

            return torch.ones((1, 192), dtype=torch.float32)

    import torch
    import torchaudio

    monkeypatch.setattr("coverharness.auditors.similarity_auditor._load_eres2netv2", lambda _p: None)
    monkeypatch.setattr("coverharness.auditors.similarity_auditor._load_campplus_cls", lambda _p: lambda **kw: _DummyModel())
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torchaudio.compliance.kaldi, "fbank", lambda *_a, **_kw: torch.ones((100, 80), dtype=torch.float32))

    cfg2 = CoverHarnessConfig(
        base_dir=tmp_path,
        backends={"seed_vc_dir": fake_seed, "campplus_ckpt": fake_camp_ckpt, "eres2netv2_ckpt": fake_eres_ckpt},
    )
    ctx2 = _make_ctx(tmp_path, config=cfg2)
    rep_fb = aud.audit(ctx2, {"converted_wav": conv_p, "character_profile": char_prof}, backend="auto")
    assert rep_fb["passed"] is True
    assert rep_fb["metrics"]["embedding_backend"] == "campplus"
    assert rep_fb["metrics"]["overall_cosine_similarity"] > 0.99

    # 3. No checkpoints at all -> graceful skip with embedding_backend="none"
    cfg3 = CoverHarnessConfig(base_dir=tmp_path, backends={"seed_vc_dir": tmp_path / "missing"})
    ctx3 = _make_ctx(tmp_path, config=cfg3)
    rep_skip = aud.audit(ctx3, {"converted_wav": conv_p, "character_profile": char_prof}, backend="auto")
    assert rep_skip["passed"] is True
    assert rep_skip["metrics"]["embedding_backend"] == "none"
    assert "skipped" in rep_skip["metrics"]


def test_mix_auditor_demotes_ltas_tilt_delta(tmp_path: Path):
    from coverharness.utils.audio import resolve_ffmpeg

    sr = 44100
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # Original is dark (200Hz), mix is very bright (4000Hz) -> huge ltas_tilt_delta_db
    orig = np.stack([0.25 * np.sin(2.0 * np.pi * 200.0 * t)] * 2, axis=1).astype(np.float32)
    mix = np.stack([0.25 * np.sin(2.0 * np.pi * 4000.0 * t)] * 2, axis=1).astype(np.float32)
    sf.write(str(tmp_path / "01_input.wav"), orig, sr, subtype="FLOAT")
    mix_p = tmp_path / "mix.wav"
    sf.write(str(mix_p), mix, sr, subtype="FLOAT")

    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    rep = AUDITORS.create("mix_reference_auditor").audit(
        ctx, {"mix_path": mix_p, "eval_wav": mix_p}, {"target_lufs": -14.0, "target_tp": -1.0}
    )
    assert rep["metrics"]["ltas_tilt_delta_db"] is not None
    assert abs(rep["metrics"]["ltas_tilt_delta_db"]) > 4.0
    assert not any("频谱倾斜度" in w for w in rep["warnings"])
    assert any("频谱倾斜度" in n for n in rep["info_only_notes"])


def test_legacy_info_only_never_fails_even_with_terrible_scores(tmp_path: Path):
    sr = 44100
    t = np.linspace(0.0, 2.0, int(sr * 2.0), endpoint=False, dtype=np.float32)
    wav = tmp_path / "sample.wav"
    orig = tmp_path / "01_input.wav"
    sf.write(str(wav), (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(orig), (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), sr, subtype="FLOAT")
    ctx = _make_ctx(tmp_path)

    ab = AUDITORS.create("audiobox_mix_auditor").audit(
        ctx,
        {"mix_path": wav, "eval_wav": wav},
        {"_predict_fn": lambda p: {"PQ": 4.0, "CE": 3.5} if p == wav else {"PQ": 7.0, "CE": 7.0}},
    )
    assert ab["passed"] is True
    assert ab["warnings"] == []
    assert ab["repair_hints"] == []
    assert ab["info_only"] is True
    assert ab["metrics"]["pq_delta_vs_orig"] == -3.0

    sm = AUDITORS.create("singmos_auditor").audit(
        ctx,
        {"converted_wav": wav, "source_wav": wav},
        {"_score_fn": lambda _y, _sr: 1.5, "check_asr": True, "_asr_fn": lambda p: "你好世界" if p == wav else "啊"},
    )
    assert sm["passed"] is True
    assert sm["warnings"] == []
    assert sm["repair_hints"] == []
    assert sm["info_only"] is True
    assert sm["metrics"]["singmos_pro_score"] == 1.5

    ut = AUDITORS.create("utmos22_auditor").audit(
        ctx,
        {"converted_wav": wav},
        {"_score_fn": lambda _y, _sr: 1.2},
    )
    assert ut["passed"] is True
    assert ut["warnings"] == []
    assert ut["repair_hints"] == []
    assert ut["info_only"] is True
    assert ut["metrics"]["utmos22_score"] == 1.2


def test_aggregate_six_gate_scorecard():
    reports = {
        "speaker_similarity_auditor": {
            "passed": True,
            "metrics": {"overall_cosine_similarity": 0.86, "embedding_backend": "eres2netv2"},
        },
        "pitch_f0_auditor": {
            "passed": True,
            "metrics": {"pitch_rmse_cents": 12.4, "octave_jump_spans": []},
        },
        "vocal_roughness_auditor": {
            "passed": True,
            "metrics": {"bad_spans": []},
        },
        "vocal_artifact_auditor": {
            "passed": True,
            "metrics": {"sibilance_6k_9k_crest_db": -8.2, "silence_leak_rms_db": -62.5},
        },
        "audiobox_mix_auditor": {
            "passed": False,  # even if a caller passes False, info_only must be ignored
            "info_only": True,
            "metrics": {"pq_delta_vs_orig": -3.0},
        },
        "utmos22_auditor": {
            "passed": False,
            "metrics": {"utmos22_score": 1.1},
        },
    }
    card = aggregate_six_gate_scorecard(reports)
    assert isinstance(card, AuditScoreCard)
    assert card.passed is True
    assert card.speaker_similarity == 0.86
    assert card.f0_rmse_cents == 12.4
    assert card.octave_jump_spans == 0
    assert card.roughness_bad_spans == 0
    assert card.sibilance_crest_db == -8.2
    assert card.silence_leak_rms_db == -62.5

    reports_fail = {
        **reports,
        "vocal_roughness_auditor": {
            "passed": False,
            "metrics": {"bad_spans": [{"start_sec": 1.0, "end_sec": 1.5}]},
        },
    }
    card_fail = aggregate_six_gate_scorecard(reports_fail)
    assert card_fail.passed is False
    assert card_fail.roughness_bad_spans == 1


# ---------------------------------------------------------------------------
# task6: blind_packer & Category 7 Judge plugins
# ---------------------------------------------------------------------------


def _make_take_and_phrase(tmp_path: Path):
    from coverharness.schema.manifest import (
        AudioArtifact,
        CandidateTake,
        LanguageCode,
        PhraseSegment,
    )
    from coverharness.utils.audio import sha256_file

    sr = 44100
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)

    def _write_wav(name: str, freq: float) -> AudioArtifact:
        p = tmp_path / name
        wav = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(p), wav, sr, subtype="FLOAT")
        return AudioArtifact(
            uri=p,
            sample_rate=sr,
            channels=1,
            duration_ms=500,
            sha256=sha256_file(p),
        )

    src_art = _write_wav("source_p001.wav", 440.0)
    cand_a = CandidateTake(
        take_id="secret_take_alpha_99",
        cache_key="ck_a",
        backend="colab_l4",
        engine="rvc_applio",
        sub_persona="clean",
        seed=10421,
        params={"f0_method": "rmvpe"},
        artifact=_write_wav("take_alpha.wav", 440.0),
        audit=AuditScoreCard(
            speaker_similarity=0.88,
            f0_rmse_cents=10.0,
            octave_jump_spans=0,
            roughness_bad_spans=0,
            sibilance_crest_db=-9.0,
            silence_leak_rms_db=-65.0,
            passed=True,
        ),
    )
    cand_b = CandidateTake(
        take_id="secret_take_beta_88",
        cache_key="ck_b",
        backend="colab_l4",
        engine="rvc_applio",
        sub_persona="clean",
        seed=10421,  # same (engine, seed) as cand_a to test heterogeneous Top-2
        params={"f0_method": "fcpe"},
        artifact=_write_wav("take_beta.wav", 523.25),
        audit=AuditScoreCard(
            speaker_similarity=0.87,
            f0_rmse_cents=11.0,
            octave_jump_spans=0,
            roughness_bad_spans=0,
            sibilance_crest_db=-9.0,
            silence_leak_rms_db=-65.0,
            passed=True,
        ),
    )
    cand_c = CandidateTake(
        take_id="secret_take_gamma_77",
        cache_key="ck_c",
        backend="colab_l4",
        engine="yingmusic_svc",
        sub_persona="belt",
        seed=20999,  # different (engine, seed)
        params={"diffusion_steps": 40},
        artifact=_write_wav("take_gamma.wav", 659.25),
        audit=AuditScoreCard(
            speaker_similarity=0.82,
            f0_rmse_cents=14.0,
            octave_jump_spans=0,
            roughness_bad_spans=0,
            sibilance_crest_db=-8.5,
            silence_leak_rms_db=-62.0,
            passed=True,
        ),
    )
    cand_fail = CandidateTake(
        take_id="secret_take_failed_00",
        cache_key="ck_f",
        backend="local_4060",
        engine="seed_vc",
        sub_persona="belt",
        seed=33333,
        params={},
        artifact=_write_wav("take_fail.wav", 330.0),
        audit=AuditScoreCard(
            speaker_similarity=0.50,
            f0_rmse_cents=95.0,
            octave_jump_spans=2,
            roughness_bad_spans=3,
            sibilance_crest_db=-1.0,
            silence_leak_rms_db=-30.0,
            passed=False,
        ),
    )
    phrase = PhraseSegment(
        phrase_id="p_001",
        core_start_ms=0,
        core_end_ms=500,
        lang=LanguageCode.JA,
        lyrics="test lyric",
        section_role="dense_chorus",
        f0_p50_hz=440.0,
        f0_p95_hz=660.0,
        energy_rms_db=-16.0,
        source_slice=src_art,
        candidates=[cand_a, cand_b, cand_c, cand_fail],
    )
    return phrase, [cand_a, cand_b, cand_c, cand_fail]


def _assert_no_leaks_in_blind_dir(blind_dir: Path, candidates) -> None:
    forbidden = []
    for c in candidates:
        forbidden.extend([c.take_id, c.engine, str(c.seed)])
    for item in blind_dir.rglob("*"):
        for token in forbidden:
            assert token not in item.name, f"文件名泄露 {token!r}: {item.name}"
        if item.is_file() and item.suffix.lower() in (".json", ".txt", ".md"):
            content = item.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in content, f"文件内容泄露 {token!r}: {item}"
            assert "blind_key" not in content
            assert "blind_keys" not in content
        if item.is_file() and item.suffix.lower() in (".wav", ".mp3"):
            assert item.name.startswith("track_")


def test_judges_registry_and_legacy_window_selector():
    import coverharness.judges as judges_pkg
    from coverharness.registry import JUDGES

    assert {"subagent_handoff", "api_audio", "noop"}.issubset(set(JUDGES.names()))
    assert {
        "select_blind_audit_windows",
        "pack_blind_audit_clips",
        "pack_phrase_candidates",
        "commit_blind_verdict",
        "SubagentHandoffJudge",
        "ApiAudioJudge",
        "NoopJudge",
    }.issubset(set(judges_pkg.__all__))

    song_profile = {
        "structure": {
            "sections": [
                {"type": "sparse", "has_vocal": True, "start_sec": 5.0, "end_sec": 50.0},
                {"type": "dense", "has_vocal": True, "start_sec": 50.0, "end_sec": 130.0},
            ]
        },
        "phrase_routing_map": {"phrases": [{"start_sec": 8.0, "end_sec": 16.0}]},
    }
    wins = judges_pkg.select_blind_audit_windows(song_profile, total_dur=150.0, clip_sec=22.0)
    assert [w[0] for w in wins] == ["01_verse", "02_transition", "03_climax"]
    assert all(w[2] == 22.0 for w in wins)


def test_blind_packer_shuffle_no_leak_and_commit_validation(tmp_path: Path):
    import pytest

    from coverharness.judges import commit_blind_verdict, pack_phrase_candidates

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    phrase, cands = _make_take_and_phrase(tmp_path)
    passed_cands = [c for c in cands if c.audit and c.audit.passed]

    # Empty candidates rejected
    with pytest.raises(ValueError):
        pack_phrase_candidates(job_dir=job_dir, phrase=phrase, candidates=[])

    # blind_dir containing blind_keys rejected
    with pytest.raises(ValueError):
        pack_phrase_candidates(job_dir=job_dir, phrase=phrase, candidates=passed_cands, blind_dir=job_dir)

    # Normal pack (mp3 falls back to wav if ffmpeg missing, otherwise writes clean mp3)
    packed = pack_phrase_candidates(
        job_dir=job_dir,
        phrase=phrase,
        candidates=passed_cands,
        audio_format="wav",
    )
    blind_dir = Path(packed["blind_dir"]).resolve()
    key_path = Path(packed["key_path"]).resolve()

    assert packed["labels"] == ["track_A", "track_B", "track_C"]
    assert key_path.is_file()
    assert not str(key_path).startswith(str(blind_dir))
    for lbl, p_str in packed["tracks"].items():
        tp = Path(p_str)
        assert tp.is_file() and tp.parent == blind_dir and tp.stem == lbl
    _assert_no_leaks_in_blind_dir(blind_dir, passed_cands)

    # Reverse lookup commit
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    verdict = {
        "selected_label": "track_B",
        "double_track_label": "track_A",
        "rankings": [
            {"label": "track_B", "rank": 1, "notes": "情感爆发最好"},
            {"label": "track_A", "rank": 2, "notes": "过渡顺滑"},
            {"label": "track_C", "rank": 3, "notes": "略平"},
        ],
    }
    res = commit_blind_verdict(key_path, verdict, phrase=phrase, judge_backend="subagent_handoff")
    expected_top1 = key_data["mapping"]["track_B"]["take_id"]
    expected_top2 = key_data["mapping"]["track_A"]["take_id"]
    assert res["phrase_id"] == "p_001"
    assert res["selected_take_id"] == expected_top1
    assert res["double_track_take_id"] == expected_top2
    assert phrase.selected_take_id == expected_top1
    assert phrase.double_track_take_id == expected_top2
    assert len(res["rankings"]) == 3
    assert res["rankings"][0] == {"take_id": expected_top1, "rank": 1, "notes": "情感爆发最好"}
    top1_cand = next(c for c in phrase.candidates if c.take_id == expected_top1)
    assert top1_cand.audit is not None
    assert top1_cand.audit.judge_backend == "subagent_handoff"
    assert top1_cand.audit.judge_emotion_rank == 1

    # Invalid labels rejected
    with pytest.raises(ValueError):
        commit_blind_verdict(key_path, {"selected_label": "track_Z"})
    with pytest.raises(ValueError):
        commit_blind_verdict(key_path, {"selected_label": "track_A", "double_track_label": "track_X"})
    with pytest.raises(ValueError):
        commit_blind_verdict(
            key_path,
            {"selected_label": "track_A", "rankings": [{"label": "track_BAD", "rank": 1, "notes": "oops"}]},
        )

    # mp3 fallback to clean wav when ffmpeg_bin is unavailable
    packed_fb = pack_phrase_candidates(
        job_dir=job_dir,
        phrase=phrase,
        candidates=passed_cands,
        audio_format="mp3",
        ffmpeg_bin="nonexistent_ffmpeg_binary_xyz",
    )
    assert all(Path(p).suffix == ".wav" and Path(p).is_file() for p in packed_fb["tracks"].values())


def test_subagent_handoff_judge_full_cycle(tmp_path: Path):
    import pytest

    from coverharness.registry import JUDGES

    job_dir = tmp_path / "job_handoff"
    job_dir.mkdir()
    phrase, cands = _make_take_and_phrase(tmp_path)
    ctx = _make_ctx(job_dir)
    judge = JUDGES.create("subagent_handoff")

    # All-failed pool raises ValueError
    with pytest.raises(ValueError):
        judge.pack(ctx, phrase, [cands[-1]], audio_format="wav")

    # First call -> pending_handoff + handoff_request.json (no leaks)
    pending = judge.judge_phrase(ctx, phrase, cands, params={"audio_format": "wav"})
    assert pending["status"] == "pending_handoff"
    assert pending["judge_backend"] == "subagent_handoff"
    req_path = Path(pending["handoff_request_path"])
    blind_dir = Path(pending["blind_dir"])
    key_path = Path(pending["key_path"])
    verdict_path = Path(pending["verdict_path"])

    assert req_path.is_file()
    assert key_path.is_file() and not str(key_path).startswith(str(blind_dir))
    req_data = json.loads(req_path.read_text(encoding="utf-8"))
    assert len(req_data["labels"]) == 3  # failed candidate excluded
    _assert_no_leaks_in_blind_dir(blind_dir, cands)

    # Simulate isolated multimodal subagent writing verdict.json
    verdict_payload = {
        "selected_label": "track_C",
        "double_track_label": "track_A",
        "rankings": [
            {"label": "track_C", "rank": 1, "notes": "真假音最顺滑"},
            {"label": "track_A", "rank": 2, "notes": "气口自然"},
            {"label": "track_B", "rank": 3, "notes": "稳但稍平"},
        ],
    }
    verdict_path.write_text(json.dumps(verdict_payload, ensure_ascii=False), encoding="utf-8")

    # Second call -> committed with exact reverse-mapped take_ids
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    committed = judge.judge_phrase(ctx, phrase, cands, params={"audio_format": "wav"})
    assert committed["status"] == "committed"
    assert committed["judge_backend"] == "subagent_handoff"
    assert committed["selected_take_id"] == key_data["mapping"]["track_C"]["take_id"]
    assert committed["double_track_take_id"] == key_data["mapping"]["track_A"]["take_id"]
    assert phrase.selected_take_id == committed["selected_take_id"]


def test_api_audio_judge_mock_and_missing_key(tmp_path: Path, monkeypatch):
    import pytest

    from coverharness.judges import ApiAudioJudge
    from coverharness.registry import JUDGES

    job_dir = tmp_path / "job_api"
    job_dir.mkdir()
    phrase, cands = _make_take_and_phrase(tmp_path)
    ctx = _make_ctx(job_dir)

    seen_calls = []

    def _mock_api(tracks, prompt):
        seen_calls.append((tracks, prompt))
        for tok in [c.take_id for c in cands] + [c.engine for c in cands] + [str(c.seed) for c in cands]:
            assert tok not in prompt, f"prompt 泄露了 {tok!r}"
        assert all(p.is_file() for p in tracks.values())
        return {
            "selected_label": "track_A",
            "double_track_label": "track_B",
            "rankings": [
                {"label": "track_A", "rank": 1, "notes": "mock best"},
                {"label": "track_B", "rank": 2, "notes": "mock second"},
            ],
        }

    judge = JUDGES.create("api_audio", _api_fn=_mock_api)
    res = judge.judge_phrase(ctx, phrase, cands, params={"audio_format": "wav"})
    assert len(seen_calls) == 1
    assert res["status"] == "committed"
    assert res["judge_backend"] == "api_audio"
    verdict_path = Path(res["verdict_path"])
    assert verdict_path.is_file()
    key_data = json.loads(Path(res["key_path"]).read_text(encoding="utf-8"))
    assert res["selected_take_id"] == key_data["mapping"]["track_A"]["take_id"]
    assert res["double_track_take_id"] == key_data["mapping"]["track_B"]["take_id"]

    # Missing API key env var without _api_fn -> clear RuntimeError
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    unconfigured = ApiAudioJudge()
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        unconfigured.judge_phrase(ctx, phrase, cands, params={"audio_format": "wav"})


def test_noop_judge_scoring_and_heterogeneous_double_track(tmp_path: Path):
    from coverharness.registry import JUDGES

    job_dir = tmp_path / "job_noop"
    job_dir.mkdir()
    phrase, cands = _make_take_and_phrase(tmp_path)
    ctx = _make_ctx(job_dir)
    judge = JUDGES.create("noop")

    # cand_a (rvc_applio, 10421) is highest; cand_b has SAME (rvc_applio, 10421) with 2nd highest score;
    # cand_c (yingmusic_svc, 20999) has 3rd highest score -> MUST be selected as heterogeneous Top-2!
    res = judge.judge_phrase(ctx, phrase, cands)
    assert res["status"] == "committed"
    assert res["judge_backend"] == "noop"
    assert res["selected_take_id"] == "secret_take_alpha_99"
    assert res["double_track_take_id"] == "secret_take_gamma_77"
    assert phrase.selected_take_id == "secret_take_alpha_99"
    assert phrase.double_track_take_id == "secret_take_gamma_77"
    assert [r["take_id"] for r in res["rankings"]] == [
        "secret_take_alpha_99",
        "secret_take_beta_88",
        "secret_take_gamma_77",
    ]  # failed cand excluded

    # Single candidate -> double_track_take_id is None
    res_single = judge.judge_phrase(ctx, phrase, [cands[0]])
    assert res_single["selected_take_id"] == cands[0].take_id
    assert res_single["double_track_take_id"] is None

    # All-failed pool gracefully falls back to scoring all candidates
    res_fallback = judge.judge_phrase(ctx, phrase, [cands[-1]])
    assert res_fallback["selected_take_id"] == cands[-1].take_id
    assert res_fallback["double_track_take_id"] is None

