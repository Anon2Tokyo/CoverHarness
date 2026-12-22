"""Pure-CPU end-to-end tests for CoverHarnessOrchestrator, CLI v2.0, and zero-side-effect imports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import soundfile as sf

from coverharness.core.guardrails import AttemptLedgerManager
from coverharness.core.orchestrator import CoverHarnessOrchestrator
from coverharness.schema.config import CoverHarnessConfig
from coverharness.schema.manifest import (
    AuditScoreCard,
    CandidateTake,
    LanguageCode,
    PhraseSegment,
    SongManifest,
    load_manifest,
)
from coverharness.utils.audio import audio_artifact_from_file


def _write_sine(path: Path, freq: float = 440.0, duration_s: float = 2.0, sr: int = 44100, amp: float = 0.2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wave, sr, subtype="FLOAT")
    return path


def _make_mock_config(tmp_path: Path) -> CoverHarnessConfig:
    return CoverHarnessConfig(
        base_dir=tmp_path,
        paths={
            "models_dir": tmp_path / "models",
            "cache_dir": tmp_path / "cache",
            "workspace_dir": tmp_path / "workspace",
            "output_dir": tmp_path / "output",
            "engine_dir": tmp_path / "engine",
        },
        runtime={
            "isolate_cache": False,
            "train_and_separate": "local_4060",
            "batch_convert": "local_4060",
            "quick_heal_and_mix": "local_4060",
        },
    )


def _seed_stems_and_manifest(job_dir: Path, sr: int = 44100) -> SongManifest:
    lead_dry = _write_sine(job_dir / "clean_vocals.wav", freq=440.0, duration_s=4.0, sr=sr, amp=0.2)
    harmony_dry = _write_sine(job_dir / "backing_vocals.wav", freq=554.37, duration_s=4.0, sr=sr, amp=0.08)
    inst = _write_sine(job_dir / "instrumental_base.wav", freq=220.0, duration_s=4.0, sr=sr, amp=0.15)
    _write_sine(job_dir / "01_input.wav", freq=440.0, duration_s=4.0, sr=sr, amp=0.25)

    p1_src = _write_sine(job_dir / "phrases" / "p_001_src.wav", freq=330.0, duration_s=2.0, sr=sr, amp=0.2)
    p2_src = _write_sine(job_dir / "phrases" / "p_002_src.wav", freq=493.88, duration_s=2.0, sr=sr, amp=0.25)

    p1 = PhraseSegment(
        phrase_id="p_001",
        core_start_ms=0,
        core_end_ms=2000,
        pad_left_ms=0,
        pad_right_ms=0,
        lang=LanguageCode.ZH,
        lyrics="line one",
        section_role="sparse_verse",
        f0_p50_hz=260.0,
        f0_p95_hz=310.0,
        energy_rms_db=-18.0,
        source_slice=audio_artifact_from_file(p1_src),
    )
    p2 = PhraseSegment(
        phrase_id="p_002",
        core_start_ms=2000,
        core_end_ms=4000,
        pad_left_ms=0,
        pad_right_ms=0,
        lang=LanguageCode.ZH,
        lyrics="line two",
        section_role="dense_chorus",
        f0_p50_hz=390.0,
        f0_p95_hz=480.0,
        energy_rms_db=-12.0,
        source_slice=audio_artifact_from_file(p2_src),
    )
    return SongManifest(
        job_id=job_dir.name,
        character_id="demo_char",
        global_pitch_shift_semitones=0,
        stems={
            "lead_dry": audio_artifact_from_file(lead_dry),
            "harmony_dry": audio_artifact_from_file(harmony_dry),
            "instrumental": audio_artifact_from_file(inst),
        },
        phrases=[p1, p2],
    )


def _mock_converter(phrase: PhraseSegment, engine: str, sub_persona: str, seed: int, params: Dict[str, Any], output_wav: Path) -> Path:
    del sub_persona, params
    base_freq = 330.0 if phrase.phrase_id == "p_001" else 493.88
    freq = base_freq + float(seed % 7) * 3.0
    amp = 0.2 if engine == "rvc_applio" else 0.24
    return _write_sine(output_wav, freq=freq, duration_s=2.0, sr=44100, amp=amp)


def _make_card(passed: bool = True, sim: float = 0.90, rmse: float = 12.0, rough: int = 0) -> AuditScoreCard:
    return AuditScoreCard(
        speaker_similarity=sim,
        f0_rmse_cents=rmse,
        octave_jump_spans=0,
        roughness_bad_spans=rough,
        sibilance_crest_db=-12.0,
        silence_leak_rms_db=-65.0,
        passed=passed,
    )


def test_orchestrator_cache_hit_skips_converter(tmp_path: Path):
    cfg = _make_mock_config(tmp_path)
    job_dir = tmp_path / "workspace" / "job_cache"
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)
    manifest = _seed_stems_and_manifest(job_dir)

    calls = {"count": 0}

    def counting_converter(phrase, engine, sub_persona, seed, params, output_wav):
        calls["count"] += 1
        return _mock_converter(phrase, engine, sub_persona, seed, params, output_wav)

    # 第一次运行：2 句 x 2 seeds = 4 次真实转换
    manifest = orch.run_convert(manifest, seeds_per_phrase=2, converter_override=counting_converter)
    assert calls["count"] == 4
    assert sum(len(p.candidates) for p in manifest.phrases) == 4

    # 清空 candidates 后重跑同一配置：全部命中 SHA256 缓存，converter 调用数严格为 0
    for p in manifest.phrases:
        p.candidates.clear()
    calls["count"] = 0
    manifest2 = orch.run_convert(manifest, seeds_per_phrase=2, converter_override=counting_converter)
    assert calls["count"] == 0
    assert sum(len(p.candidates) for p in manifest2.phrases) == 4


def test_orchestrator_auto_heal_bad_phrase_only(tmp_path: Path):
    cfg = _make_mock_config(tmp_path)
    job_dir = tmp_path / "workspace" / "job_heal"
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)
    manifest = _seed_stems_and_manifest(job_dir)
    manifest = orch.run_convert(manifest, seeds_per_phrase=2, converter_override=_mock_converter)

    healed_phrases = []

    def mock_auditor(phrase: PhraseSegment, take: CandidateTake) -> AuditScoreCard:
        if phrase.phrase_id == "p_001":
            return _make_card(passed=True, sim=0.91, rmse=10.0)
        if "healed" in take.take_id:
            return _make_card(passed=True, sim=0.89, rmse=14.0)
        return _make_card(passed=False, sim=0.62, rmse=65.0, rough=2)

    def mock_heal(phrase: PhraseSegment, prescription: Dict[str, Any], round_idx: int) -> CandidateTake:
        healed_phrases.append((phrase.phrase_id, round_idx, prescription["issue_codes"]))
        wav = _write_sine(job_dir / "candidates" / f"{phrase.phrase_id}_healed_r{round_idx}.wav", freq=495.0, duration_s=2.0)
        return CandidateTake(
            take_id=f"{phrase.phrase_id}_healed_r{round_idx}",
            cache_key=f"heal_{phrase.phrase_id}_{round_idx}",
            backend="local_4060",
            engine="yingmusic_svc",
            sub_persona="belt",
            seed=99 + round_idx,
            params={"diffusion_steps": 60},
            artifact=audio_artifact_from_file(wav),
        )

    manifest = orch.run_audit_and_heal(manifest, auditor_fn=mock_auditor, heal_fn=mock_heal)
    assert len(healed_phrases) == 1
    assert healed_phrases[0][0] == "p_002"
    assert "pitch_instability" in healed_phrases[0][2]
    assert "speaker_similarity_low" in healed_phrases[0][2]
    assert manifest.get_phrase("p_002").selected_take_id == "p_002_healed_r1"
    assert len(manifest.attempt_ledger) == 1


def test_orchestrator_consecutive_degradation_rollback(tmp_path: Path):
    cfg = _make_mock_config(tmp_path)
    job_dir = tmp_path / "workspace" / "job_rollback"
    ledger = AttemptLedgerManager(max_rounds_per_phrase=3, max_consecutive_degradations=2)
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir, ledger=ledger)
    manifest = _seed_stems_and_manifest(job_dir)
    manifest = orch.run_convert(manifest, seeds_per_phrase=1, converter_override=_mock_converter)

    # 仅保留 p_002 以便专注验证连续 2 次劣化回滚
    manifest.phrases = [manifest.get_phrase("p_002")]
    orig_take_id = manifest.phrases[0].candidates[0].take_id

    def failing_auditor(_phrase: PhraseSegment, take: CandidateTake) -> AuditScoreCard:
        if take.take_id == orig_take_id:
            return _make_card(passed=False, sim=0.72, rmse=50.0, rough=0)
        if take.take_id.endswith("_r1"):
            return _make_card(passed=False, sim=0.60, rmse=70.0, rough=1)
        return _make_card(passed=False, sim=0.50, rmse=90.0, rough=2)

    rounds = []

    def degrading_heal(phrase: PhraseSegment, _prescription: Dict[str, Any], round_idx: int) -> CandidateTake:
        rounds.append(round_idx)
        wav = _write_sine(job_dir / "candidates" / f"{phrase.phrase_id}_bad_r{round_idx}.wav", freq=500.0, duration_s=2.0)
        return CandidateTake(
            take_id=f"{phrase.phrase_id}_bad_r{round_idx}",
            cache_key=f"bad_{round_idx}",
            backend="local_4060",
            engine="yingmusic_svc",
            sub_persona="belt",
            seed=200 + round_idx,
            params={},
            artifact=audio_artifact_from_file(wav),
        )

    manifest = orch.run_audit_and_heal(manifest, auditor_fn=failing_auditor, heal_fn=degrading_heal)
    assert rounds == [1, 2]
    assert len(manifest.attempt_ledger) == 2
    assert manifest.attempt_ledger[-1].rolled_back is True
    assert manifest.get_phrase("p_002").selected_take_id == orig_take_id


def test_orchestrator_subagent_handoff_pause_and_resume(tmp_path: Path):
    cfg = _make_mock_config(tmp_path)
    cfg.judge.mode = "subagent_handoff"
    job_dir = tmp_path / "workspace" / "job_handoff"
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)
    manifest = _seed_stems_and_manifest(job_dir)
    orch._save_manifest(manifest)

    def mock_mix_audit(_ctx, _targets):
        return {"passed": True, "warnings": [], "metrics": {"mock": True}}

    # 第一次 run_all：自动跑到 judge，优雅暂停并返回 awaiting_subagent_handoff
    res1 = orch.run_all(
        seeds_per_phrase=2,
        converter_override=_mock_converter,
        auditor_fn=lambda _p, t: _make_card(passed=True, sim=0.88 + 0.01 * (t.seed % 2)),
        mix_auditor_override=mock_mix_audit,
        judge_params={"audio_format": "wav"},
    )
    assert res1["status"] == "awaiting_subagent_handoff"
    assert len(res1["pending_phrases"]) == 2

    # 模拟独立 Subagent 听完并落盘 verdict.json
    for item in res1["pending_phrases"]:
        req = json.loads(Path(item["handoff_request_path"]).read_text(encoding="utf-8"))
        assert "blind_keys" not in json.dumps(req)
        labels = req["labels"]
        verdict = {
            "selected_label": labels[0],
            "double_track_label": labels[1] if len(labels) > 1 else None,
            "rankings": [
                {"label": lbl, "rank": idx + 1, "notes": "mock subagent review"}
                for idx, lbl in enumerate(labels)
            ],
        }
        Path(item["verdict_path"]).write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")

    # 第二次 run_all：自动从 manifest.json 断点续跑并完成 48k/24-bit FLAC 导出
    out_flac = tmp_path / "output" / "handoff_master.flac"
    res2 = orch.run_all(
        seeds_per_phrase=2,
        converter_override=_mock_converter,
        auditor_fn=lambda _p, _t: _make_card(passed=True),
        mix_auditor_override=mock_mix_audit,
        output_flac=out_flac,
        lossless_48k24=True,
    )
    assert res2["status"] == "completed"
    assert res2["passed"] is True
    assert out_flac.is_file()
    info = sf.info(str(out_flac))
    assert info.samplerate == 48000
    assert info.subtype == "PCM_24"

    final_manifest = load_manifest(orch.manifest_path)
    assert all(p.selected_take_id is not None for p in final_manifest.phrases)


def test_orchestrator_noop_end_to_end_mock_loop(tmp_path: Path):
    cfg = _make_mock_config(tmp_path)
    cfg.judge.mode = "noop"
    job_dir = tmp_path / "workspace" / "job_noop"
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)

    def mock_sep(ctx, _source, _params):
        sr = 44100
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        env = np.ones_like(t)
        # 句间自然换气谷值 (1.85s~2.15s)，确保切点未落在高能元音上
        env[int(1.85 * sr) : int(2.15 * sr)] = 0.0
        lead = (0.2 * env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        sf.write(str(ctx.clean_vocals_wav), lead, sr, subtype="FLOAT")
        _write_sine(ctx.backing_vocals_wav, freq=554.37, duration_s=4.0, sr=sr, amp=0.08)
        _write_sine(ctx.instrumental_base_wav, freq=220.0, duration_s=4.0, sr=sr, amp=0.15)
        _write_sine(ctx.input_wav, freq=440.0, duration_s=4.0, sr=sr, amp=0.25)
        return {
            "clean_vocals": ctx.clean_vocals_wav,
            "backing_vocals": ctx.backing_vocals_wav,
            "instrumental_base": ctx.instrumental_base_wav,
        }

    def mock_profiler(_ctx, _char_profile):
        return {
            "global_pitch_shift": 0,
            "structure": {
                "sections": [
                    {"type": "sparse_verse", "start_sec": 0.0, "end_sec": 2.0, "has_vocal": True},
                    {"type": "dense_chorus", "start_sec": 2.0, "end_sec": 4.0, "has_vocal": True},
                ]
            },
        }

    out_flac = tmp_path / "output" / "noop_master.flac"
    res = orch.run_all(
        source="mock_song.wav",
        character_id="demo_char",
        lyrics="line one\nline two",
        lang=LanguageCode.ZH,
        seeds_per_phrase=2,
        separator_override=mock_sep,
        profiler_override=mock_profiler,
        aligner_fn=lambda _wav, _lyr, _lang: [(0, 2000, "line one"), (2000, 4000, "line two")],
        converter_override=_mock_converter,
        auditor_fn=lambda _p, t: _make_card(passed=True, sim=0.85 + 0.03 * (t.seed % 2)),
        mix_auditor_override=lambda _ctx, _t: {"passed": True, "warnings": [], "metrics": {"ok": True}},
        output_flac=out_flac,
        lossless_48k24=True,
    )
    assert res["status"] == "completed"
    assert res["passed"] is True
    assert res["double_track_applied"] is True
    assert out_flac.is_file()
    info = sf.info(str(out_flac))
    assert info.samplerate == 48000
    assert info.subtype == "PCM_24"


def test_cli_help_all_subcommands_and_zero_side_effects(tmp_path: Path):
    from coverharness.cli import build_parser

    parser = build_parser()
    actions = parser._subparsers._group_actions[0].choices
    expected = {
        "run",
        "prep",
        "guide",
        "convert",
        "audit",
        "judge",
        "mix",
        "train",
        "list-plugins",
        "analyze",
        "init-recipe",
        "profile-character",
        "extract-refs",
        "blind-pack",
    }
    assert expected.issubset(set(actions.keys()))

    # Verify global --config / --profile and subcommand --help in fresh isolated cwd
    for cmd in sorted(expected):
        proc = subprocess.run(
            [sys.executable, "-m", "coverharness", cmd, "--help"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"--help failed for {cmd}: {proc.stderr}"

    # Verify import coverharness has zero heavy imports and creates no cache/
    probe = (
        "import sys, json; import coverharness; "
        "heavy = [m for m in ('torch', 'pedalboard', 'librosa', 'soxr', 'parselmouth') if m in sys.modules]; "
        "print(json.dumps({'heavy': heavy, 'registries': sorted(coverharness.__all__)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert info["heavy"] == []
    assert info["registries"] == [
        "ANALYZERS",
        "AUDITORS",
        "CONVERTERS",
        "DSP_NODES",
        "JUDGES",
        "RUNTIME_BACKENDS",
        "SEPARATORS",
    ]
    assert not (tmp_path / "cache").exists()
