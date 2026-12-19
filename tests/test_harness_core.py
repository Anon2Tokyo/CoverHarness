"""CPU-only unit tests for CoverHarness registries, recipes, DSP nodes, and auditors."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

import coverharness  # noqa: F401 - triggers built-in plugin registration
from coverharness.interfaces import JobContext
from coverharness.recipe import build_recipe_template, validate_convert_recipe, validate_mix_recipe
from coverharness.registry import ANALYZERS, AUDITORS, CONVERTERS, DSP_NODES, SEPARATORS


REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_test_tone(path: Path, freq: float = 440.0, duration_s: float = 2.0, sr: int = 44100) -> Path:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    # 0.4s silence -> 1.2s active tone -> 0.4s silence
    env = np.zeros_like(t)
    a, b = int(0.4 * sr), int(1.6 * sr)
    env[a:b] = 0.25
    wave = (env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([wave, wave], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def test_builtin_plugins_registered():
    assert "roformer_4stem" in SEPARATORS.names()
    assert "acoustic_profiler" in ANALYZERS.names()
    assert {"rvc_v2", "seed_vc", "hybrid_router"}.issubset(set(CONVERTERS.names()))
    assert {
        "source_soft_gate",
        "vocal_rider",
        "tube_warmth",
        "vocal_eq_dynamics",
        "studio_reverb_send",
        "stereo_delay_send",
        "inst_pitch_shift",
        "sidechain_mix",
        "two_pass_loudnorm",
    }.issubset(set(DSP_NODES.names()))
    assert {
        "vocal_artifact_auditor",
        "vocal_roughness_auditor",
        "speaker_similarity_auditor",
        "mix_reference_auditor",
    }.issubset(set(AUDITORS.names()))


def test_example_recipe_and_template_validation():
    example_recipe = json.loads((REPO_ROOT / "examples" / "recipe_ballad.example.json").read_text(encoding="utf-8"))
    validate_convert_recipe(example_recipe)
    validate_mix_recipe(example_recipe)

    for eng in ("rvc_v2", "seed_vc"):
        tpl = build_recipe_template(character="example_vocalist", engine=eng)
        validate_convert_recipe(tpl)
        validate_mix_recipe(tpl)


def test_dsp_nodes_and_vocal_auditors_cpu_smoke(tmp_path: Path):
    src_wav = _write_test_tone(tmp_path / "clean_vocals.wav", freq=440.0)
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")

    # 1. source_soft_gate
    gate = DSP_NODES.create("source_soft_gate")
    state = gate.process(
        ctx,
        {"vocal_wav": src_wav, "source_vocal_wav": src_wav, "_step_idx": 1},
        {"open_threshold": 0.008, "close_threshold": 0.004, "pre_hold_ms": 30, "post_hold_ms": 80, "fade_ms": 20},
    )
    assert Path(state["vocal_wav"]).is_file()

    # 2. tube_warmth
    tube = DSP_NODES.create("tube_warmth")
    state = tube.process(
        ctx,
        {**state, "_step_idx": 2},
        {"drive": 2.0, "bias": 0.08, "mix": 0.3, "lp_hz": 7000.0},
    )
    out_wav = Path(state["vocal_wav"])
    assert out_wav.is_file()
    y, sr = sf.read(str(out_wav), dtype="float32")
    assert sr == 44100 and np.max(np.abs(y)) > 0.05

    # 3. vocal_artifact_auditor & vocal_roughness_auditor
    art = AUDITORS.create("vocal_artifact_auditor").audit(
        ctx, {"source_wav": src_wav, "converted_wav": out_wav}
    )
    assert "metrics" in art and "harsh_2500_6500_delta_db" in art["metrics"]

    rough = AUDITORS.create("vocal_roughness_auditor").audit(
        ctx, {"source_wav": src_wav, "converted_wav": out_wav}
    )
    assert "metrics" in rough and "roughness_flatness_ratio" in rough["metrics"]


def test_rvc_post_pitch_shift_preserves_length(tmp_path: Path):
    from coverharness.converters.rvc_v2 import _apply_post_pitch_shift

    wav = _write_test_tone(tmp_path / "tone.wav", freq=440.0, duration_s=1.0, sr=44100)
    before, sr_before = sf.read(str(wav), dtype="float32")
    _apply_post_pitch_shift(wav, semitones=-4.0)
    after, sr_after = sf.read(str(wav), dtype="float32")
    assert sr_after == sr_before
    assert after.shape == before.shape
    assert np.max(np.abs(after)) > 0.05
