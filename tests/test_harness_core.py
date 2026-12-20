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


def test_acoustic_profiler_wide_range_pitch_headroom(tmp_path: Path):
    sr = 44100
    t_low = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    t_mid = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    t_hi = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    # Wide-range synthetic vocal: 185 Hz low verse, 370 Hz mid, 554 Hz chorus
    y = np.concatenate([
        0.25 * np.sin(2 * np.pi * 185.0 * t_low),
        0.25 * np.sin(2 * np.pi * 370.0 * t_mid),
        0.25 * np.sin(2 * np.pi * 554.0 * t_hi),
    ]).astype(np.float32)
    clean_wav = tmp_path / "clean_vocals.wav"
    sf.write(str(clean_wav), y, sr)

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    char_profile = {
        "vocal_range": {
            "comfortable_min_hz": 250.0,
            "target_p50_hz": 430.0,
            "target_p90_hz": 622.0,
            "ceiling_hz": 784.0,
        }
    }
    report = ANALYZERS.create("acoustic_profiler").analyze(ctx, character_profile=char_profile)
    pp = report["pitch_profile"]
    assert pp["recommended_vocal_pitch"] == 2
    assert pp["max_safe_vocal_pitch"] >= 4
    assert pp["low_register_relief_pitch"] > pp["recommended_vocal_pitch"]
    assert pp["relief_projected_p90_hz"] <= 784.0
    assert pp["wide_range_pinched"] is True
