"""Pure-CPU unit tests for CoverHarness v2.0 schema/* and utils/* (task0)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zero_import_side_effects(tmp_path: Path):
    """Importing schema.config, schema.manifest, and utils.audio must have zero side effects.

    Note: src/coverharness/__init__.py still calls legacy env.init_environment() until task8
    removes that side effect, so we load the target modules directly inside empty synthetic
    package namespaces to assert zero side effects of the task0 modules themselves.
    """
    src_pkg = REPO_ROOT / "src" / "coverharness"
    script = f"""
import importlib.util, json, os, sys, types
from pathlib import Path

env_before = dict(os.environ)

for pkg_name, pkg_path in [
    ("coverharness", {str(src_pkg)!r}),
    ("coverharness.schema", {str(src_pkg / "schema")!r}),
    ("coverharness.utils", {str(src_pkg / "utils")!r}),
]:
    mod = types.ModuleType(pkg_name)
    mod.__path__ = [pkg_path]
    sys.modules[pkg_name] = mod

for mod_name, file_path in [
    ("coverharness.schema.config", {str(src_pkg / "schema" / "config.py")!r}),
    ("coverharness.schema.manifest", {str(src_pkg / "schema" / "manifest.py")!r}),
    ("coverharness.utils.audio", {str(src_pkg / "utils" / "audio.py")!r}),
]:
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

env_after = dict(os.environ)
heavy = ["torch", "pedalboard", "soxr", "librosa", "parselmouth"]
loaded_heavy = [m for m in heavy if m in sys.modules]
diff_keys = sorted(set(env_before.keys()) ^ set(env_after.keys()))
diff_vals = sorted(k for k in set(env_before) & set(env_after) if env_before[k] != env_after[k])
print(json.dumps({{
    "loaded_heavy": loaded_heavy,
    "cache_exists": Path("cache").exists(),
    "diff_keys": diff_keys,
    "diff_vals": diff_vals,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout.strip())
    assert report["loaded_heavy"] == [], f"Unexpected heavy imports: {report['loaded_heavy']}"
    assert report["cache_exists"] is False, "cache/ directory must not be created on import"
    assert report["diff_keys"] == [], f"os.environ keys mutated on import: {report['diff_keys']}"
    assert report["diff_vals"] == [], f"os.environ values mutated on import: {report['diff_vals']}"


def test_config_layered_merge_and_explicit_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from coverharness.schema.config import (
        apply_runtime_env,
        get_config,
        load_config,
        reset_config,
        set_config,
    )

    profile_toml = tmp_path / "profile.toml"
    profile_toml.write_text(
        """
[paths]
models_dir = "prof_models"
cache_dir = "prof_cache"

[runtime]
train_and_separate = "colab_a100"
batch_convert = "colab_l4"
isolate_cache = true

[judge]
mode = "subagent_handoff"

[training]
epoch_candidates = [100, 200]
""".strip(),
        encoding="utf-8",
    )

    cfg_dir = tmp_path / "cfg_root"
    cfg_dir.mkdir()
    config_toml = cfg_dir / "coverharness.toml"
    config_toml.write_text(
        """
[paths]
models_dir = "cfg_models"
workspace_dir = "cfg_workspace"

[runtime]
batch_convert = "ssh_remote"
proxy_url = "http://127.0.0.1:7897"

[backends]
applio_dir = "engine/CustomApplio"
""".strip(),
        encoding="utf-8",
    )

    # Clear relevant env vars first
    for key in (
        "COVERHARNESS_CONFIG",
        "COVERHARNESS_MODELS_DIR",
        "COVERHARNESS_CACHE_DIR",
        "COVERHARNESS_WORKSPACE_DIR",
        "COVERHARNESS_OUTPUT_DIR",
        "COVERHARNESS_ENGINE_DIR",
        "COVERHARNESS_APPLIO_DIR",
        "COVERHARNESS_SEEDVC_DIR",
        "COVERHARNESS_CAMPPLUS_CKPT",
        "COVERHARNESS_ERES2NETV2_CKPT",
        "COVERHARNESS_FFMPEG",
        "COVERHARNESS_FFPROBE",
        "COVERHARNESS_ISOLATE_CACHE",
        "COVERHARNESS_PROXY_URL",
        "SEED_VC_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    env_output_dir = tmp_path / "env_output"
    env_campplus = tmp_path / "campplus.onnx"
    env_eres = tmp_path / "eres2netv2.onnx"
    monkeypatch.setenv("COVERHARNESS_OUTPUT_DIR", str(env_output_dir))
    monkeypatch.setenv("COVERHARNESS_CAMPPLUS_CKPT", str(env_campplus))
    monkeypatch.setenv("COVERHARNESS_ERES2NETV2_CKPT", str(env_eres))
    monkeypatch.setenv("COVERHARNESS_FFMPEG", "custom_ffmpeg")
    monkeypatch.setenv("COVERHARNESS_FFPROBE", "custom_ffprobe")
    monkeypatch.setenv("COVERHARNESS_PROXY_URL", "http://127.0.0.1:9999")

    cfg = load_config(config_path=config_toml, profile_path=profile_toml)
    # config overrides profile; relative paths resolved against config_toml.parent
    assert cfg.paths.models_dir == (cfg_dir / "cfg_models").resolve()
    assert cfg.paths.cache_dir == (cfg_dir / "prof_cache").resolve()
    assert cfg.paths.workspace_dir == (cfg_dir / "cfg_workspace").resolve()
    assert cfg.paths.output_dir == env_output_dir.resolve()
    assert cfg.backends.applio_dir == (cfg_dir / "engine/CustomApplio").resolve()
    assert cfg.backends.campplus_ckpt == env_campplus.resolve()
    assert cfg.backends.eres2netv2_ckpt == env_eres.resolve()
    assert cfg.binaries.ffmpeg == "custom_ffmpeg"
    assert cfg.binaries.ffprobe == "custom_ffprobe"
    assert cfg.runtime.train_and_separate == "colab_a100"
    assert cfg.runtime.batch_convert == "ssh_remote"
    assert cfg.runtime.proxy_url == "http://127.0.0.1:9999"
    assert cfg.training.epoch_candidates == [100, 200]

    # Derived cache properties
    assert cfg.hf_cache_dir == cfg.paths.cache_dir / "huggingface"
    assert cfg.torch_cache_dir == cfg.paths.cache_dir / "torch"
    assert cfg.tmp_cache_dir == cfg.paths.cache_dir / "tmp"
    assert cfg.separator_model_dir == cfg.paths.cache_dir / "audio_separator"
    assert cfg.applio_config_dir == cfg.paths.cache_dir / "applio_config"
    assert cfg.bin_dir == cfg.paths.engine_dir / "bin"
    assert not cfg.hf_cache_dir.exists()

    # Global config accessors
    reset_config()
    set_config(cfg)
    assert get_config() is cfg
    reset_config()

    # Explicit apply_runtime_env creates directories and sets env vars
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("APPLIO_CONFIG_DIR", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    apply_runtime_env(cfg)
    assert cfg.hf_cache_dir.is_dir()
    assert cfg.torch_cache_dir.is_dir()
    assert cfg.tmp_cache_dir.is_dir()
    assert os.environ["HF_HOME"] == str(cfg.hf_cache_dir)
    assert os.environ["TORCH_HOME"] == str(cfg.torch_cache_dir)
    assert os.environ["HTTP_PROXY"] == "http://127.0.0.1:9999"
    assert os.environ["HTTPS_PROXY"] == "http://127.0.0.1:9999"


def test_song_manifest_roundtrip_and_helpers(tmp_path: Path):
    from coverharness.schema.manifest import (
        AttemptRecord,
        AudioArtifact,
        AuditScoreCard,
        CandidateTake,
        LanguageCode,
        PhraseSegment,
        SongManifest,
        load_manifest,
        save_manifest,
    )

    assert [lang.value for lang in LanguageCode] == ["zh", "yue", "en", "ja"]

    def _art(name: str, ch: int = 1) -> AudioArtifact:
        return AudioArtifact(
            uri=tmp_path / name,
            sample_rate=44100,
            channels=ch,  # type: ignore[arg-type]
            duration_ms=3200,
            sha256="a" * 64,
            integrated_lufs=-16.5,
        )

    score = AuditScoreCard(
        speaker_similarity=0.86,
        f0_rmse_cents=12.4,
        octave_jump_spans=0,
        roughness_bad_spans=0,
        sibilance_crest_db=6.2,
        silence_leak_rms_db=-64.0,
        judge_backend="subagent_handoff",
        judge_emotion_rank=1,
        judge_emotion_notes="Natural breath and clean belt transition",
        passed=True,
    )
    take = CandidateTake(
        take_id="p_001_t01",
        cache_key="b" * 64,
        backend="colab_l4",
        engine="yingmusic_svc",
        sub_persona="belt",
        seed=42,
        params={"steps": 40, "cfg": 0.65, "dry": True, "ref_key": "belt"},
        artifact=_art("take1.wav", ch=1),
        audit=score,
    )

    langs = [LanguageCode.ZH, LanguageCode.YUE, LanguageCode.EN, LanguageCode.JA]
    phrases = [
        PhraseSegment(
            phrase_id=f"p_{idx:03d}",
            core_start_ms=idx * 4000,
            core_end_ms=idx * 4000 + 3200,
            lang=lang,
            lyrics=f"line_{lang.value}",
            section_role="dense_chorus" if idx % 2 else "sparse_verse",
            f0_p50_hz=330.0 + idx * 10,
            f0_p95_hz=520.0 + idx * 10,
            energy_rms_db=-14.0,
            source_slice=_art(f"src_{idx}.wav"),
            candidates=[take] if idx == 1 else [],
            selected_take_id="p_001_t01" if idx == 1 else None,
        )
        for idx, lang in enumerate(langs, start=1)
    ]
    assert phrases[0].pad_left_ms == 2000
    assert phrases[0].pad_right_ms == 2000

    manifest = SongManifest(
        job_id="demo_song",
        character_id="demo_char",
        global_pitch_shift_semitones=2,
        stems={
            "lead_dry": _art("lead.wav", ch=1),
            "harmony_dry": _art("harmony.wav", ch=2),
            "instrumental": _art("inst.wav", ch=2),
        },
        phrases=phrases,
        attempt_ledger=[],
    )
    assert manifest.schema_version == "2.0"
    assert manifest.next_attempt_seq() == 1
    manifest.attempt_ledger.append(
        AttemptRecord(
            attempt_seq=1,
            phrase_id="p_001",
            action_reason="initial_draw",
            prev_best_take_id=None,
            new_take_id="p_001_t01",
            score_delta=0.12,
            rolled_back=False,
        )
    )
    assert manifest.next_attempt_seq() == 2

    out_path = save_manifest(manifest, tmp_path / "manifest.json")
    loaded = load_manifest(out_path)
    assert loaded == manifest
    assert loaded.get_phrase("p_004") is not None
    assert loaded.get_phrase("p_004").lang is LanguageCode.JA  # type: ignore[union-attr]
    assert loaded.get_take("p_001", "p_001_t01") == take
    assert loaded.get_take("p_001", "missing") is None
    assert loaded.get_phrase("missing") is None


def test_recipe_v2_and_span_validation():
    from coverharness.schema.recipe import (
        RecipeV2,
        RecipeValidationError,
        SpanOverride,
        build_recipe_template,
        validate_convert_recipe,
        validate_mix_recipe,
    )

    example = json.loads((REPO_ROOT / "examples" / "recipe_ballad.example.json").read_text(encoding="utf-8"))
    parsed = RecipeV2.model_validate(example)
    assert parsed.character == "example_vocalist"
    validate_convert_recipe(example)
    validate_mix_recipe(example)

    # phrase_overrides supported and validated
    tpl = build_recipe_template("demo_char", engine="rvc_v2")
    tpl["convert"]["phrase_overrides"] = {"p_007": {"engine": "yingmusic_svc", "seed": 99}}
    tpl["mix"]["phrase_overrides"] = {"p_007": {"studio_reverb_send": {"wet_level": 0.25}}}
    tpl["convert"]["span_overrides"] = [{"start_sec": 10.0, "end_sec": 14.5, "engine": "seed_vc"}]
    validate_convert_recipe(tpl)
    validate_mix_recipe(tpl)
    assert "p_007" in RecipeV2.model_validate(tpl).convert.phrase_overrides  # type: ignore[union-attr]

    # Invalid SpanOverride rejected by both Pydantic and helper validator
    with pytest.raises(ValidationError):
        SpanOverride(start_sec=-1.0, end_sec=2.0)
    with pytest.raises(ValidationError):
        SpanOverride(start_sec=5.0, end_sec=5.0)
    with pytest.raises(ValidationError):
        SpanOverride(start_sec=6.0, end_sec=4.0)

    bad_conv = json.loads(json.dumps(tpl))
    bad_conv["convert"]["span_overrides"] = [{"start_sec": 5.0, "end_sec": 3.0}]
    with pytest.raises(RecipeValidationError):
        validate_convert_recipe(bad_conv)

    bad_bool_pitch = json.loads(json.dumps(tpl))
    bad_bool_pitch["convert"]["pitch"] = True
    with pytest.raises(RecipeValidationError):
        validate_convert_recipe(bad_bool_pitch)

    bad_phrase_ov = json.loads(json.dumps(tpl))
    bad_phrase_ov["mix"]["phrase_overrides"] = {"p_001": "not_a_dict"}
    with pytest.raises(RecipeValidationError):
        validate_mix_recipe(bad_phrase_ov)


def test_character_profile_legacy_and_v2_models(tmp_path: Path):
    from coverharness.schema.character import (
        CharacterProfile,
        list_characters,
        load_character_profile,
        normalize_character_profile,
        resolve_rvc_models,
    )

    legacy = {
        "character": "legacy_hero",
        "pitch_range_hz": {
            "comfort_min": 210,
            "comfort_max": 660,
            "sweet_spot_min": 260,
            "sweet_spot_max": 560,
            "ceiling_hz": 740,
        },
        "timbre_traits": ["rock_grit", "powerful_belt"],
        "models": {
            "clean_primary_pth": "clean_klm50.pth",
            "clean_index": "clean.index",
            "belt_yingmusic_ckpt": "belt_ying.pt",
        },
    }
    norm = normalize_character_profile(legacy)
    assert norm["vocal_range"]["comfortable_min_hz"] == 210.0
    assert norm["vocal_range"]["target_p90_hz"] == 560.0
    assert norm["vocal_range"]["ceiling_hz"] == 740.0
    assert "rock_grit" in norm["acoustic_traits"]

    profile = CharacterProfile.model_validate(norm)
    assert profile.models.clean_primary_pth == Path("clean_klm50.pth")
    assert profile.models.belt_yingmusic_ckpt == Path("belt_ying.pt")
    assert profile.models.clean_index == Path("clean.index")

    char_dir = tmp_path / "models" / "hero"
    char_dir.mkdir(parents=True)
    (char_dir / "clean_klm50.pth").write_bytes(b"pth")
    (char_dir / "clean.index").write_bytes(b"idx")
    (char_dir / "metadata.json").write_text(json.dumps(legacy), encoding="utf-8")

    assert list_characters(models_dir=tmp_path / "models") == ["hero"]
    loaded = load_character_profile("hero", models_dir=tmp_path / "models")
    assert loaded["vocal_range"]["ceiling_hz"] == 740.0
    pth, idx = resolve_rvc_models("hero", models_dir=tmp_path / "models")
    assert pth == (char_dir / "clean_klm50.pth").resolve()
    assert idx == (char_dir / "clean.index").resolve()


def test_utils_audio_primitives(tmp_path: Path):
    from coverharness.utils.audio import (
        apply_ltas_match,
        audio_artifact_from_file,
        compute_ltas_db,
        find_nearest_zero_crossing,
        is_url,
        resample_audio,
        sanitize_filename,
        sha256_file,
    )

    assert is_url("https://example.com/song") is True
    assert is_url("local/path.wav") is False
    assert sanitize_filename('My:Song/Title*?"v1"') == "My_Song_Title_v1"

    # 1. sha256_file & audio_artifact_from_file
    sr = 48000
    dur = 0.5
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_path = tmp_path / "tone_48k.wav"
    stereo = np.stack([tone, tone], axis=1)
    sf.write(str(wav_path), stereo, sr, subtype="PCM_16")

    expected_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
    assert sha256_file(wav_path) == expected_sha
    art = audio_artifact_from_file(wav_path)
    assert art.sample_rate == 48000
    assert art.channels == 2
    assert art.duration_ms == 500
    assert art.sha256 == expected_sha

    # 2. resample_audio 48k -> 44.1k (1D and 2D)
    y_1d = resample_audio(tone, 48000, 44100)
    expected_len = int(round(len(tone) * 44100 / 48000))
    assert y_1d.dtype == np.float32
    assert abs(len(y_1d) - expected_len) <= 2
    spec = np.abs(np.fft.rfft(y_1d))
    freqs = np.fft.rfftfreq(len(y_1d), d=1.0 / 44100.0)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 440.0) <= 3.0

    y_2d = resample_audio(stereo, 48000, 44100)
    assert y_2d.ndim == 2 and y_2d.shape[1] == 2
    assert abs(y_2d.shape[0] - expected_len) <= 2

    # 3. find_nearest_zero_crossing on sine wave
    sr_zc = 44100
    n_zc = 4410
    sine = np.sin(2.0 * np.pi * 100.0 * np.arange(n_zc, dtype=np.float32) / sr_zc)
    # 100 Hz @ 44100 Hz crosses zero near index 220/221
    zc = find_nearest_zero_crossing(sine, idx=190, window_samples=60)
    assert abs(float(sine[zc])) < 0.02
    assert 215 <= zc <= 225
    assert find_nearest_zero_crossing(sine, idx=0, window_samples=10) == 0
    assert find_nearest_zero_crossing(np.zeros(0, dtype=np.float32), idx=5) == 0

    # 4. compute_ltas_db & apply_ltas_match: dull -> bright spectral tilt shift
    sr_l = 44100
    n_l = sr_l * 2
    rng = np.random.default_rng(7)
    from scipy.signal import butter, sosfilt

    white_a = rng.standard_normal(n_l).astype(np.float32)
    white_b = rng.standard_normal(n_l).astype(np.float32)
    lp = butter(2, 600.0 / (0.5 * sr_l), btype="low", output="sos")
    hp = butter(2, 3000.0 / (0.5 * sr_l), btype="high", output="sos")
    dull = sosfilt(lp, white_a).astype(np.float32) * 0.4 + sosfilt(hp, white_a).astype(np.float32) * 0.05
    bright = sosfilt(lp, white_b).astype(np.float32) * 0.1 + sosfilt(hp, white_b).astype(np.float32) * 0.35

    matched = apply_ltas_match(dull, bright, sr=sr_l, max_gain_db=6.0, strength=0.8)
    assert matched.shape == dull.shape and matched.dtype == np.float32

    centers, db_before = compute_ltas_db(dull, sr=sr_l)
    _, db_after = compute_ltas_db(matched, sr=sr_l)
    assert len(centers) == 32 and len(db_before) == 32
    lo_mask = centers < 500.0
    hi_mask = centers > 4000.0
    tilt_before = float(np.mean(db_before[hi_mask]) - np.mean(db_before[lo_mask]))
    tilt_after = float(np.mean(db_after[hi_mask]) - np.mean(db_after[lo_mask]))
    assert tilt_after > tilt_before + 4.0, (
        f"Expected high-freq relative gain to rise substantially: before={tilt_before:.2f}dB, after={tilt_after:.2f}dB"
    )

    # 2D preservation
    matched_2d = apply_ltas_match(np.stack([dull, dull], axis=1), bright, sr=sr_l, max_gain_db=6.0, strength=0.8)
    assert matched_2d.shape == (n_l, 2) and matched_2d.dtype == np.float32


def test_utils_f0_migrated_verbatim():
    from coverharness.utils.f0 import _suppress_isolated_octave_glitches, estimate_vibrato, extract_f0_contour

    raw = np.full(30, 300.0, dtype=np.float32)
    raw[10] = 600.0
    raw[20] = 150.0
    cleaned = _suppress_isolated_octave_glitches(raw, np.ones(30, dtype=bool))
    assert float(np.max(np.abs(cleaned - 300.0))) < 1.0

    legacy_path = REPO_ROOT / "src" / "coverharness" / "f0.py"
    dst_path = REPO_ROOT / "src" / "coverharness" / "utils" / "f0.py"
    assert not legacy_path.exists()
    assert dst_path.is_file() and dst_path.stat().st_size > 0
    assert callable(extract_f0_contour) and callable(estimate_vibrato)


def test_content_addressable_cache(tmp_path: Path):
    from coverharness.core.cache import ContentAddressableCache

    cache_dir = tmp_path / "cas_cache"
    cache = ContentAddressableCache(cache_dir)
    # Initializing cache must not eagerly create directory
    assert not cache_dir.exists()

    # Key order independence (including nested dicts)
    key_a = ContentAddressableCache.make_key(
        source_sha256="a" * 64,
        engine="rvc_applio",
        sub_persona="clean",
        seed=42,
        params={"b": 2, "a": 1, "nested": {"y": True, "x": 0.5}},
        character_id="demo_char",
    )
    key_b = ContentAddressableCache.make_key(
        source_sha256="a" * 64,
        engine="rvc_applio",
        sub_persona="clean",
        seed=42,
        params={"nested": {"x": 0.5, "y": True}, "a": 1, "b": 2},
        character_id="demo_char",
    )
    assert len(key_a) == 64
    assert key_a == key_b

    # Sensitivity to any field change
    assert (
        ContentAddressableCache.make_key("a" * 64, "rvc_applio", "clean", 43, {"a": 1, "b": 2, "nested": {"x": 0.5, "y": True}}, "demo_char")
        != key_a
    )
    assert (
        ContentAddressableCache.make_key("a" * 64, "yingmusic_svc", "clean", 42, {"a": 1, "b": 2, "nested": {"x": 0.5, "y": True}}, "demo_char")
        != key_a
    )
    assert (
        ContentAddressableCache.make_key("a" * 64, "rvc_applio", "belt", 42, {"a": 1, "b": 2, "nested": {"x": 0.5, "y": True}}, "demo_char")
        != key_a
    )
    assert (
        ContentAddressableCache.make_key("a" * 64, "rvc_applio", "clean", 42, {"a": 1, "b": 2, "nested": {"x": 0.5, "y": True}}, "other_char")
        != key_a
    )
    assert (
        ContentAddressableCache.make_key("f" * 64, "rvc_applio", "clean", 42, {"a": 1, "b": 2, "nested": {"x": 0.5, "y": True}}, "demo_char")
        != key_a
    )

    # Miss -> Put -> Hit cycle
    assert cache.has(key_a) is False
    assert cache.get(key_a) is None
    assert cache.get_metadata(key_a) is None

    sr = 44100
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    wave = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    src_wav = tmp_path / "take.wav"
    sf.write(str(src_wav), wave, sr, subtype="PCM_16")
    expected_sha = hashlib.sha256(src_wav.read_bytes()).hexdigest()

    meta = {"engine": "rvc_applio", "seed": 42, "note": "unit_test"}
    artifact = cache.put(key_a, src_wav, metadata=meta)
    assert artifact.sample_rate == 44100
    assert artifact.channels == 1
    assert artifact.duration_ms == 250
    assert artifact.sha256 == expected_sha
    assert artifact.uri.parent == (cache_dir / key_a[:2]).resolve()
    assert artifact.uri.name == f"{key_a}.wav"

    assert cache.has(key_a) is True
    cached_path = cache.get(key_a)
    assert cached_path is not None and cached_path.resolve() == artifact.uri.resolve()
    assert cache.get_metadata(key_a) == meta

    # Invalid keys rejected
    with pytest.raises(ValueError):
        cache.has("../escape")
    with pytest.raises(ValueError):
        cache.get("a")
