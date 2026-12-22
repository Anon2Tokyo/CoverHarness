"""Pure-CPU tests for CoverHarness v2.0 DSP nodes (task7) and Stage 0 auto-trainer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import coverharness  # noqa: F401 - triggers built-in plugin registration
import coverharness.dsp as dsp_pkg
from coverharness.core.trainer import (
    detect_loss_instability,
    select_best_epoch,
    train_belt_model,
    train_clean_model,
    wash_character_dataset,
)
from coverharness.interfaces import JobContext
from coverharness.registry import DSP_NODES
from coverharness.schema.manifest import AuditScoreCard
from coverharness.utils.audio import resolve_ffmpeg

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sine_wave(freq: float, dur_s: float = 2.0, sr: int = 44100, amp: float = 0.25) -> np.ndarray:
    t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_dsp_v2_registration_and_exports():
    assert {"hetero_double_track", "vst3_plugin_chain", "source_vocal_preprocess"}.issubset(set(DSP_NODES.names()))
    assert {"HeteroDoubleTrackNode", "Vst3PluginChainNode", "SourceVocalPreprocessNode"}.issubset(set(dsp_pkg.__all__))


def test_mix_nodes_decoupled_from_legacy_env():
    mix_src = (REPO_ROOT / "src" / "coverharness" / "dsp" / "mix_nodes.py").read_text(encoding="utf-8")
    assert "from ..env" not in mix_src
    assert "get_config" in mix_src
    assert "free_cuda_cache" in mix_src


def test_hetero_double_track_width_mono_compat_and_dry_ref(tmp_path: Path):
    sr = 44100
    lead = _sine_wave(440.0, dur_s=2.0, sr=sr, amp=0.3)
    top2 = _sine_wave(440.0, dur_s=2.0, sr=sr, amp=0.3) + 0.08 * _sine_wave(880.0, dur_s=2.0, sr=sr, amp=1.0)
    lead_wav = tmp_path / "lead.wav"
    top2_wav = tmp_path / "top2.wav"
    sf.write(str(lead_wav), lead, sr, subtype="FLOAT")
    sf.write(str(top2_wav), top2, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    node = DSP_NODES.create("hetero_double_track")

    # 1. Self-fallback (no double_track_wav)
    res_self = node.process(ctx, {"vocal_wav": lead_wav, "_step_idx": 1}, {"delay_ms": 12.0, "detune_cents": 4.0, "gain_db": -14.0})
    assert Path(res_self["dry_vocal_wav"]) == lead_wav
    y_self, out_sr = sf.read(str(res_self["vocal_wav"]), dtype="float32")
    assert out_sr == sr and y_self.shape == (len(lead), 2)
    side_self = 0.5 * (y_self[:, 0] - y_self[:, 1])
    assert float(np.sqrt(np.mean(side_self ** 2))) > 0.008

    # 2. Heterogeneous Top-2 source
    res_het = node.process(
        ctx,
        {"vocal_wav": lead_wav, "double_track_wav": top2_wav, "_step_idx": 2},
        {"delay_ms": 12.0, "detune_cents": 4.0, "gain_db": -14.0},
    )
    assert Path(res_het["dry_vocal_wav"]) == lead_wav
    y_het, _ = sf.read(str(res_het["vocal_wav"]), dtype="float32")
    side_het = 0.5 * (y_het[:, 0] - y_het[:, 1])
    mono_het = 0.5 * (y_het[:, 0] + y_het[:, 1])
    lead_rms = float(np.sqrt(np.mean(lead ** 2)))
    mono_rms = float(np.sqrt(np.mean(mono_het ** 2)))
    assert float(np.sqrt(np.mean(side_het ** 2))) > 0.01
    assert 0.80 * lead_rms <= mono_rms <= 1.25 * lead_rms


def test_vst3_plugin_chain_skip_and_mock_loader(tmp_path: Path):
    sr = 44100
    hot = _sine_wave(440.0, dur_s=1.0, sr=sr, amp=0.9)
    in_wav = tmp_path / "hot.wav"
    sf.write(str(in_wav), np.stack([hot, hot], axis=1), sr, subtype="FLOAT")
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    node = DSP_NODES.create("vst3_plugin_chain")

    # 1. Empty plugin_paths -> graceful skip
    res_empty = node.process(ctx, {"vocal_wav": in_wav, "_step_idx": 1}, {"plugin_paths": []})
    assert res_empty["vst3_skipped"] is True
    assert Path(res_empty["dry_vocal_wav"]) == in_wav
    assert Path(res_empty["vocal_wav"]).is_file()
    assert res_empty["vst3_warnings"]

    # 2. Missing plugin path -> graceful skip
    missing_p = str(tmp_path / "nonexistent_eq.vst3")
    res_missing = node.process(ctx, {"vocal_wav": in_wav, "_step_idx": 2}, {"plugin_paths": [missing_p]})
    assert res_missing["vst3_skipped"] is True
    assert Path(res_missing["dry_vocal_wav"]) == in_wav
    assert any("nonexistent_eq.vst3" in w for w in res_missing["vst3_warnings"])

    # 3. Mock loader chaining + float32 headroom preservation (> 0 dBFS)
    call_order = []

    class _FakeGainPlugin:
        def __init__(self, name: str) -> None:
            self.name = name
            self.gain = 1.0

        def __call__(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
            assert audio.shape[0] == 2 and sample_rate == sr
            call_order.append((self.name, self.gain))
            return audio * self.gain

    res_mock = node.process(
        ctx,
        {"vocal_wav": in_wav, "_step_idx": 3},
        {
            "plugin_paths": ["gain_a.vst3", "gain_b.vst3"],
            "plugin_params": {"gain_a.vst3": {"gain": 1.5}, "gain_b.vst3": {"gain": 1.2}},
            "_plugin_loader": _FakeGainPlugin,
        },
    )
    assert res_mock["vst3_skipped"] is False
    assert call_order == [("gain_a.vst3", 1.5), ("gain_b.vst3", 1.2)]
    assert Path(res_mock["dry_vocal_wav"]) == in_wav
    y_out, _ = sf.read(str(res_mock["vocal_wav"]), dtype="float32")
    assert float(np.max(np.abs(y_out))) > 1.5  # 0.9 * 1.5 * 1.2 = 1.62 unclipped float32!


def test_source_vocal_preprocess_hpf_parselmouth_and_envelope(tmp_path: Path):
    sr_in = 48000
    dur = 1.6
    t = np.linspace(0.0, dur, int(sr_in * dur), endpoint=False, dtype=np.float32)
    rumble = 0.25 * np.sin(2.0 * np.pi * 40.0 * t)
    voice = 0.20 * np.sin(2.0 * np.pi * 440.0 * t)
    burst = np.zeros_like(t)
    burst[int(0.9 * sr_in) : int(1.3 * sr_in)] = 0.18 * np.sin(2.0 * np.pi * 7500.0 * t[int(0.9 * sr_in) : int(1.3 * sr_in)])
    in_wav = tmp_path / "src_48k.wav"
    sf.write(str(in_wav), (rumble + voice + burst).astype(np.float32), sr_in, subtype="FLOAT")

    called = {"count": 0, "ratio": None}

    def _mock_parselmouth(audio: np.ndarray, sr: int, ratio: float) -> np.ndarray:
        called["count"] += 1
        called["ratio"] = ratio
        return audio

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    node = DSP_NODES.create("source_vocal_preprocess")
    res = node.process(
        ctx,
        {"vocal_wav": in_wav, "_step_idx": 1},
        {"hpf_hz": 80.0, "formant_shift_ratio": 1.08, "consonant_hp_hz": 6000.0, "_parselmouth_fn": _mock_parselmouth},
    )

    assert called == {"count": 1, "ratio": 1.08}
    out_wav = Path(res["vocal_wav"])
    y_out, out_sr = sf.read(str(out_wav), dtype="float32")
    assert out_sr == 44100

    # Verify 40Hz rumble attenuated strongly while 440Hz preserved
    freqs = np.fft.rfftfreq(len(y_out), d=1.0 / out_sr)
    spec = np.abs(np.fft.rfft(y_out))
    e_40 = float(np.max(spec[(freqs >= 35.0) & (freqs <= 45.0)]))
    e_440 = float(np.max(spec[(freqs >= 435.0) & (freqs <= 445.0)]))
    assert e_40 < e_440 * 0.15

    # Verify consonant envelope sidecar exists and peaks in 6kHz+ burst window
    env_path = Path(res["consonant_envelope_path"])
    assert env_path.name == "consonant_envelope_6k.npz" and env_path.is_file()
    data = np.load(str(env_path))
    env_rms = data["envelope_rms"]
    times = data["times_sec"]
    assert float(np.mean(env_rms[(times >= 0.95) & (times <= 1.25)])) > float(np.mean(env_rms[(times >= 0.2) & (times <= 0.6)])) * 5.0


def test_two_pass_loudnorm_lossless_master_48k24(tmp_path: Path):
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    sr = 44100
    wave = _sine_wave(440.0, dur_s=3.0, sr=sr, amp=0.25)
    pre_wav = tmp_path / "pre_master.wav"
    sf.write(str(pre_wav), np.stack([wave, wave], axis=1), sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    node = DSP_NODES.create("two_pass_loudnorm")

    out_mp3_48 = tmp_path / "master_48k24.mp3"
    res_48 = node.process(
        ctx,
        {"pre_master_wav": pre_wav, "output_mp3": out_mp3_48},
        {"target_lufs": -14.0, "target_tp": -1.0, "export_flac": True, "lossless_master_48k24": True},
    )
    flac_48 = Path(res_48["output_flac"])
    assert flac_48.is_file()
    info_48 = sf.info(str(flac_48))
    assert info_48.samplerate == 48000
    assert info_48.subtype == "PCM_24"

    # Default compatibility remains 44100 Hz
    out_mp3_44 = tmp_path / "master_default.mp3"
    res_44 = node.process(
        ctx,
        {"pre_master_wav": pre_wav, "output_mp3": out_mp3_44},
        {"target_lufs": -14.0, "target_tp": -1.0, "export_flac": True},
    )
    info_44 = sf.info(str(res_44["output_flac"]))
    assert info_44.samplerate == 44100


def test_wash_character_dataset(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "washed"
    raw_dir.mkdir()
    sr = 48000
    rng = np.random.default_rng(7)

    # 1. Clean clip with short silence padding (good noise floor)
    clean = np.zeros(int(sr * 2.4), dtype=np.float32)
    clean[int(sr * 0.4) : int(sr * 2.0)] = _sine_wave(330.0, dur_s=1.6, sr=sr, amp=0.25)
    sf.write(str(raw_dir / "clean_01.wav"), clean, sr, subtype="FLOAT")

    # 2. Too short
    sf.write(str(raw_dir / "short_01.wav"), _sine_wave(330.0, dur_s=0.6, sr=sr, amp=0.25), sr, subtype="FLOAT")

    # 3. Full silence
    sf.write(str(raw_dir / "silence_01.wav"), np.zeros(int(sr * 2.0), dtype=np.float32), sr, subtype="FLOAT")

    # 4. Clipping
    clipped = clean.copy()
    clipped[int(sr * 0.8) : int(sr * 0.85)] = 1.0
    sf.write(str(raw_dir / "clip_01.wav"), clipped, sr, subtype="FLOAT")

    # 5. High noise floor
    noisy = clean + 0.08 * rng.standard_normal(len(clean)).astype(np.float32)
    sf.write(str(raw_dir / "noisy_01.wav"), noisy, sr, subtype="FLOAT")

    report = wash_character_dataset(raw_dir, out_dir, target_sr=44100, min_dur_sec=1.5)
    kept_names = [Path(x["output_file"]).name for x in report["kept"]]
    assert kept_names == ["clean_01.wav"]
    assert len(report["rejected"]) == 4

    reasons = {Path(x["file"]).name: x["reason"] for x in report["rejected"]}
    assert reasons["short_01.wav"].startswith("too_short")
    assert reasons["silence_01.wav"].startswith("silence")
    assert reasons["clip_01.wav"].startswith("clipping")
    assert reasons["noisy_01.wav"].startswith("high_noise_floor")

    info = sf.info(str(out_dir / "clean_01.wav"))
    assert info.samplerate == 44100
    manifest_data = json.loads(Path(report["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_data["kept_count"] == 1 and manifest_data["rejected_count"] == 4


def test_detect_loss_instability_and_train_clean_model_fallback(tmp_path: Path):
    assert detect_loss_instability([2.0, 1.8, 1.5, 1.3])[0] is False
    assert detect_loss_instability([1.2, float("nan")])[0] is True
    assert detect_loss_instability([1.2, float("inf")])[0] is True
    assert detect_loss_instability([1.2, 150.0])[0] is True
    assert detect_loss_instability([1.0, 1.0, 15.0])[0] is True

    calls = []

    def _mock_train_nan(spec: dict) -> dict:
        calls.append(spec)
        if spec["variant"] == "refinegan_klm50_44k":
            return {"loss_history": [1.2, float("nan")], "checkpoint_path": str(tmp_path / "bad.pth")}
        return {"loss_history": [1.5, 1.1, 0.8], "checkpoint_path": str(tmp_path / "klm49.pth"), "sample_rate": 48000}

    res = train_clean_model("soyo", tmp_path, tmp_path / "out", _train_fn=_mock_train_nan)
    assert res["fallback_triggered"] is True
    assert res["selected_variant"] == "hifigan_klm49_48k"
    assert res["sample_rate"] == 48000
    assert len(res["attempts"]) == 2
    assert calls[0]["variant"] == "refinegan_klm50_44k" and calls[0]["precision"] == "bf16" and calls[0]["grad_clip"] == 1.0
    assert calls[1]["variant"] == "hifigan_klm49_48k" and calls[1]["sample_rate"] == 48000

    # Happy path: no fallback
    res_ok = train_clean_model(
        "soyo",
        tmp_path,
        tmp_path / "out_ok",
        _train_fn=lambda spec: {"loss_history": [1.4, 1.0, 0.7], "checkpoint_path": str(tmp_path / "klm50.pth")},
    )
    assert res_ok["fallback_triggered"] is False
    assert res_ok["selected_variant"] == "refinegan_klm50_44k"
    assert len(res_ok["attempts"]) == 1


def test_train_belt_model_strict_filtering_and_fallback(tmp_path: Path):
    sr = 44100
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    ds = tmp_path / "belt_ds"
    ds.mkdir()

    # High-tension belt clip: strong 2nd harmonic (H1-H2 < 0 dB) and loud RMS
    belt_wave = (0.28 * np.sin(2.0 * np.pi * 330.0 * t) + 0.36 * np.sin(2.0 * np.pi * 660.0 * t) + 0.14 * np.sin(2.0 * np.pi * 990.0 * t)).astype(np.float32)
    sf.write(str(ds / "belt_high.wav"), belt_wave, sr, subtype="FLOAT")

    # Soft breathy clip: dominant fundamental, weak 2nd harmonic (H1-H2 >> 2 dB)
    soft_wave = (0.25 * np.sin(2.0 * np.pi * 330.0 * t) + 0.02 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    sf.write(str(ds / "soft_breathy.wav"), soft_wave, sr, subtype="FLOAT")

    # Quiet clip
    quiet_wave = (0.02 * np.sin(2.0 * np.pi * 330.0 * t) + 0.03 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    sf.write(str(ds / "quiet_clip.wav"), quiet_wave, sr, subtype="FLOAT")

    seen = {}

    def _mock_belt_train(spec: dict) -> dict:
        seen.update(spec)
        return {"status": "completed", "checkpoint_path": str(tmp_path / "belt.pth")}

    res = train_belt_model("soyo", ds, tmp_path / "out_belt", min_tension_clips=1, _train_fn=_mock_belt_train)
    assert res["status"] == "completed"
    selected_names = [Path(x["file"]).name for x in res["selected_clips"]]
    rejected_names = [Path(x["file"]).name for x in res["rejected_low_tension"]]
    assert selected_names == ["belt_high.wav"]
    assert set(rejected_names) == {"soft_breathy.wav", "quiet_clip.wav"}
    assert [Path(p).name for p in seen["selected_clips"]] == ["belt_high.wav"]

    # Fallback when insufficient high-tension clips
    only_soft = tmp_path / "only_soft"
    only_soft.mkdir()
    sf.write(str(only_soft / "soft.wav"), soft_wave, sr, subtype="FLOAT")
    res_fb = train_belt_model("soyo", only_soft, tmp_path / "out_fb", min_tension_clips=1)
    assert res_fb["status"] == "fallback_seedvc_dual_ref"
    assert res_fb["selected_clips"] == []


def test_select_best_epoch(tmp_path: Path):
    ckpts = {
        150: tmp_path / "e150.pth",
        200: tmp_path / "e200.pth",
        250: tmp_path / "e250.pth",
        300: tmp_path / "e300.pth",
    }
    cards = {
        "e150.pth": AuditScoreCard(
            speaker_similarity=0.78, f0_rmse_cents=25.0, octave_jump_spans=0,
            roughness_bad_spans=1, sibilance_crest_db=-6.0, silence_leak_rms_db=-60.0, passed=True,
        ),
        "e200.pth": AuditScoreCard(
            speaker_similarity=0.88, f0_rmse_cents=12.0, octave_jump_spans=0,
            roughness_bad_spans=0, sibilance_crest_db=-6.0, silence_leak_rms_db=-60.0, passed=True,
        ),
        "e250.pth": AuditScoreCard(
            speaker_similarity=0.84, f0_rmse_cents=18.0, octave_jump_spans=0,
            roughness_bad_spans=0, sibilance_crest_db=-6.0, silence_leak_rms_db=-60.0, passed=True,
        ),
        "e300.pth": AuditScoreCard(
            speaker_similarity=0.89, f0_rmse_cents=22.0, octave_jump_spans=1,
            roughness_bad_spans=2, sibilance_crest_db=-6.0, silence_leak_rms_db=-60.0, passed=False,
        ),
    }

    res = select_best_epoch(
        ckpts,
        tmp_path / "test.wav",
        {"character": "soyo"},
        _eval_fn=lambda ckpt, _wav, _prof: cards[ckpt.name],
    )
    assert res["best_epoch"] == 200
    assert Path(res["best_checkpoint"]).name == "e200.pth"
    assert len(res["leaderboard"]) == 4
    assert res["leaderboard"][0]["epoch"] == 200


def test_build_colab_a100_trainer_fn_parses_result_and_stops(tmp_path: Path):
    from coverharness.core.trainer import build_colab_a100_trainer_fn

    captured = {}

    class _FakeWorker:
        def submit(self, job_spec: dict) -> dict:
            captured.update(job_spec)
            return {
                "ok": True,
                "stdout": 'log line\nCH_TRAIN_RESULT:{"status":"completed","loss_history":[1.5,1.1],"sample_rate":48000}\n',
            }

    script = tmp_path / "colab_train.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    fn = build_colab_a100_trainer_fn(script, _worker=_FakeWorker())
    out = fn({"character_id": "nina", "variant": "hifigan_klm49_48k", "sample_rate": 48000})
    assert out["status"] == "completed"
    assert out["loss_history"] == [1.5, 1.1]
    assert captured["gpu_type"] == "A100"
    assert captured["mount_drive"] is True
    assert captured["exec_file"] == str(script)


def test_no_heavy_top_level_imports():
    code = (
        "import sys; "
        "import coverharness.dsp.vocal_nodes; "
        "import coverharness.dsp.mix_nodes; "
        "import coverharness.core.trainer; "
        "heavy = ['torch', 'pedalboard', 'parselmouth', 'soxr', 'librosa', 'audio_separator']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Heavy modules imported at top level: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
