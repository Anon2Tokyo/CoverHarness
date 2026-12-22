"""CPU-only unit tests for v2.0 separators, acoustic profiler manifest builder, and lyric aligner."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import coverharness  # noqa: F401 - triggers built-in plugin registration
from coverharness.analyzers import build_song_manifest_from_profile
from coverharness.analyzers.lyric_aligner import (
    align_with_qwen3,
    detect_vad_energy_valleys,
    slice_phrases_to_segments,
    validate_alignment_boundaries,
)
from coverharness.interfaces import JobContext
from coverharness.registry import ANALYZERS
from coverharness.schema.manifest import LanguageCode, SongManifest
from coverharness.separators.roformer_4stem import ensemble_blend_stems


def test_ensemble_blend_stems_exact_weights_and_sr_align(tmp_path: Path):
    sr = 44100
    dur = 1.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    s1 = (0.4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    s2 = (0.3 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    p1 = tmp_path / "stem_a.wav"
    p2 = tmp_path / "stem_b.wav"
    sf.write(str(p1), np.stack([s1, s1], axis=1), sr, subtype="FLOAT")
    sf.write(str(p2), np.stack([s2, s2], axis=1), sr, subtype="FLOAT")

    out_wav = tmp_path / "blended.wav"
    result = ensemble_blend_stems([p1, p2], weights=[0.7, 0.3], out_wav=out_wav)
    assert result == out_wav and out_wav.is_file()

    info = sf.info(str(out_wav))
    assert info.samplerate == sr
    assert info.subtype == "FLOAT"

    y_out, _ = sf.read(str(out_wav), dtype="float32")
    expected = np.stack([0.7 * s1 + 0.3 * s2, 0.7 * s1 + 0.3 * s2], axis=1).astype(np.float32)
    max_err = float(np.max(np.abs(y_out - expected)))
    assert max_err < 1e-5, f"加权融合误差过大: {max_err}"

    # 权重归一化 + 1D/2D 混合 + 采样率自动对齐 (48kHz -> 44.1kHz)
    t48 = np.linspace(0.0, dur, int(48000 * dur), endpoint=False, dtype=np.float32)
    s3_48k = (0.2 * np.sin(2.0 * np.pi * 440.0 * t48)).astype(np.float32)
    p3 = tmp_path / "stem_c_48k.wav"
    sf.write(str(p3), s3_48k, 48000, subtype="FLOAT")

    out_mixed = ensemble_blend_stems([p1, p3], weights=[3.0, 1.0], out_wav=tmp_path / "blended_sr.wav")
    ym, srm = sf.read(str(out_mixed), dtype="float32")
    assert srm == sr
    assert ym.ndim == 2 and ym.shape[1] == 2
    assert ym.shape[0] > int(0.99 * sr)


def test_build_song_manifest_from_profile(tmp_path: Path):
    sr = 44100
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([tone, tone], axis=1)

    sf.write(str(tmp_path / "clean_vocals.wav"), stereo, sr, subtype="FLOAT")
    sf.write(str(tmp_path / "backing_vocals.wav"), stereo * 0.2, sr, subtype="FLOAT")
    sf.write(str(tmp_path / "instrumental_base.wav"), stereo * 0.5, sr, subtype="FLOAT")

    phrases = slice_phrases_to_segments(
        wav_path=tmp_path / "clean_vocals.wav",
        job_dir=tmp_path,
        raw_spans=[(200, 2800, "hello")],
        lang=LanguageCode.EN,
        pad_left_ms=200,
        pad_right_ms=200,
    )
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe", character="demo_char")
    profile = {"pitch_profile": {"recommended_vocal_pitch": 4}}

    manifest = build_song_manifest_from_profile(
        ctx=ctx,
        profile=profile,
        phrases=phrases,
        character_id="demo_char",
        job_id="job_test_001",
    )
    assert isinstance(manifest, SongManifest)
    assert manifest.schema_version == "2.0"
    assert manifest.job_id == "job_test_001"
    assert manifest.character_id == "demo_char"
    assert manifest.global_pitch_shift_semitones == 4
    assert {"lead_dry", "harmony_dry", "instrumental"}.issubset(set(manifest.stems.keys()))
    assert len(manifest.phrases) == 1
    assert manifest.phrases[0].phrase_id == "p_001"
    assert manifest.stems["lead_dry"].sample_rate == sr
    assert len(manifest.stems["lead_dry"].sha256) == 64


def test_lyric_aligner_registered_and_bad_boundary_fallback(tmp_path: Path):
    assert "lyric_aligner" in ANALYZERS.names()

    sr = 44100
    dur = 8.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    # 两句清晰分句：0.5~3.5s (330Hz) 和 4.1~7.1s (440Hz)，中间 0.6s 静音谷
    a0, a1 = int(0.5 * sr), int(3.5 * sr)
    b0, b1 = int(4.1 * sr), int(7.1 * sr)
    y[a0:a1] = 0.28 * np.sin(2.0 * np.pi * 330.0 * t[a0:a1])
    y[b0:b1] = 0.28 * np.sin(2.0 * np.pi * 440.0 * t[b0:b1])

    wav_path = tmp_path / "clean_vocals.wav"
    sf.write(str(wav_path), y, sr, subtype="FLOAT")

    # 1. 非法时间戳防呆检查
    assert validate_alignment_boundaries(y, sr, []) is False
    assert validate_alignment_boundaries(y, sr, [(2000, 1500, "bad")]) is False
    assert validate_alignment_boundaries(y, sr, [(500, 3000, "a"), (2500, 6000, "b")]) is False
    assert validate_alignment_boundaries(y, sr, [(500, 9500, "overflow")]) is False
    # 2. 切点正好落在 2000ms 高能量元音中间 -> 必须返回 False
    bad_segments = [(500, 2000, "first"), (2000, 7100, "second")]
    assert validate_alignment_boundaries(y, sr, bad_segments) is False
    # 3. 切点落在 3800ms 安静谷中点 -> 必须返回 True
    good_segments = [(200, 3800, "first"), (3800, 7400, "second")]
    assert validate_alignment_boundaries(y, sr, good_segments) is True

    # 4. Mock _aligner_fn 注入高能元音中间切点 -> analyze 必须 fallback_used=True 并退回 VAD 谷值
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    report_fb = ANALYZERS.create("lyric_aligner").analyze(
        ctx,
        params={
            "lyrics": "line one\nline two",
            "lang": "en",
            "_aligner_fn": lambda _wav, _text, _lang: bad_segments,
        },
    )
    info_fb = report_fb["lyric_alignment"]
    assert info_fb["fallback_used"] is True
    assert info_fb["alignment_source"] == "vad_energy_valley"
    assert info_fb["phrase_count"] == 2

    # 5. Mock _aligner_fn 注入合法安静谷切点 -> 不触发 fallback
    direct = align_with_qwen3(wav_path, "a\nb", lang="en", _aligner_fn=lambda _w, _l, _lg: good_segments)
    assert direct == good_segments
    report_ok = ANALYZERS.create("lyric_aligner").analyze(
        ctx,
        params={
            "lyrics": "line one\nline two",
            "lang": "en",
            "_aligner_fn": lambda _wav, _text, _lang: good_segments,
        },
    )
    info_ok = report_ok["lyric_alignment"]
    assert info_ok["fallback_used"] is False
    assert info_ok["alignment_source"] == "qwen3_forced_aligner"
    assert info_ok["phrase_count"] == 2


def test_lyric_aligner_keeps_18s_continuous_run_intact():
    sr = 22050
    dur = 18.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # 18 秒无换气连续正弦波连唱
    y = (0.25 * np.sin(2.0 * np.pi * 392.0 * t)).astype(np.float32)

    spans = detect_vad_energy_valleys(
        y,
        sr,
        min_phrase_sec=2.0,
        max_phrase_sec=25.0,
        target_phrase_sec=12.0,
    )
    assert len(spans) == 1, f"18s 连续连唱严禁在高能量元音中间强切，实测切出 {len(spans)} 段: {spans}"
    s_ms, e_ms = spans[0]
    assert e_ms - s_ms >= 17900


def test_lyric_aligner_two_phrases_silence_valley_zero_crossing_and_padding(tmp_path: Path):
    sr = 44100
    dur = 13.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)

    # 两句各带 >= 2.0s 的前后上下文空间，以便验证完整的 pad_left_ms=2000 / pad_right_ms=2000
    f1_hz, f2_hz = 330.0, 523.25
    # 句 1: 2.2s ~ 5.2s (3.0s)
    s1, e1 = int(2.2 * sr), int(5.2 * sr)
    y[s1:e1] = 0.25 * np.sin(2.0 * np.pi * f1_hz * t[s1:e1])
    # 静音谷: 5.2s ~ 5.8s (0.6s)
    # 句 2: 5.8s ~ 8.8s (3.0s)
    s2, e2 = int(5.8 * sr), int(8.8 * sr)
    y[s2:e2] = 0.25 * np.sin(2.0 * np.pi * f2_hz * t[s2:e2])

    wav_path = tmp_path / "clean_vocals.wav"
    sf.write(str(wav_path), y, sr, subtype="FLOAT")

    valleys = detect_vad_energy_valleys(y, sr, min_phrase_sec=2.0, max_phrase_sec=25.0)
    assert len(valleys) == 2, f"应准确切分为 2 句，实测: {valleys}"

    sections = [
        {"type": "sparse", "start_sec": 0.0, "end_sec": 5.5},
        {"type": "dense", "start_sec": 5.5, "end_sec": 13.0},
    ]
    raw_spans = [(valleys[0][0], valleys[0][1], "第一句"), (valleys[1][0], valleys[1][1], "第二句")]
    segments = slice_phrases_to_segments(
        wav_path=wav_path,
        job_dir=tmp_path,
        raw_spans=raw_spans,
        lang=LanguageCode.ZH,
        pad_left_ms=2000,
        pad_right_ms=2000,
        sections=sections,
    )
    assert len(segments) == 2
    p1, p2 = segments
    assert p1.phrase_id == "p_001" and p2.phrase_id == "p_002"
    assert p1.section_role == "sparse_verse"
    assert p2.section_role == "dense_chorus"

    # 边界应落在静音谷 (5.2s ~ 5.8s) 内且过零点幅值极低
    assert 5200 <= p1.core_end_ms <= 5800
    assert 5200 <= p2.core_start_ms <= 5800
    for seg in segments:
        start_sample = int(round((seg.core_start_ms / 1000.0) * sr))
        end_sample = int(round((seg.core_end_ms / 1000.0) * sr))
        assert abs(float(y[min(start_sample, n - 1)])) < 1e-4
        assert abs(float(y[min(end_sample, n - 1)])) < 1e-4

        assert seg.pad_left_ms == 2000
        assert seg.pad_right_ms == 2000
        assert seg.source_slice.uri.is_file()
        assert seg.source_slice.sample_rate == 44100
        slice_info = sf.info(str(seg.source_slice.uri))
        assert slice_info.samplerate == 44100
        assert slice_info.subtype == "FLOAT"
        expected_dur_ms = (seg.core_end_ms - seg.core_start_ms) + seg.pad_left_ms + seg.pad_right_ms
        assert abs(seg.source_slice.duration_ms - expected_dur_ms) <= 5
        assert math.isfinite(seg.energy_rms_db) and seg.energy_rms_db > -40.0

    # F0 中位数应准确命中合成频率（误差 < 10 Hz）
    assert abs(p1.f0_p50_hz - f1_hz) < 10.0, f"p1 F0 偏差过大: {p1.f0_p50_hz} vs {f1_hz}"
    assert abs(p2.f0_p50_hz - f2_hz) < 10.0, f"p2 F0 偏差过大: {p2.f0_p50_hz} vs {f2_hz}"


def test_lazy_imports_no_heavy_deps_at_module_load():
    code = (
        "import sys; "
        "import coverharness.analyzers.lyric_aligner; "
        "import coverharness.separators.roformer_4stem; "
        "forbidden = ('torch', 'audio_separator', 'qwen_asr', 'silero_vad'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'顶层误导入重依赖: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout
