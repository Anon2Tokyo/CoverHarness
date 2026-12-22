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
from coverharness.registry import ANALYZERS, CONVERTERS
from coverharness.schema.manifest import LanguageCode, PhraseSegment, SongManifest
from coverharness.separators.roformer_4stem import ensemble_blend_stems
from coverharness.utils.audio import audio_artifact_from_file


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
        "import coverharness.converters.rvc_applio; "
        "import coverharness.converters.yingmusic_svc; "
        "import coverharness.converters.seed_vc; "
        "import coverharness.converters.hybrid_router; "
        "import coverharness.converters.phrase_router; "
        "import coverharness.converters.stitch; "
        "forbidden = ('torch', 'audio_separator', 'qwen_asr', 'silero_vad', 'parselmouth', 'soxr', 'librosa', 'soundfile', 'pedalboard'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'顶层误导入重依赖: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout


def _make_phrase(
    tmp_path: Path,
    phrase_id: str = "p_001",
    core_start_ms: int = 2000,
    core_end_ms: int = 4000,
    pad_left_ms: int = 500,
    pad_right_ms: int = 500,
    lang: LanguageCode = LanguageCode.ZH,
    section_role: str = "sparse_verse",
    f0_p50_hz: float = 280.0,
    f0_p95_hz: float = 360.0,
    sr: int = 44100,
    freq_hz: float = 440.0,
) -> PhraseSegment:
    total_ms = (core_end_ms - core_start_ms) + pad_left_ms + pad_right_ms
    n = int(round((total_ms / 1000.0) * sr))
    t = np.linspace(0.0, total_ms / 1000.0, n, endpoint=False, dtype=np.float32)
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    wav_path = tmp_path / f"{phrase_id}_src.wav"
    sf.write(str(wav_path), wave, sr, subtype="FLOAT")
    return PhraseSegment(
        phrase_id=phrase_id,
        core_start_ms=core_start_ms,
        core_end_ms=core_end_ms,
        pad_left_ms=pad_left_ms,
        pad_right_ms=pad_right_ms,
        lang=lang,
        lyrics="test line",
        section_role=section_role,  # type: ignore[arg-type]
        f0_p50_hz=f0_p50_hz,
        f0_p95_hz=f0_p95_hz,
        energy_rms_db=-15.0,
        source_slice=audio_artifact_from_file(wav_path),
    )


def test_converters_registry_and_exports():
    from coverharness.converters import (
        HybridRouterConverter,
        PhraseRouterConverter,
        RvcApplioConverter,
        RvcV2Converter,
        SeedVcConverter,
        YingMusicSvcConverter,
    )

    expected = {"rvc_applio", "rvc_v2", "yingmusic_svc", "seed_vc", "hybrid_router", "phrase_router"}
    assert expected.issubset(set(CONVERTERS.names()))
    assert issubclass(RvcV2Converter, RvcApplioConverter)
    assert CONVERTERS.get("rvc_applio") is RvcApplioConverter
    assert CONVERTERS.get("rvc_v2") is RvcV2Converter
    assert CONVERTERS.get("yingmusic_svc") is YingMusicSvcConverter
    assert CONVERTERS.get("seed_vc") is SeedVcConverter
    assert CONVERTERS.get("hybrid_router") is HybridRouterConverter
    assert CONVERTERS.get("phrase_router") is PhraseRouterConverter


def test_should_run_soulx_rescue_rules():
    from coverharness.converters.phrase_router import should_run_soulx_rescue

    # 日语硬跳过 SoulX
    assert should_run_soulx_rescue(LanguageCode.JA, 0.50, True) is False
    assert should_run_soulx_rescue("ja", 0.10, True) is False
    assert should_run_soulx_rescue("JA", 0.0, True) is False

    # 中/英/粤语跨性别且 similarity < 0.75 才启用
    assert should_run_soulx_rescue(LanguageCode.ZH, 0.70, True) is True
    assert should_run_soulx_rescue(LanguageCode.EN, 0.65, True) is True
    assert should_run_soulx_rescue(LanguageCode.YUE, 0.74, True) is True
    assert should_run_soulx_rescue(LanguageCode.ZH, 0.75, True) is False
    assert should_run_soulx_rescue(LanguageCode.ZH, 0.80, True) is False
    assert should_run_soulx_rescue(LanguageCode.ZH, 0.50, False) is False
    assert should_run_soulx_rescue(LanguageCode.ZH, None, True) is False


def test_plan_phrase_conversion_routing_rules(tmp_path: Path):
    from coverharness.converters.phrase_router import plan_phrase_conversion

    # 1. rock_high_energy + JA 高音 -> 双模型同池竞选
    p_ja_hi = _make_phrase(tmp_path, "p_ja_hi", lang=LanguageCode.JA, section_role="dense_chorus", f0_p95_hz=480.0)
    plan_ja_hi = plan_phrase_conversion(p_ja_hi, song_style="rock_high_energy")
    assert len(plan_ja_hi) == 2
    assert [item["engine"] for item in plan_ja_hi] == ["yingmusic_svc", "seed_vc"]
    assert all(item["sub_persona"] == "belt" for item in plan_ja_hi)

    # 2. rock_high_energy + ZH 或非高音 JA -> 仅 yingmusic_svc (belt)
    p_zh_hi = _make_phrase(tmp_path, "p_zh_hi", lang=LanguageCode.ZH, section_role="dense_chorus", f0_p95_hz=480.0)
    plan_zh_hi = plan_phrase_conversion(p_zh_hi, song_style="rock_high_energy")
    assert len(plan_zh_hi) == 1 and plan_zh_hi[0]["engine"] == "yingmusic_svc"
    p_ja_lo = _make_phrase(tmp_path, "p_ja_lo", lang=LanguageCode.JA, section_role="sparse_verse", f0_p95_hz=320.0)
    plan_ja_lo = plan_phrase_conversion(p_ja_lo, song_style="rock_high_energy")
    assert len(plan_ja_lo) == 1 and plan_ja_lo[0]["engine"] == "yingmusic_svc"

    # 3. contrast 主歌 -> rvc_applio (clean, fcpe, hop=64)
    p_verse = _make_phrase(tmp_path, "p_verse", lang=LanguageCode.ZH, section_role="sparse_verse", f0_p95_hz=310.0)
    plan_verse = plan_phrase_conversion(p_verse, song_style="contrast")
    assert len(plan_verse) == 1
    assert plan_verse[0]["engine"] == "rvc_applio"
    assert plan_verse[0]["sub_persona"] == "clean"
    assert plan_verse[0]["params"]["f0_method"] == "fcpe"
    assert plan_verse[0]["params"]["hop_length"] == 64

    # 4. contrast 副歌 -> yingmusic_svc (belt)
    p_chorus = _make_phrase(tmp_path, "p_chorus", lang=LanguageCode.ZH, section_role="dense_chorus", f0_p95_hz=390.0)
    plan_chorus = plan_phrase_conversion(p_chorus, song_style="contrast")
    assert len(plan_chorus) == 1
    assert plan_chorus[0]["engine"] == "yingmusic_svc"
    assert plan_chorus[0]["sub_persona"] == "belt"

    # 5. contrast pre_chorus / bridge 根据 f0_p95_hz 分流
    p_bridge_lo = _make_phrase(tmp_path, "p_br_lo", lang=LanguageCode.ZH, section_role="bridge", f0_p95_hz=310.0)
    p_bridge_hi = _make_phrase(tmp_path, "p_br_hi", lang=LanguageCode.ZH, section_role="pre_chorus", f0_p95_hz=390.0)
    assert plan_phrase_conversion(p_bridge_lo, song_style="contrast")[0]["sub_persona"] == "clean"
    assert plan_phrase_conversion(p_bridge_hi, song_style="contrast")[0]["sub_persona"] == "belt"


def test_rvc_applio_batch_klm49_resample_and_fcpe_hop64(tmp_path: Path):
    phrase = _make_phrase(tmp_path, "p_rvc", pad_left_ms=200, pad_right_ms=200)
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe", character="demo_char")
    seen_params = []

    def fake_infer(in_wav: Path, out_wav: Path, _pth: Path, _idx, _pitch: int, params: dict) -> Path:
        seen_params.append(dict(params))
        dur_s = 0.5
        t48 = np.linspace(0.0, dur_s, int(48000 * dur_s), endpoint=False, dtype=np.float32)
        wave48 = (0.2 * np.sin(2.0 * np.pi * 440.0 * t48)).astype(np.float32)
        sf.write(str(out_wav), wave48, 48000, subtype="FLOAT")
        return out_wav

    conv = CONVERTERS.create("rvc_applio")
    takes = conv.convert_phrase_batch(
        ctx=ctx,
        phrase=phrase,
        seeds=[101, 202],
        character_profile={"character": "demo_char"},
        convert_cfg={
            "pitch": 2,
            "params": {"vocoder_variant": "hifigan_klm49_48k", "f0_method": "fcpe"},
        },
        backend="local_4060",
        _infer_fn=fake_infer,
    )
    assert len(takes) == 2
    assert [t.seed for t in takes] == [101, 202]
    assert len({t.cache_key for t in takes}) == 2
    for take, params in zip(takes, seen_params):
        assert params["f0_method"] == "fcpe"
        assert params["hop_length"] == 64
        assert take.engine == "rvc_applio"
        assert take.sub_persona == "clean"
        assert take.artifact.sample_rate == 44100
        assert take.params["resampled_from_sr"] == 48000
        assert sf.info(str(take.artifact.uri)).samplerate == 44100


def test_yingmusic_svc_auto_fallback_to_seed_vc_and_direct_infer(tmp_path: Path, monkeypatch):
    phrase = _make_phrase(tmp_path, "p_ym", section_role="dense_chorus", f0_p95_hz=500.0)
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe", character="new_char")

    fallback_calls = []

    class FakeSeedVc:
        def convert(self, _ctx, _src, out_wav, _prof, cfg, sections=None):
            fallback_calls.append(cfg)
            t = np.linspace(0.0, 0.5, int(44100 * 0.5), endpoint=False, dtype=np.float32)
            sf.write(str(out_wav), 0.2 * np.sin(2.0 * np.pi * 523.25 * t), 44100, subtype="FLOAT")
            return out_wav

    orig_create = CONVERTERS.create

    def fake_create(name: str, *args, **kwargs):
        if name == "seed_vc":
            return FakeSeedVc()
        return orig_create(name, *args, **kwargs)

    monkeypatch.setattr(CONVERTERS, "create", fake_create)

    ym = CONVERTERS.create("yingmusic_svc")
    # 1. 无微调权重且无 _infer_fn -> 自动委托 seed_vc 双参考模式并标记 fallback_engine="seed_vc"
    fb_takes = ym.convert_phrase_batch(
        ctx=ctx,
        phrase=phrase,
        seeds=[7, 11, 13],
        character_profile={"character": "new_char", "models": {}},
        convert_cfg={"pitch": 0, "params": {"diffusion_steps": 30}},
        backend="colab_l4",
    )
    assert len(fb_takes) == 3
    assert len(fallback_calls) == 3
    for take, call_cfg in zip(fb_takes, fallback_calls):
        assert take.engine == "yingmusic_svc"
        assert take.sub_persona == "belt"
        assert take.params["fallback_engine"] == "seed_vc"
        assert take.params["dual_ref_mode"] is True
        assert call_cfg["params"]["auto_ref_routing"] is True
        assert take.artifact.sample_rate == 44100

    # 2. 注入 _infer_fn -> 直接走 yingmusic_svc 推理，不触发 seed_vc 兜底
    fallback_calls.clear()
    direct_seeds = []

    def fake_ym_infer(_in, out_wav, _ckpt, _pitch, params):
        direct_seeds.append(params["seed"])
        t48 = np.linspace(0.0, 0.4, int(48000 * 0.4), endpoint=False, dtype=np.float32)
        sf.write(str(out_wav), 0.25 * np.sin(2.0 * np.pi * 660.0 * t48), 48000, subtype="FLOAT")
        return out_wav

    direct_takes = ym.convert_phrase_batch(
        ctx=ctx,
        phrase=phrase,
        seeds=[1, 2],
        character_profile={"character": "new_char"},
        convert_cfg={"pitch": 1, "params": {}},
        _infer_fn=fake_ym_infer,
    )
    assert len(fallback_calls) == 0
    assert direct_seeds == [1, 2]
    assert all("fallback_engine" not in t.params for t in direct_takes)
    assert all(t.artifact.sample_rate == 44100 for t in direct_takes)


def test_preprocess_source_phrase_skips_soulx_for_ja_and_saves_consonant_env(tmp_path: Path):
    from coverharness.converters.phrase_router import preprocess_source_phrase

    sr = 44100
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    # 含低频 rumble (40Hz) + 中频元音 (440Hz) + 8kHz 清辅音突发
    sig = (0.1 * np.sin(2.0 * np.pi * 40.0 * t) + 0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    s0, s1 = int(0.4 * sr), int(0.55 * sr)
    sig[s0:s1] += 0.15 * np.sin(2.0 * np.pi * 8000.0 * t[s0:s1])
    in_wav = tmp_path / "src_phrase.wav"
    sf.write(str(in_wav), sig, sr, subtype="FLOAT")

    soulx_calls = []

    def fake_soulx(src: Path, dst: Path, lang: str) -> Path:
        soulx_calls.append(lang)
        t24 = np.linspace(0.0, 1.0, 24000, endpoint=False, dtype=np.float32)
        sf.write(str(dst), 0.2 * np.sin(2.0 * np.pi * 440.0 * t24), 24000, subtype="FLOAT")
        return dst

    # 1. 日语：强制跳过 SoulX，保存 6kHz+ 包络 sidecar
    ja_out = tmp_path / "ja_pre.wav"
    ja_info = preprocess_source_phrase(
        in_wav,
        ja_out,
        lang=LanguageCode.JA,
        use_soulx=True,
        formant_shift_ratio=1.08,
        _parselmouth_fn=lambda y, s, _r: (y * 0.98, s),
        _soulx_fn=fake_soulx,
    )
    assert ja_info["soulx_skipped_ja"] is True
    assert ja_info["soulx_applied"] is False
    assert ja_info["formant_applied"] is True
    assert soulx_calls == []
    assert ja_out.is_file() and sf.info(str(ja_out)).samplerate == 44100
    env_path = Path(ja_info["consonant_env_path"])
    assert env_path.is_file()
    data = np.load(str(env_path))
    env = data["envelope"]
    times = data["times_sec"]
    # 0.4~0.55s 区间清辅音包络应显著高于静音/纯中频区
    hi_energy = float(np.mean(env[(times >= 0.42) & (times <= 0.53)]))
    lo_energy = float(np.mean(env[(times >= 0.10) & (times <= 0.30)]))
    assert hi_energy > lo_energy * 5.0

    # 2. 中文：执行 SoulX 并升频对齐回 44.1kHz
    zh_out = tmp_path / "zh_pre.wav"
    zh_info = preprocess_source_phrase(
        in_wav,
        zh_out,
        lang=LanguageCode.ZH,
        use_soulx=True,
        _soulx_fn=fake_soulx,
    )
    assert zh_info["soulx_skipped_ja"] is False
    assert zh_info["soulx_applied"] is True
    assert soulx_calls == ["zh"]
    assert sf.info(str(zh_out)).samplerate == 44100


def test_crop_padded_phrase_and_stitch_cross_engine_ltas(tmp_path: Path, monkeypatch):
    import coverharness.utils.audio as audio_utils
    from coverharness.converters.stitch import crop_padded_phrase, stitch_phrases_with_crossfade

    sr = 44100
    # 1. crop_padded_phrase 精确长度校验 (1D & 2D)
    y1d = np.arange(sr * 5, dtype=np.float32)
    cropped_1d = crop_padded_phrase(y1d, sr=sr, pad_left_ms=1000, pad_right_ms=1000, core_duration_ms=3000)
    assert cropped_1d.shape == (sr * 3,)
    assert float(cropped_1d[0]) == float(sr * 1)
    assert float(cropped_1d[-1]) == float(sr * 4 - 1)

    y2d = np.stack([y1d, y1d], axis=1)
    cropped_2d = crop_padded_phrase(y2d, sr=sr, pad_left_ms=500, pad_right_ms=1500)
    assert cropped_2d.shape == (sr * 3, 2)

    # 2. 同频正弦波带 padding 跨接缝余弦交叉淡化应无 V-dip 凹坑
    p1 = _make_phrase(tmp_path, "sp_1", core_start_ms=0, core_end_ms=2000, pad_left_ms=0, pad_right_ms=400)
    p2 = _make_phrase(tmp_path, "sp_2", core_start_ms=2000, core_end_ms=4000, pad_left_ms=400, pad_right_ms=0)
    t_full = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    full_sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_full)).astype(np.float32)
    w1 = tmp_path / "w1.wav"
    w2 = tmp_path / "w2.wav"
    sf.write(str(w1), full_sine[: int(2.4 * sr)], sr, subtype="FLOAT")
    sf.write(str(w2), full_sine[int(1.6 * sr) :], sr, subtype="FLOAT")

    out_same = stitch_phrases_with_crossfade(
        [w1, w2], [p1, p2], tmp_path / "stitched_same.wav", sr=sr, crossfade_ms=60.0, engines=["rvc_applio", "rvc_applio"]
    )
    ys, srs = sf.read(str(out_same), dtype="float32")
    assert srs == sr and ys.shape == (sr * 4,)
    assert float(np.max(np.abs(ys - full_sine))) < 1e-4

    # 3. 跨引擎拼接必须触发 LTAS 对齐
    ltas_calls = []
    orig_ltas = audio_utils.apply_ltas_match

    def spy_ltas(target_y, ref_y, sr=44100, **kwargs):
        ltas_calls.append((len(target_y), len(ref_y), sr))
        return orig_ltas(target_y, ref_y, sr=sr, **kwargs)

    monkeypatch.setattr(audio_utils, "apply_ltas_match", spy_ltas)

    out_cross = stitch_phrases_with_crossfade(
        [w1, w2],
        [p1, p2],
        tmp_path / "stitched_cross.wav",
        sr=sr,
        crossfade_ms=60.0,
        engines=["rvc_applio", "yingmusic_svc"],
        apply_ltas_between_engines=True,
    )
    assert out_cross.is_file()
    assert len(ltas_calls) >= 1
    assert sf.info(str(out_cross)).subtype == "FLOAT"
