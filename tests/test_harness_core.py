"""CPU-only unit tests for CoverHarness registries, recipes, DSP nodes, and auditors."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

import coverharness  # noqa: F401 - triggers built-in plugin registration
from coverharness.interfaces import JobContext
from coverharness.schema.recipe import build_recipe_template, validate_convert_recipe, validate_mix_recipe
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


def test_p0_float32_headroom_and_convolution_reverb_ducking(tmp_path: Path):
    sr = 44100
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    env = np.zeros_like(t)
    env[int(0.3 * sr) : int(1.3 * sr)] = 1.25  # 超过 0dBFS 测试 32-bit float 无硬削波
    hot = np.stack([env * np.sin(2 * np.pi * 440.0 * t), env * np.sin(2 * np.pi * 440.0 * t)], axis=1).astype(np.float32)
    hot_wav = tmp_path / "clean_vocals.wav"
    sf.write(str(hot_wav), hot, sr, subtype="FLOAT")

    # 写入模拟 song_profile.json 以测试 BPM 自动对齐
    (tmp_path / "song_profile.json").write_text(
        json.dumps({"tempo_profile": {"measured": True, "tempo_bpm": 120.0, "pre_delay_1_32_ms": 62.5, "delay_1_8_ms": 250.0}}),
        encoding="utf-8",
    )
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")

    gate_out = DSP_NODES.create("source_soft_gate").process(
        ctx,
        {"vocal_wav": hot_wav, "_step_idx": 1},
        {"open_threshold": 0.01, "close_threshold": 0.005, "pre_hold_ms": 20, "post_hold_ms": 50, "fade_ms": 15},
    )
    y_gate, _ = sf.read(str(gate_out["vocal_wav"]), dtype="float32")
    assert float(np.max(np.abs(y_gate))) > 1.05, "32-bit float 中间态不应被硬削波到 0.99"

    rev_noduck = DSP_NODES.create("studio_reverb_send").process(
        ctx,
        {"vocal_wav": hot_wav, "_step_idx": 2},
        {"engine": "convolution", "ir_preset": "vocal_plate", "wet_level": 0.35, "pre_delay_ms": "auto_bpm_1_32", "duck_enabled": False},
    )
    rev_duck = DSP_NODES.create("studio_reverb_send").process(
        ctx,
        {"vocal_wav": hot_wav, "_step_idx": 3},
        {"engine": "convolution", "ir_preset": "vocal_plate", "wet_level": 0.35, "pre_delay_ms": "auto_bpm_1_32", "duck_enabled": True, "duck_depth_db": 4.0},
    )
    y_nd, _ = sf.read(str(rev_noduck["vocal_wav"]), dtype="float32")
    y_dk, _ = sf.read(str(rev_duck["vocal_wav"]), dtype="float32")
    # 发声段内，duck 版本的湿声叠加量应低于非 duck 版本
    wet_nd_active = float(np.sqrt(np.mean((y_nd[int(0.5 * sr) : int(1.1 * sr)] - hot[int(0.5 * sr) : int(1.1 * sr)]) ** 2)))
    wet_dk_active = float(np.sqrt(np.mean((y_dk[int(0.5 * sr) : int(1.1 * sr)] - hot[int(0.5 * sr) : int(1.1 * sr)]) ** 2)))
    assert wet_dk_active < wet_nd_active * 0.85

    dly = DSP_NODES.create("stereo_delay_send").process(
        ctx,
        {"vocal_wav": hot_wav, "_step_idx": 4},
        {"delay_ms": "auto_bpm_1_8", "feedback": 0.2, "wet_level": 0.15, "duck_enabled": True, "duck_depth_db": 3.0},
    )
    assert Path(dly["vocal_wav"]).is_file()


def test_p0_ms_sidechain_glue_and_profiler_metrics(tmp_path: Path):
    from coverharness.utils.audio import resolve_ffmpeg

    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    sr = 44100
    t = np.linspace(0.0, 2.0, int(sr * 2.0), endpoint=False, dtype=np.float32)
    voc = np.zeros_like(t)
    voc[int(0.4 * sr) : int(1.4 * sr)] = 0.35 * np.sin(2 * np.pi * 600.0 * t[int(0.4 * sr) : int(1.4 * sr)])
    voc_st = np.stack([voc, voc], axis=1)

    # 宽立体声伴奏：Mid=1000Hz, Side=1500Hz
    mid_sig = 0.25 * np.sin(2 * np.pi * 1000.0 * t)
    side_sig = 0.25 * np.sin(2 * np.pi * 1500.0 * t)
    inst_st = np.stack([mid_sig + side_sig, mid_sig - side_sig], axis=1).astype(np.float32)

    voc_wav = tmp_path / "clean_vocals.wav"
    inst_wav = tmp_path / "instrumental_base.wav"
    rev_wav = tmp_path / "reverb_tail.wav"
    sf.write(str(voc_wav), voc_st, sr, subtype="FLOAT")
    sf.write(str(inst_wav), inst_st, sr, subtype="FLOAT")
    sf.write(str(rev_wav), voc_st * 0.2, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    prof = ANALYZERS.create("acoustic_profiler").analyze(ctx)
    assert prof["stereo_profile"]["measured"] is True
    assert prof["stereo_profile"]["recommended_sidechain_mode"] == "ms_mid"
    assert prof["reverb_profile"]["recommended_ir_preset"] in ("intimate_room", "vocal_plate", "warm_chamber", "studio_hall")
    assert "estimated_rt60_sec" in prof["reverb_profile"]

    mix_state = DSP_NODES.create("sidechain_mix").process(
        ctx,
        {"vocal_wav": voc_wav, "inst_wav": inst_wav},
        {"vocal_gain_db": 0.0, "inst_gain_db": 0.0, "sidechain_enabled": True, "sidechain_mode": "ms_mid", "sidechain_ratio": 2.5},
    )
    pre_wav = Path(mix_state["pre_master_wav"])
    assert pre_wav.is_file()
    y_mix, _ = sf.read(str(pre_wav), dtype="float32")
    side_out = 0.5 * (y_mix[:, 0] - y_mix[:, 1])
    assert float(np.sqrt(np.mean(side_out ** 2))) > 0.05, "M/S 侧链应完整保留伴奏 Side 声道能量"

    out_mp3 = tmp_path / "out_p0.mp3"
    m_state = DSP_NODES.create("two_pass_loudnorm").process(
        ctx,
        {**mix_state, "output_mp3": out_mp3},
        {"target_lufs": -14.0, "target_tp": -1.0, "glue_comp_enabled": True, "glue_ratio": 1.6, "export_flac": False},
    )
    assert Path(m_state["output_mp3"]).is_file() and Path(m_state["output_mp3"]).stat().st_size > 1000


def test_p1_pitch_auditor_windowed_roughness_and_dynamic_deesser(tmp_path: Path):
    sr = 44100
    dur = 3.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # 1. pitch_f0_auditor: 源信号 300Hz，目标 pitch=+2 半音 (~336.7Hz)，在 1.5s~2.2s 注入八度跳变 (+12 半音)
    src = 0.25 * np.sin(2 * np.pi * 300.0 * t)
    target_hz = 300.0 * (2.0 ** (2.0 / 12.0))
    conv_ok = 0.25 * np.sin(2 * np.pi * target_hz * t)
    conv_jump = conv_ok.copy()
    j0, j1 = int(1.5 * sr), int(2.2 * sr)
    conv_jump[j0:j1] = 0.25 * np.sin(2 * np.pi * (target_hz * 2.0) * t[j0:j1])

    src_wav = tmp_path / "clean_vocals.wav"
    ok_wav = tmp_path / "conv_ok.wav"
    jump_wav = tmp_path / "conv_jump.wav"
    sf.write(str(src_wav), src, sr, subtype="FLOAT")
    sf.write(str(ok_wav), conv_ok, sr, subtype="FLOAT")
    sf.write(str(jump_wav), conv_jump, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    pitch_aud = AUDITORS.create("pitch_f0_auditor")
    rep_ok = pitch_aud.audit(ctx, {"source_wav": src_wav, "converted_wav": ok_wav, "pitch": 2})
    assert rep_ok["passed"] is True
    assert rep_ok["metrics"]["pitch_rmse_cents"] < 15.0

    rep_jump = pitch_aud.audit(ctx, {"source_wav": src_wav, "converted_wav": jump_wav, "pitch": 2})
    assert rep_jump["passed"] is False
    assert len(rep_jump["metrics"]["octave_jump_spans"]) >= 1
    assert 1.3 <= rep_jump["metrics"]["octave_jump_spans"][0]["start_sec"] <= 1.7

    # 2. 滑窗局部坏点定位 + 摇滚怒音角色护栏
    rng = np.random.default_rng(42)
    conv_bad = conv_ok.copy()
    b0, b1 = int(1.0 * sr), int(1.8 * sr)
    conv_bad[b0:b1] += 0.18 * rng.standard_normal(b1 - b0).astype(np.float32)
    bad_wav = tmp_path / "conv_bad.wav"
    sf.write(str(bad_wav), conv_bad, sr, subtype="FLOAT")

    rough_aud = AUDITORS.create("vocal_roughness_auditor")
    rep_bad = rough_aud.audit(ctx, {"source_wav": src_wav, "converted_wav": bad_wav})
    assert len(rep_bad["metrics"]["bad_spans"]) >= 1
    assert rep_bad["metrics"]["gritty_character_guard"] is False

    rep_grit = rough_aud.audit(
        ctx,
        {"source_wav": src_wav, "converted_wav": ok_wav, "character_profile": {"acoustic_traits": "摇滚怒音 raspy"}},
    )
    assert rep_grit["metrics"]["gritty_character_guard"] is True

    # 3. 6-9kHz 齿音检测 + dynamic_deesser 自适应衰减
    sib_wave = (0.20 * np.sin(2 * np.pi * 600.0 * t) + 0.18 * np.sin(2 * np.pi * 7500.0 * t)).astype(np.float32)
    sib_wav = tmp_path / "conv_sib.wav"
    sf.write(str(sib_wav), np.stack([sib_wave, sib_wave], axis=1), sr, subtype="FLOAT")

    art_before = AUDITORS.create("vocal_artifact_auditor").audit(ctx, {"source_wav": src_wav, "converted_wav": sib_wav})
    assert art_before["metrics"]["sibilance_6k_9k_delta_db"] > 10.0
    assert 7000.0 <= art_before["metrics"]["sibilance_peak_hz"] <= 8000.0

    deess_state = DSP_NODES.create("dynamic_deesser").process(
        ctx,
        {"vocal_wav": sib_wav, "_step_idx": 1},
        {"center_hz": "auto", "threshold_db": -26.0, "ratio": 4.0, "max_reduction_db": -5.0},
    )
    art_after = AUDITORS.create("vocal_artifact_auditor").audit(
        ctx, {"source_wav": src_wav, "converted_wav": Path(deess_state["vocal_wav"])}
    )
    assert art_after["metrics"]["sibilance_6k_9k_crest_db"] < art_before["metrics"]["sibilance_6k_9k_crest_db"] - 2.0


def test_p2_spectral_pocket_vi_matcher_and_separation_auditor(tmp_path: Path):
    sr = 44100
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    voc = (0.30 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    voc_st = np.stack([voc, voc], axis=1)
    # 伴奏在中频 1000Hz (Mid) 与人声重叠，Side=2200Hz 独立
    mid_i = 0.25 * np.sin(2 * np.pi * 1000.0 * t)
    side_i = 0.25 * np.sin(2 * np.pi * 2200.0 * t)
    inst_st = np.stack([mid_i + side_i, mid_i - side_i], axis=1).astype(np.float32)
    inst_bleed = inst_st + 0.12 * voc_st  # 人为注入原唱中频残留

    voc_wav = tmp_path / "clean_vocals.wav"
    inst_wav = tmp_path / "instrumental_base.wav"
    bleed_wav = tmp_path / "inst_bleed.wav"
    in_wav = tmp_path / "01_input.wav"
    sf.write(str(voc_wav), voc_st, sr, subtype="FLOAT")
    sf.write(str(inst_wav), inst_st, sr, subtype="FLOAT")
    sf.write(str(bleed_wav), inst_bleed, sr, subtype="FLOAT")
    sf.write(str(in_wav), voc_st + inst_st, sr, subtype="FLOAT")

    (tmp_path / "song_profile.json").write_text(
        json.dumps({"structure": {"sections": [{"type": "dense", "start_sec": 0.0, "end_sec": 2.0, "has_vocal": True}]}}),
        encoding="utf-8",
    )
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")

    # 1. separation_auditor 应抓出原唱同相残留
    sep_aud = AUDITORS.create("separation_auditor")
    rep_bleed = sep_aud.audit(ctx, {"input_wav": in_wav, "vocal_wav": voc_wav, "inst_wav": bleed_wav})
    assert rep_bleed["metrics"]["bleed_measured"] is True
    assert rep_bleed["metrics"]["inst_vocal_bleed_corr"] > 0.2

    # 2. section_vi_matcher
    vi_state = DSP_NODES.create("section_vi_matcher").process(
        ctx,
        {"vocal_wav": voc_wav, "inst_wav": inst_wav, "_step_idx": 1},
        {"brightness_offset_db": -1.5, "max_adj_db": 3.0},
    )
    assert Path(vi_state["vocal_wav"]).is_file()

    # 3. spectral_pocket_mix (16-band M/S dynamic EQ)
    pocket_state = DSP_NODES.create("spectral_pocket_mix").process(
        ctx,
        {"vocal_wav": Path(vi_state["vocal_wav"]), "inst_wav": inst_wav},
        {"vocal_gain_db": 0.0, "inst_gain_db": 0.0, "max_duck_db": 2.5},
    )
    pm_wav = Path(pocket_state["pre_master_wav"])
    assert pm_wav.is_file()
    y_pm, _ = sf.read(str(pm_wav), dtype="float32")
    side_pm = 0.5 * (y_pm[:, 0] - y_pm[:, 1])
    assert float(np.sqrt(np.mean(side_pm ** 2))) > 0.10, "16 频带 M/S 挖槽应完整保留 Side 立体声宽度"


def test_v22_dsp_and_auditor_bugfixes(tmp_path: Path):
    from coverharness.auditors.separation_auditor import detect_solo_backing_spans
    from coverharness.utils.audio import resolve_ffmpeg
    from coverharness.separators.roformer_4stem import rescue_solo_backing_spans

    sr = 44100
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)

    # 1. SpectralPocketMixNode: 伴奏越响，中频让位应越深（而非倒挂）
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    voc = (0.25 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    voc_st = np.stack([voc, voc], axis=1)
    inst_quiet = np.stack([0.05 * np.sin(2 * np.pi * 1000.0 * t)] * 2, axis=1).astype(np.float32)
    inst_loud = np.stack([0.40 * np.sin(2 * np.pi * 1000.0 * t)] * 2, axis=1).astype(np.float32)
    v_wav = tmp_path / "p_voc.wav"
    iq_wav = tmp_path / "p_inst_q.wav"
    il_wav = tmp_path / "p_inst_l.wav"
    sf.write(str(v_wav), voc_st, sr, subtype="FLOAT")
    sf.write(str(iq_wav), inst_quiet, sr, subtype="FLOAT")
    sf.write(str(il_wav), inst_loud, sr, subtype="FLOAT")

    pm_q = DSP_NODES.create("spectral_pocket_mix").process(
        ctx, {"vocal_wav": v_wav, "inst_wav": iq_wav}, {"vocal_gain_db": 0.0, "inst_gain_db": 0.0, "max_duck_db": 3.0}
    )
    yq, _ = sf.read(str(pm_q["pre_master_wav"]), dtype="float32")
    duck_ratio_q = float(np.sqrt(np.mean((yq - voc_st) ** 2))) / float(np.sqrt(np.mean(inst_quiet ** 2)))

    pm_l = DSP_NODES.create("spectral_pocket_mix").process(
        ctx, {"vocal_wav": v_wav, "inst_wav": il_wav}, {"vocal_gain_db": 0.0, "inst_gain_db": 0.0, "max_duck_db": 3.0}
    )
    yl, _ = sf.read(str(pm_l["pre_master_wav"]), dtype="float32")
    duck_ratio_l = float(np.sqrt(np.mean((yl - voc_st) ** 2))) / float(np.sqrt(np.mean(inst_loud ** 2)))
    assert duck_ratio_l < duck_ratio_q, f"伴奏更响时应让位更多: loud={duck_ratio_l:.3f} vs quiet={duck_ratio_q:.3f}"

    # 2. DynamicDeEsserNode: 前 21s 静音 + 21~23s 出现 7800Hz 齿音，应全曲扫频准确命中 ~7800Hz
    t_long = np.linspace(0.0, 23.0, int(sr * 23.0), endpoint=False, dtype=np.float32)
    sig_long = np.zeros_like(t_long)
    s0, s1 = int(21.0 * sr), int(23.0 * sr)
    sig_long[s0:s1] = 0.20 * np.sin(2 * np.pi * 500.0 * t_long[s0:s1]) + 0.18 * np.sin(2 * np.pi * 7800.0 * t_long[s0:s1])
    long_wav = tmp_path / "late_sib.wav"
    sf.write(str(long_wav), np.stack([sig_long, sig_long], axis=1), sr, subtype="FLOAT")
    de_out = DSP_NODES.create("dynamic_deesser").process(
        ctx, {"vocal_wav": long_wav, "_step_idx": 9}, {"center_hz": "auto", "threshold_db": -26.0, "max_reduction_db": -4.0}
    )
    y_de, _ = sf.read(str(de_out["vocal_wav"]), dtype="float32")
    rms_before = float(np.sqrt(np.mean(sig_long[s0:s1] ** 2)))
    rms_after = float(np.sqrt(np.mean(y_de[s0:s1, 0] ** 2)))
    assert rms_after < rms_before * 0.95, "前 21s 静音后的齿音也应被全曲 Welch PSD 准确压制"

    # 3. MixReferenceAuditor: 40000Hz 人声 vs 44100Hz 伴奏跨采样率不应跳过 masking_300_5000_db
    v40 = np.sin(2 * np.pi * 800.0 * np.linspace(0.0, 1.5, int(40000 * 1.5), endpoint=False, dtype=np.float32)) * 0.25
    v40_wav = tmp_path / "conv_40k.wav"
    sf.write(str(v40_wav), v40, 40000, subtype="FLOAT")
    rep_mix = AUDITORS.create("mix_reference_auditor").audit(
        ctx, {"mix_path": str(il_wav), "vocal_wav": str(v40_wav), "inst_wav": str(il_wav)}
    )
    assert rep_mix["metrics"]["vocal_inst_masking_300_5000_db"] is not None

    # 4. Solo-Backing Rescue: 仅回迁独唱说唱段，保留重叠和声与极轻背景和声
    dur_sb = 6.0
    t_sb = np.linspace(0.0, dur_sb, int(sr * dur_sb), endpoint=False, dtype=np.float32)
    lead_sb = np.zeros_like(t_sb)
    back_sb = np.zeros_like(t_sb)
    # 0.2-1.8s: 正常主唱 + 重叠和声（不应回迁）
    lead_sb[int(0.2 * sr) : int(1.8 * sr)] = 0.25 * np.sin(2 * np.pi * 440.0 * t_sb[int(0.2 * sr) : int(1.8 * sr)])
    back_sb[int(0.2 * sr) : int(1.8 * sr)] = 0.12 * np.sin(2 * np.pi * 554.0 * t_sb[int(0.2 * sr) : int(1.8 * sr)])
    # 2.5-3.8s: 主唱静音 + 和声轨出现大音量独唱/说唱（必须回迁）
    back_sb[int(2.5 * sr) : int(3.8 * sr)] = 0.22 * np.sin(2 * np.pi * 330.0 * t_sb[int(2.5 * sr) : int(3.8 * sr)])
    # 4.5-5.5s: 主唱静音 + 极轻氛围尾声（不应回迁）
    back_sb[int(4.5 * sr) : int(5.5 * sr)] = 0.012 * np.sin(2 * np.pi * 660.0 * t_sb[int(4.5 * sr) : int(5.5 * sr)])

    lv_wav = tmp_path / "sb_vocals.wav"
    bv_wav = tmp_path / "sb_backing.wav"
    sf.write(str(lv_wav), np.stack([lead_sb, lead_sb], axis=1), sr, subtype="PCM_16")
    sf.write(str(bv_wav), np.stack([back_sb, back_sb], axis=1), sr, subtype="PCM_16")

    spans = detect_solo_backing_spans(lv_wav, bv_wav)
    assert len(spans) == 1 and 2.4 <= spans[0]["start_sec"] <= 2.6 and 3.7 <= spans[0]["end_sec"] <= 3.9

    rescued = rescue_solo_backing_spans(lv_wav, bv_wav)
    assert len(rescued) == 1
    assert detect_solo_backing_spans(lv_wav, bv_wav) == []
    lv_after, _ = sf.read(str(lv_wav), dtype="float32")
    bv_after, _ = sf.read(str(bv_wav), dtype="float32")
    # 2.5-3.8s 已回迁到主唱轨且从和声轨扣除
    assert float(np.sqrt(np.mean(lv_after[int(2.6 * sr) : int(3.7 * sr)] ** 2))) > 0.12
    assert float(np.sqrt(np.mean(bv_after[int(2.6 * sr) : int(3.7 * sr)] ** 2))) < 0.005
    # 0.2-1.8s 重叠和声原封不动
    assert float(np.sqrt(np.mean(bv_after[int(0.4 * sr) : int(1.6 * sr)] ** 2))) > 0.07
    # 4.5-5.5s 轻声氛围尾声原封不动
    assert float(np.sqrt(np.mean(lv_after[int(4.6 * sr) : int(5.4 * sr)] ** 2))) < 0.002

    # 5. Dereverb Dropout Rescue: 防止去混响模型把重效果/戏腔主唱整段抹零
    from coverharness.separators.roformer_4stem import rescue_dereverb_dropouts

    der_sb = lv_after.copy()
    # 人为抹零 2.5-3.8s 模拟 Dereverb 误抹
    der_sb[int(2.5 * sr) : int(3.8 * sr)] = 0.0
    der_wav = tmp_path / "sb_dereverb.wav"
    sf.write(str(der_wav), der_sb, sr, subtype="PCM_16")
    der_spans = rescue_dereverb_dropouts(lv_wav, der_wav)
    assert len(der_spans) == 1
    der_after, _ = sf.read(str(der_wav), dtype="float32")
    assert float(np.sqrt(np.mean(der_after[int(2.6 * sr) : int(3.7 * sr)] ** 2))) > 0.12


def test_v23_reverb_passband_norm_linear_master_and_mix_audit(tmp_path: Path):
    import math
    from coverharness.dsp.ir_bank import synthesize_stereo_ir
    from coverharness.utils.audio import resolve_ffmpeg

    sr = 44100
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)

    # 1. IR 通带 0dB 单位增益归一化 + 随机窄带共振峰抑制
    for preset, rt60 in (("studio_hall", 2.2), ("warm_chamber", 1.8), ("vocal_plate", 1.35)):
        ir = synthesize_stereo_ir(preset=preset, sr=sr, rt60_override=rt60)
        n_fft = 1 << int(math.ceil(math.log2(len(ir))))
        H = np.abs(np.fft.rfft(ir[:, 0], n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        pb = (freqs >= 350.0) & (freqs <= 3500.0)
        pb_db = 20.0 * math.log10(math.sqrt(float(np.mean(H[pb] ** 2))) + 1e-12)
        peak_db = 20.0 * math.log10(float(np.max(H[pb])) + 1e-12)
        assert abs(pb_db) < 1.2, f"{preset} 通带增益应接近 0dB，实测 {pb_db:+.2f}dB"
        assert peak_db < 13.0, f"{preset} 窄带随机共振峰应被有效抑制，实测 {peak_db:+.2f}dB"

    # 2. StudioReverbSendNode: wet_level 语义稳定、wet_mid_cut 生效且透传 dry_vocal_wav
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(7)
    # 模拟宽带人声谐波簇（300Hz-2500Hz）
    sig = sum((0.06 / k) * np.sin(2 * np.pi * (280.0 * k) * t) for k in range(1, 8)).astype(np.float32)
    sig[: int(0.3 * sr)] = 0.0
    sig[int(1.6 * sr) :] = 0.0
    dry_wav = tmp_path / "dry_voc.wav"
    sf.write(str(dry_wav), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")

    rev_state_nomid = DSP_NODES.create("studio_reverb_send").process(
        ctx,
        {"vocal_wav": dry_wav, "_step_idx": 4},
        {
            "engine": "convolution",
            "ir_preset": "warm_chamber",
            "rt60_sec": 1.8,
            "wet_level": 0.25,
            "pre_delay_ms": 30.0,
            "wet_mid_cut_db": 0.0,
            "duck_enabled": True,
            "duck_depth_db": 2.5,
        },
    )
    rev_state = DSP_NODES.create("studio_reverb_send").process(
        ctx,
        {"vocal_wav": dry_wav, "_step_idx": 5},
        {
            "engine": "convolution",
            "ir_preset": "warm_chamber",
            "rt60_sec": 1.8,
            "wet_level": 0.25,
            "pre_delay_ms": 30.0,
            "wet_mid_cut_db": 3.0,
            "duck_enabled": True,
            "duck_depth_db": 2.5,
        },
    )
    assert Path(rev_state["dry_vocal_wav"]) == dry_wav
    y_rev_nm, _ = sf.read(str(rev_state_nomid["vocal_wav"]), dtype="float32")
    y_rev, _ = sf.read(str(rev_state["vocal_wav"]), dtype="float32")
    y_dry, _ = sf.read(str(dry_wav), dtype="float32")
    wet_nm = y_rev_nm - y_dry
    wet_only = y_rev - y_dry
    wd_db = 20.0 * math.log10(
        (float(np.sqrt(np.mean(wet_only ** 2))) + 1e-9) / (float(np.sqrt(np.mean(y_dry ** 2))) + 1e-9)
    )
    assert -18.0 <= wd_db <= -10.0, f"wet=0.25 + duck 时实测 W/D 应在 [-18, -10]dB，实测 {wd_db:+.2f}dB"
    sm_nm = float(np.sqrt(np.mean((0.5 * (wet_nm[:, 0] - wet_nm[:, 1])) ** 2))) / (
        float(np.sqrt(np.mean((0.5 * (wet_nm[:, 0] + wet_nm[:, 1])) ** 2))) + 1e-9
    )
    sm_cut = float(np.sqrt(np.mean((0.5 * (wet_only[:, 0] - wet_only[:, 1])) ** 2))) / (
        float(np.sqrt(np.mean((0.5 * (wet_only[:, 0] + wet_only[:, 1])) ** 2))) + 1e-9
    )
    assert sm_cut > sm_nm * 1.35, f"wet_mid_cut_db=3.0 应显著提高湿声 Side/Mid 比: {sm_nm:.3f} -> {sm_cut:.3f}"

    # 3. TwoPassLoudnormNode 纯线性真峰值模式：高动态音频（轻主歌 -> 强高潮）不得发生动态倒挂
    dur_dyn = 16.0
    t_d = np.linspace(0.0, dur_dyn, int(sr * dur_dyn), endpoint=False, dtype=np.float32)
    half = len(t_d) // 2
    dyn = np.zeros_like(t_d)
    # 前 8s 轻唱 (-24dBFS)，后 8s 强爆发 (含接近 0dBFS 瞬态，过去必然触发 loudnorm dynamic 回退)
    dyn[:half] = 0.06 * np.sin(2 * np.pi * 440.0 * t_d[:half]) + 0.015 * rng.standard_normal(half).astype(np.float32)
    dyn[half:] = 0.72 * np.sin(2 * np.pi * 440.0 * t_d[half:]) + 0.25 * np.sin(2 * np.pi * 880.0 * t_d[half:])
    pre_wav = tmp_path / "dyn_pre.wav"
    sf.write(str(pre_wav), np.stack([dyn, dyn], axis=1), sr, subtype="FLOAT")

    out_mp3 = tmp_path / "dyn_master.mp3"
    DSP_NODES.create("two_pass_loudnorm").process(
        ctx,
        {"pre_master_wav": pre_wav, "output_mp3": out_mp3},
        {"target_lufs": -14.0, "target_tp": -1.0, "target_lra": 14.0, "export_flac": True},
    )
    out_flac = out_mp3.with_suffix(".flac")
    assert out_mp3.is_file() and out_flac.is_file()
    ym, _ = sf.read(str(out_flac), dtype="float32")
    ym_m = ym.mean(axis=1)
    in_contrast = 20.0 * math.log10(float(np.sqrt(np.mean(dyn[half:] ** 2))) / float(np.sqrt(np.mean(dyn[:half] ** 2))))
    out_contrast = 20.0 * math.log10(float(np.sqrt(np.mean(ym_m[half:] ** 2))) / float(np.sqrt(np.mean(ym_m[:half] ** 2))))
    assert abs(out_contrast - in_contrast) < 1.8, (
        f"纯线性母带应完整保留主副歌动态落差: in={in_contrast:.2f}dB vs out={out_contrast:.2f}dB"
    )

    # 4. MixReferenceAuditor 应抓出过湿混响告警
    too_wet_wav = tmp_path / "too_wet_voc.wav"
    sf.write(str(too_wet_wav), y_dry + (y_dry * 0.75), sr, subtype="FLOAT")
    rep_wet = AUDITORS.create("mix_reference_auditor").audit(
        ctx,
        {"mix_path": out_mp3, "eval_wav": out_flac, "vocal_wav": too_wet_wav, "dry_vocal_wav": dry_wav},
    )
    assert rep_wet["metrics"]["reverb_wet_dry_db"] > -6.5
    assert any("混响" in w for w in rep_wet["warnings"])


def test_m0_overlapping_section_crossfade_no_boundary_dip():
    from coverharness.converters.stitch import blend_section_tracks, pad_and_merge_ranges

    sr = 44100
    dur = 6.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    wave = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    tracks = {"sparse": wave.copy(), "dense": wave.copy()}
    sections = [
        {"type": "sparse", "start_sec": 0.0, "end_sec": 2.0},
        {"type": "dense", "start_sec": 2.0, "end_sec": 4.0},
        {"type": "sparse", "start_sec": 4.0, "end_sec": 6.0},
    ]
    stitched = blend_section_tracks(tracks, sections, sr, crossfade_sec=0.12)
    assert stitched.shape == wave.shape
    max_err = float(np.max(np.abs(stitched - wave)))
    assert max_err < 1e-5, f"重叠余弦交叉淡化在段落交界处应保持严格单位增益无凹坑，实测最大误差={max_err}"

    merged = pad_and_merge_ranges([(2.0, 4.0), (4.2, 6.0)], pad_sec=0.25, max_sec=6.1)
    assert len(merged) == 1 and abs(merged[0][0] - 1.75) < 1e-4 and abs(merged[0][1] - 6.1) < 1e-4


def test_m0_character_schema_normalization_and_example(tmp_path: Path):
    from coverharness.schema.character import normalize_character_profile

    ex = json.loads((REPO_ROOT / "examples" / "character_metadata.example.json").read_text(encoding="utf-8"))
    assert "vocal_range" in ex and "acoustic_traits" in ex
    assert ex["vocal_range"]["comfortable_min_hz"] > 0

    legacy = {
        "character": "legacy_rocker",
        "pitch_range_hz": {
            "comfort_min": 210,
            "comfort_max": 660,
            "sweet_spot_min": 260,
            "sweet_spot_max": 560,
            "ceiling_hz": 740,
        },
        "timbre_traits": ["rock_grit", "powerful_belt"],
    }
    norm = normalize_character_profile(legacy)
    assert norm["vocal_range"]["comfortable_min_hz"] == 210.0
    assert norm["vocal_range"]["target_p90_hz"] == 560.0
    assert norm["vocal_range"]["ceiling_hz"] == 740.0
    assert 370.0 <= norm["vocal_range"]["target_p50_hz"] <= 390.0
    assert "rock_grit" in norm["acoustic_traits"]

    src_wav = _write_test_tone(tmp_path / "clean_vocals.wav", freq=440.0)
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    rough = AUDITORS.create("vocal_roughness_auditor").audit(
        ctx, {"source_wav": src_wav, "converted_wav": src_wav, "character_profile": legacy}
    )
    assert rough["metrics"]["gritty_character_guard"] is True


def test_m0_short_fragment_merge_and_full_track_scanning(tmp_path: Path):
    from coverharness.analyzers.acoustic_profiler import _segment_song_structure
    from coverharness.auditors.separation_auditor import inspect_audio_source_quality

    sr = 22050
    dur = 40.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    voc = 0.15 * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
    # 0-18s sparse (0.04), 18-22s short dense blip (0.30, 仅 4s < 8s), 22-30s sparse (0.04), 30-40s dense (0.30)
    inst_env = np.full(n, 0.04, dtype=np.float32)
    inst_env[int(18 * sr) : int(22 * sr)] = 0.30
    inst_env[int(30 * sr) :] = 0.30
    inst = inst_env * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    struct = _segment_song_structure(voc, inst, sr)
    for sec in struct["sections"]:
        assert sec["duration_sec"] >= 8.0, f"应吸收 <8s 碎片段，但仍存在短段: {sec}"

    # 齿音只出现在 36s~39s（超过旧版 30s 截断盲区），验证全曲活跃帧扫频能准确抓住 7800Hz 主峰
    sr_hi = 44100
    dur_hi = 42.0
    n_hi = int(sr_hi * dur_hi)
    t_hi = np.linspace(0.0, dur_hi, n_hi, endpoint=False, dtype=np.float32)
    base_v = 0.18 * np.sin(2.0 * np.pi * 440.0 * t_hi).astype(np.float32)
    sib_v = base_v.copy()
    s0, s1 = int(36 * sr_hi), int(39 * sr_hi)
    sib_v[s0:s1] += 0.12 * np.sin(2.0 * np.pi * 7800.0 * t_hi[s0:s1]).astype(np.float32)
    src_p = tmp_path / "src_42s.wav"
    conv_p = tmp_path / "conv_42s.wav"
    sf.write(str(src_p), base_v, sr_hi, subtype="FLOAT")
    sf.write(str(conv_p), sib_v, sr_hi, subtype="FLOAT")
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    art = AUDITORS.create("vocal_artifact_auditor").audit(ctx, {"source_wav": src_p, "converted_wav": conv_p})
    peak_hz = art["metrics"]["sibilance_peak_hz"]
    assert 7500.0 <= peak_hz <= 8100.0, f"36~39s 齿音峰应精准命中 ~7800Hz，实测 {peak_hz}Hz"

    # 音源质量检测：前 35s 静音、后 35s 含 18kHz 高频，验证全曲分层抽样不误报低码率
    dur_long = 70.0
    n_long = int(sr_hi * dur_long)
    t_long = np.linspace(0.0, dur_long, n_long, endpoint=False, dtype=np.float32)
    sig_long = np.zeros(n_long, dtype=np.float32)
    a0 = int(38 * sr_hi)
    sig_long[a0:] = (
        0.20 * np.sin(2.0 * np.pi * 2000.0 * t_long[a0:])
        + 0.04 * np.sin(2.0 * np.pi * 18000.0 * t_long[a0:])
    ).astype(np.float32)
    long_p = tmp_path / "long_70s.wav"
    sf.write(str(long_p), sig_long, sr_hi, subtype="FLOAT")
    q = inspect_audio_source_quality(long_p)
    assert q["effective_cutoff_hz"] >= 17500.0 and q["is_low_bitrate_suspect"] is False


def test_m0_cli_audit_subcommand_and_exports(tmp_path: Path):
    import coverharness.dsp as dsp_pkg
    from coverharness.cli import build_parser, cmd_audit

    assert {"DynamicDeEsserNode", "SectionViMatcherNode", "SpectralPocketMixNode"}.issubset(set(dsp_pkg.__all__))
    for eng in ("rvc_v2", "seed_vc", "hybrid_router"):
        tpl = build_recipe_template(character="example_vocalist", engine=eng)
        validate_convert_recipe(tpl)
        validate_mix_recipe(tpl)
        assert "speaker_similarity_auditor" in tpl["audit"]["vocal_auditors"]

    _write_test_tone(tmp_path / "01_input.wav", freq=1000.0)
    parser = build_parser()
    args = parser.parse_args(["audit", "--job-dir", str(tmp_path), "--stage", "prep"])
    cmd_audit(args)
    assert (tmp_path / "separation_audit.json").is_file()


def test_m1_f0_octave_glitch_suppression_and_vibrato():
    from coverharness.utils.f0 import _suppress_isolated_octave_glitches, estimate_vibrato, extract_f0_contour

    # 1. 孤立八度毛刺抑制
    raw = np.full(30, 300.0, dtype=np.float32)
    raw[10] = 600.0  # +12 半音单帧毛刺
    raw[20] = 150.0  # -12 半音单帧毛刺
    cleaned = _suppress_isolated_octave_glitches(raw, np.ones(30, dtype=bool))
    assert float(np.max(np.abs(cleaned - 300.0))) < 1.0, f"孤立八度毛刺应被中值抑制，实测 {cleaned[[10, 20]]}"

    # 2. 合成 5.8 Hz / ±45 cents 歌唱颤音并验证检出
    sr = 22050
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float64)
    f_inst = 440.0 * (2.0 ** ((45.0 / 1200.0) * np.sin(2.0 * np.pi * 5.8 * t)))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
    y = (0.25 * np.sin(phase) + 0.08 * np.sin(2.0 * phase)).astype(np.float32)

    f0, conf, backend = extract_f0_contour(y, sr=sr, hop_length=512, target_sr=22050)
    assert backend in ("swift_f0", "yin_octave_guarded")
    voiced = conf > 0.5
    assert 430.0 <= float(np.median(f0[voiced])) <= 450.0
    vib = estimate_vibrato(f0, voiced, 512.0 / 22050.0)
    assert vib["measured"] is True
    assert 5.0 <= vib["vibrato_rate_hz"] <= 6.6, f"颤音速率应接近 5.8Hz，实测 {vib}"
    assert 25.0 <= vib["vibrato_extent_cents"] <= 70.0, f"颤音半幅应接近 45c，实测 {vib}"


def test_m1_panoptic_song_profile_v3(tmp_path: Path):
    sr = 44100
    dur = 12.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(123)

    # 合成 C 大调伴奏（低频单声道 100Hz 贝斯 + C/E/G 和弦 + 中置 2200Hz 掩蔽吉他冲突）
    bass = 0.16 * np.sin(2.0 * np.pi * 130.81 * t)  # C3
    chord = (
        0.10 * np.sin(2.0 * np.pi * 261.63 * t)  # C4
        + 0.10 * np.sin(2.0 * np.pi * 329.63 * t)  # E4
        + 0.10 * np.sin(2.0 * np.pi * 392.00 * t)  # G4
    )
    clash_mid = 0.22 * np.sin(2.0 * np.pi * 2093.0 * t)  # C7 落在 1500-3500Hz 掩蔽区且保持 C 大调和声
    inst_l = (bass + chord + clash_mid).astype(np.float32)
    inst_r = (bass + chord + clash_mid).astype(np.float32)
    inst_st = np.stack([inst_l, inst_r], axis=1)

    # 合成人声：330Hz 基音+谐波 + 7600Hz 齿音突发 + 句前非浊音气口
    voc = np.zeros(n, dtype=np.float32)
    # 0.5~1.0s 气口（高频气流噪声）
    b0, b1 = int(0.5 * sr), int(1.0 * sr)
    from scipy.signal import butter, sosfilt
    hp_br = butter(2, 3000.0 / (0.5 * sr), btype="high", output="sos")
    voc[b0:b1] = 0.025 * sosfilt(hp_br, rng.standard_normal(b1 - b0)).astype(np.float32)
    # 1.2~11.0s 歌唱 + 若干 7600Hz 齿音
    s0, s1 = int(1.2 * sr), int(11.0 * sr)
    tv = t[s0:s1]
    voc[s0:s1] = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * tv)
        + 0.09 * np.sin(2.0 * np.pi * 660.0 * tv)
        + 0.05 * np.sin(2.0 * np.pi * 990.0 * tv)
    ).astype(np.float32)
    for sb in (3.0, 6.0, 9.0):
        k0, k1 = int(sb * sr), int((sb + 0.25) * sr)
        voc[k0:k1] += 0.11 * np.sin(2.0 * np.pi * 7600.0 * t[k0:k1]).astype(np.float32)

    mix_ref = np.clip(inst_st + np.stack([voc, voc], axis=1), -0.95, 0.95).astype(np.float32)
    sf.write(str(tmp_path / "clean_vocals.wav"), voc, sr, subtype="FLOAT")
    sf.write(str(tmp_path / "instrumental_base.wav"), inst_st, sr, subtype="FLOAT")
    sf.write(str(tmp_path / "01_input.wav"), mix_ref, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    rep = ANALYZERS.create("acoustic_profiler").analyze(ctx)

    assert rep["key_profile"]["measured"] is True
    assert rep["key_profile"]["key"] == "C major", f"应识别为 C major，实测 {rep['key_profile']}"
    assert len(rep["section_pitch_profiles"]) >= 1
    assert rep["masking_profile"]["measured"] is True
    assert "presence_1500_3500" in rep["masking_profile"]["hotspot_bands"]
    assert 1.5 <= rep["masking_profile"]["recommended_max_duck_db"] <= 3.5

    eff = rep["effort_profile"]["overall"]
    assert eff["measured"] is True
    assert eff["hnr_db"] is not None and eff["hnr_db"] > 5.0
    assert eff["h1_h2_db"] is not None

    sib = rep["sibilance_breath_profile"]
    assert sib["measured"] is True
    assert 7300.0 <= sib["sibilance_peak_hz"] <= 7900.0
    assert sib["breath_frame_pct"] > 0.0

    mp = rep["reference_master_profile"]
    assert mp["measured"] is True
    assert mp["phase_corr_low_150hz"] > 0.90
    assert mp["integrated_lufs"] > -40.0 and mp["true_peak_dbtp"] <= 0.5


def test_m1_profile_character_and_non_destructive_save(tmp_path: Path):
    from coverharness.schema.character import profile_character_audio
    from coverharness.cli import build_parser

    sr = 44100
    dur = 3.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # 轻柔气声参考：低幅、强基频、高频快速滚降
    soft_y = (0.08 * np.sin(2.0 * np.pi * 320.0 * t) + 0.015 * np.sin(2.0 * np.pi * 640.0 * t)).astype(np.float32)
    # 爆发实声参考：高幅、丰富高次谐波（平缓频谱斜率、低 H1-H2）
    belt_y = (
        0.18 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 1320.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 1760.0 * t)
        + 0.09 * np.sin(2.0 * np.pi * 2200.0 * t)
    ).astype(np.float32)

    char_dir = tmp_path / "my_char"
    char_dir.mkdir()
    sf.write(str(char_dir / "ref_soft.wav"), soft_y, sr, subtype="FLOAT")
    sf.write(str(char_dir / "ref_belt.wav"), belt_y, sr, subtype="FLOAT")

    # 1. 手写 vocal_range 不得被覆盖
    hand_range = {"comfortable_min_hz": 222.0, "target_p50_hz": 410.0, "target_p90_hz": 590.0, "ceiling_hz": 760.0}
    (char_dir / "metadata.json").write_text(
        json.dumps({"character": "my_char", "vocal_range": hand_range, "refs": {"soft": "ref_soft.wav", "belt": "ref_belt.wav"}}),
        encoding="utf-8",
    )
    ap = profile_character_audio("my_char", char_dir=char_dir, save=True)
    assert ap["measured"] is True and ap["profiled_refs_count"] == 2
    assert ap["refs_profile"]["soft"]["effort"]["effort_label"] == "soft_breathy"
    assert ap["refs_profile"]["belt"]["effort"]["effort_label"] == "strong_belt"

    saved_meta = json.loads((char_dir / "metadata.json").read_text(encoding="utf-8"))
    assert saved_meta["vocal_range"]["comfortable_min_hz"] == 222.0
    assert saved_meta["acoustic_profile"]["profiled_refs_count"] == 2

    # 2. 若原本无 vocal_range，则自动填充实测音域
    char_dir2 = tmp_path / "auto_char"
    char_dir2.mkdir()
    sf.write(str(char_dir2 / "ref_10s.wav"), belt_y, sr, subtype="FLOAT")
    profile_character_audio("auto_char", char_dir=char_dir2, save=True)
    saved2 = json.loads((char_dir2 / "metadata.json").read_text(encoding="utf-8"))
    assert 420.0 <= saved2["vocal_range"]["target_p50_hz"] <= 460.0

    # 3. CLI 参数解析
    parser = build_parser()
    args = parser.parse_args(["profile-character", "--character", "my_char", "--char-dir", str(char_dir), "--dry-run"])
    assert args.command == "profile-character" and args.dry_run is True


def test_m2_span_overrides_and_scheduled_pitch_audit(tmp_path: Path):
    from coverharness.converters.stitch import (
        apply_convert_span_overrides,
        build_pitch_schedule,
        patch_audio_span,
    )
    from coverharness.interfaces import ConverterPlugin

    # 1. patch_audio_span 单位增益无凹坑 & 精准区间替换
    sr = 44100
    dur = 6.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    base = 0.25 * np.sin(2.0 * np.pi * 300.0 * t).astype(np.float32)
    same = patch_audio_span(base, base, sr, 2.0, 4.0, crossfade_sec=0.10, patch_is_full_track=True)
    assert float(np.max(np.abs(same - base))) < 1e-6

    # 2. 注册轻量 Mock 转换器验证 apply_convert_span_overrides 跨引擎精准修补
    class _MockScaleConverter(ConverterPlugin):
        description = "test mock converter"

        def convert(self, ctx, source_wav, output_wav, character_profile, convert_cfg, sections=None):
            y, s = sf.read(str(source_wav), dtype="float32")
            gain = float((convert_cfg.get("params") or {}).get("gain", 2.0))
            sf.write(str(output_wav), (y * gain).astype(np.float32), s, subtype="FLOAT")
            return output_wav

    CONVERTERS._items["_mock_m2_span"] = _MockScaleConverter
    try:
        src_p = tmp_path / "src.wav"
        conv_p = tmp_path / "conv.wav"
        sf.write(str(src_p), base, sr, subtype="FLOAT")
        sf.write(str(conv_p), base, sr, subtype="FLOAT")
        ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
        conv_cfg = {
            "engine": "_mock_m2_span",
            "pitch": 0,
            "params": {"gain": 1.0},
            "span_overrides": [
                {"start_sec": 2.0, "end_sec": 4.0, "engine": "_mock_m2_span", "pitch": 2, "params": {"gain": 2.5}, "crossfade_ms": 80, "pad_sec": 0.5}
            ],
        }
        apply_convert_span_overrides(ctx, src_p, conv_p, {"character": "test"}, conv_cfg)
        patched, _ = sf.read(str(conv_p), dtype="float32")
        # 区间外保持 1.0x，区间内精确变为 2.5x
        rms_outside = float(np.sqrt(np.mean(patched[: int(1.5 * sr)] ** 2)))
        rms_inside = float(np.sqrt(np.mean(patched[int(2.4 * sr) : int(3.6 * sr)] ** 2)))
        assert abs((rms_inside / rms_outside) - 2.5) < 0.05
    finally:
        CONVERTERS._items.pop("_mock_m2_span", None)

    # 3. pitch_f0_auditor 支持分段/局部不同 pitch_schedule 精确验收
    src_f = np.concatenate([
        0.25 * np.sin(2.0 * np.pi * 220.0 * t[: int(3.0 * sr)]),
        0.25 * np.sin(2.0 * np.pi * 220.0 * t[: int(3.0 * sr)]),
    ]).astype(np.float32)
    # 前 3s 升 +2 半音，后 3s 升 +5 半音
    conv_sched = np.concatenate([
        0.25 * np.sin(2.0 * np.pi * (220.0 * (2.0 ** (2.0 / 12.0))) * t[: int(3.0 * sr)]),
        0.25 * np.sin(2.0 * np.pi * (220.0 * (2.0 ** (5.0 / 12.0))) * t[: int(3.0 * sr)]),
    ]).astype(np.float32)
    s_p = tmp_path / "f0_src.wav"
    c_p = tmp_path / "f0_conv.wav"
    sf.write(str(s_p), src_f, sr, subtype="FLOAT")
    sf.write(str(c_p), conv_sched, sr, subtype="FLOAT")
    sched = build_pitch_schedule(
        {"engine": "rvc_v2", "pitch": 2, "params": {}, "span_overrides": [{"start_sec": 3.0, "end_sec": 6.0, "pitch": 5}]},
    )
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    rep = AUDITORS.create("pitch_f0_auditor").audit(
        ctx, {"source_wav": s_p, "converted_wav": c_p, "pitch": 2, "pitch_schedule": sched}
    )
    assert rep["passed"] is True, f"分段 pitch_schedule 校验应通过，实测 {rep}"
    assert rep["metrics"]["pitch_rmse_cents"] < 25.0

    # 4. recipe 校验支持 span_overrides
    tpl = build_recipe_template("example_vocalist", "rvc_v2")
    tpl["convert"]["span_overrides"] = [{"start_sec": 1.0, "end_sec": 2.5, "pitch": 2, "params": {"f0_method": "crepe"}}]
    tpl["mix"]["span_overrides"] = [{"start_sec": 1.0, "end_sec": 2.5, "nodes": {"vocal_eq_dynamics": {"presence_db": -2.0}}}]
    validate_convert_recipe(tpl)
    validate_mix_recipe(tpl)


def test_m3_drum_preserving_pitch_shift_and_harmony_control(tmp_path: Path):
    from coverharness.cli import build_parser

    sr = 44100
    dur = 2.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    # 合成伴奏：60Hz 鼓组低频 + 440Hz 谐波旋律；变调 +5 半音后，60Hz 鼓组频点应完全不动，440Hz 应移到 ~587Hz
    drums = (0.35 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    harm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    drums_st = np.stack([drums, drums], axis=1)
    harm_st = np.stack([harm, harm], axis=1)
    inst_st = drums_st + harm_st

    inst_wav = tmp_path / "instrumental_base.wav"
    drums_wav = tmp_path / "mock_drums.wav"
    nodrums_wav = tmp_path / "mock_nodrums.wav"
    sf.write(str(inst_wav), inst_st, sr, subtype="FLOAT")
    sf.write(str(drums_wav), drums_st, sr, subtype="FLOAT")
    sf.write(str(nodrums_wav), harm_st, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    res = DSP_NODES.create("inst_pitch_shift").process(
        ctx,
        {"inst_wav": inst_wav},
        {"semitones": 5, "preserve_drums": True, "_drum_separator": lambda _c, _i, _m: (drums_wav, nodrums_wav)},
    )
    shifted_y, _ = sf.read(str(res["inst_wav"]), dtype="float32")
    spec = np.abs(np.fft.rfft(shifted_y[:, 0] * np.hanning(len(shifted_y)))) ** 2
    freqs = np.fft.rfftfreq(len(shifted_y), d=1.0 / sr)
    e_60 = float(np.sum(spec[(freqs >= 55.0) & (freqs <= 65.0)]))
    e_80 = float(np.sum(spec[(freqs >= 75.0) & (freqs <= 85.0)]))  # 若鼓被升 +5 半音会跑到 80Hz
    e_587 = float(np.sum(spec[(freqs >= 575.0) & (freqs <= 600.0)]))  # 440 * 2^(5/12) ≈ 587.3 Hz
    assert e_60 > e_80 * 10.0, "鼓组免疫变调应保持 60Hz 底鼓原封不动"
    assert e_587 > e_80 * 5.0, "谐波轨 440Hz 应精准移调至 ~587Hz"

    # 验证 SpectralPocketMixNode 接受独立 harmony_cfg（LPF + 宽展）并输出 carved_inst_wav
    voc_st = np.stack([0.2 * np.sin(2.0 * np.pi * 330.0 * t)] * 2, axis=1).astype(np.float32)
    harm_hi = np.stack([0.2 * np.sin(2.0 * np.pi * 14000.0 * t), -0.2 * np.sin(2.0 * np.pi * 14000.0 * t)], axis=1).astype(np.float32)
    vw = tmp_path / "voc.wav"
    hw = tmp_path / "harm.wav"
    sf.write(str(vw), voc_st, sr, subtype="FLOAT")
    sf.write(str(hw), harm_hi, sr, subtype="FLOAT")
    pm = DSP_NODES.create("spectral_pocket_mix").process(
        ctx,
        {"vocal_wav": vw, "inst_wav": inst_wav, "harmony_wav": hw},
        {
            "vocal_gain_db": 0.0,
            "inst_gain_db": 0.0,
            "harmony_gain_db": 0.0,
            "max_duck_db": 2.0,
            "harmony_cfg": {"hp_hz": 160.0, "lp_hz": 8000.0, "mid_scale": 0.7, "side_scale": 1.3},
        },
    )
    assert Path(pm["carved_inst_wav"]).is_file()
    y_pm, _ = sf.read(str(pm["pre_master_wav"]), dtype="float32")
    side_pm = 0.5 * (y_pm[:, 0] - y_pm[:, 1])
    # 和声 14kHz 被 8kHz LPF 显著压低
    assert float(np.sqrt(np.mean(side_pm ** 2))) < 0.08

    # 验证 prep 新 CLI 参数
    args = build_parser().parse_args(["prep", "--source", "a.wav", "--dereverb-echo", "--debleed-inst", "--extract-aspiration"])
    assert args.dereverb_echo is True and args.debleed_inst is True and args.extract_aspiration is True


def test_m4_studio_dsp_upgrades(tmp_path: Path):
    from scipy.signal import butter, sosfilt
    from coverharness.utils.audio import resolve_ffmpeg

    sr = 44100
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    rng = np.random.default_rng(77)

    # 1. VocalEqDynamicsNode: N-band (mud + nasal + extra_bands) & 自定义压缩时间常数
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    eq_in = (0.20 * np.sin(2.0 * np.pi * 420.0 * t) + 0.20 * np.sin(2.0 * np.pi * 2000.0 * t)).astype(np.float32)
    eq_wav = tmp_path / "eq_in.wav"
    sf.write(str(eq_wav), np.stack([eq_in, eq_in], axis=1), sr, subtype="FLOAT")
    eq_out = DSP_NODES.create("vocal_eq_dynamics").process(
        ctx,
        {"vocal_wav": eq_wav, "_step_idx": 1},
        {
            "highpass_hz": 80.0,
            "mud_hz": 420.0,
            "mud_q": 1.6,
            "mud_db": -6.0,
            "nasal_hz": 1100.0,
            "nasal_db": -2.0,
            "extra_bands": [{"hz": 2800.0, "q": 2.0, "db": -2.0}],
            "deesser_intensity": 0.0,
            "comp_mode": "soft",
            "comp1_attack_ms": 5.0,
            "comp1_release_ms": 90.0,
        },
    )
    yeq, _ = sf.read(str(eq_out["vocal_wav"]), dtype="float32")
    S_in = np.abs(np.fft.rfft(eq_in * np.hanning(len(eq_in)))) ** 2
    S_out = np.abs(np.fft.rfft(yeq[:, 0] * np.hanning(len(yeq)))) ** 2
    frq = np.fft.rfftfreq(len(eq_in), d=1.0 / sr)
    r_in = float(np.sum(S_in[(frq >= 390) & (frq <= 450)])) / (float(np.sum(S_in[(frq >= 1950) & (frq <= 2050)])) + 1e-12)
    r_out = float(np.sum(S_out[(frq >= 390) & (frq <= 450)])) / (float(np.sum(S_out[(frq >= 1950) & (frq <= 2050)])) + 1e-12)
    assert r_out < r_in * 0.45, "mud_db=-6dB 应显著压低 420Hz 浑浊频段能量"

    # 2. BreathControllerNode: 仅柔和衰减气口，不误伤柔和元音
    dur_b = 2.0
    nb = int(sr * dur_b)
    tb = np.linspace(0.0, dur_b, nb, endpoint=False, dtype=np.float32)
    br_sig = np.zeros(nb, dtype=np.float32)
    hp_b = butter(2, 3000.0 / (0.5 * sr), btype="high", output="sos")
    b0, b1 = int(0.1 * sr), int(0.7 * sr)
    br_sig[b0:b1] = 0.045 * sosfilt(hp_b, rng.standard_normal(b1 - b0)).astype(np.float32)
    v0, v1 = int(0.9 * sr), int(1.9 * sr)
    br_sig[v0:v1] = 0.14 * np.sin(2.0 * np.pi * 300.0 * tb[v0:v1]).astype(np.float32)
    br_wav = tmp_path / "breath_in.wav"
    sf.write(str(br_wav), np.stack([br_sig, br_sig], axis=1), sr, subtype="FLOAT")
    br_res = DSP_NODES.create("breath_controller").process(
        ctx, {"vocal_wav": br_wav, "_step_idx": 2}, {"reduction_db": -16.0}
    )
    ybr, _ = sf.read(str(br_res["vocal_wav"]), dtype="float32")
    br_before = float(np.sqrt(np.mean(br_sig[int(0.2 * sr) : int(0.6 * sr)] ** 2)))
    br_after = float(np.sqrt(np.mean(ybr[int(0.2 * sr) : int(0.6 * sr), 0] ** 2)))
    vw_before = float(np.sqrt(np.mean(br_sig[int(1.1 * sr) : int(1.8 * sr)] ** 2)))
    vw_after = float(np.sqrt(np.mean(ybr[int(1.1 * sr) : int(1.8 * sr), 0] ** 2)))
    assert br_after < br_before * 0.40, "气口段应被显著柔和衰减"
    assert abs(vw_after - vw_before) / vw_before < 0.08, "浊音元音段不得被气口节点误伤"

    # 3. TubeWarmthNode: 4x 超采样大幅抑制高频非线性饱和折叠混叠 (4*10kHz=40kHz -> 4.1kHz alias)
    hf = (0.35 * np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
    hf_wav = tmp_path / "hf_in.wav"
    sf.write(str(hf_wav), np.stack([hf, hf], axis=1), sr, subtype="FLOAT")
    t1 = DSP_NODES.create("tube_warmth").process(
        ctx, {"vocal_wav": hf_wav, "_step_idx": 3}, {"drive": 3.5, "bias": 0.12, "mix": 1.0, "lp_hz": 20000.0, "oversample": 1}
    )
    t4 = DSP_NODES.create("tube_warmth").process(
        ctx, {"vocal_wav": hf_wav, "_step_idx": 4}, {"drive": 3.5, "bias": 0.12, "mix": 1.0, "lp_hz": 20000.0, "oversample": 4}
    )
    y1, _ = sf.read(str(t1["vocal_wav"]), dtype="float32")
    y4, _ = sf.read(str(t4["vocal_wav"]), dtype="float32")
    S1 = np.abs(np.fft.rfft(y1[:, 0] * np.hanning(len(y1)))) ** 2
    S4 = np.abs(np.fft.rfft(y4[:, 0] * np.hanning(len(y4)))) ** 2
    alias_band = (frq >= 3500.0) & (frq <= 4800.0)  # 40kHz foldback @ 4.1kHz
    assert float(np.sum(S4[alias_band])) < float(np.sum(S1[alias_band])) * 0.05, "4x 超采样应消除高频饱和混叠"

    # 4. StudioReverbSendNode: preserve_tail_sec 保留结尾自然混响尾音
    rev_tail = DSP_NODES.create("studio_reverb_send").process(
        ctx,
        {"vocal_wav": eq_wav, "_step_idx": 5},
        {"engine": "convolution", "ir_preset": "studio_hall", "wet_level": 0.30, "preserve_tail_sec": 1.0},
    )
    yrt, _ = sf.read(str(rev_tail["vocal_wav"]), dtype="float32")
    assert len(yrt) >= len(eq_in) + int(0.95 * sr)
    assert float(np.sqrt(np.mean(yrt[len(eq_in) : len(eq_in) + int(0.3 * sr)] ** 2))) > 1e-4

    # 5. StereoDelaySendNode: pingpong 模式左右声道交替回弹
    dur_pp = 1.5
    npp = int(sr * dur_pp)
    tpp = np.linspace(0.0, dur_pp, npp, endpoint=False, dtype=np.float32)
    burst = np.zeros(npp, dtype=np.float32)
    burst[int(0.05 * sr) : int(0.10 * sr)] = 0.4 * np.sin(2.0 * np.pi * 1000.0 * tpp[int(0.05 * sr) : int(0.10 * sr)])
    pp_wav = tmp_path / "pp_in.wav"
    sf.write(str(pp_wav), np.stack([burst, burst], axis=1), sr, subtype="FLOAT")
    pp_out = DSP_NODES.create("stereo_delay_send").process(
        ctx,
        {"vocal_wav": pp_wav, "_step_idx": 6},
        {"mode": "pingpong", "delay_left_ms": 200.0, "delay_right_ms": 200.0, "feedback": 0.55, "wet_level": 0.6, "duck_enabled": False},
    )
    ypp, _ = sf.read(str(pp_out["vocal_wav"]), dtype="float32")
    # 第一拍回声 (~0.25~0.30s) 应落在左声道；第二拍 (~0.45~0.50s) 应弹到右声道
    e1_l = float(np.sqrt(np.mean(ypp[int(0.24 * sr) : int(0.32 * sr), 0] ** 2)))
    e1_r = float(np.sqrt(np.mean(ypp[int(0.24 * sr) : int(0.32 * sr), 1] ** 2)))
    e2_l = float(np.sqrt(np.mean(ypp[int(0.44 * sr) : int(0.52 * sr), 0] ** 2)))
    e2_r = float(np.sqrt(np.mean(ypp[int(0.44 * sr) : int(0.52 * sr), 1] ** 2)))
    assert e1_l > e1_r * 5.0 and e2_r > e2_l * 5.0, f"PingPong 应交替回弹: tap1 L/R={e1_l:.4f}/{e1_r:.4f}, tap2 L/R={e2_l:.4f}/{e2_r:.4f}"


def test_m5_master_guardrails_neural_auditors_and_repair_hints(tmp_path: Path):
    from coverharness.utils.audio import resolve_ffmpeg

    sr = 44100
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)

    # 1. 新注册的神经质检插件可发现且未安装依赖时优雅跳过
    assert {"singmos_auditor", "audiobox_mix_auditor"}.issubset(set(AUDITORS.names()))

    dur = 3.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    voc = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    voc_wav = tmp_path / "m5_voc.wav"
    sf.write(str(voc_wav), voc, sr, subtype="FLOAT")

    # 2. SingMosAuditor 已降级 info_only=True（保留指标与 info_notes，但绝不拦截 passed 或产出 repair_hints）
    sm_low = AUDITORS.create("singmos_auditor").audit(
        ctx,
        {"converted_wav": voc_wav, "source_wav": voc_wav},
        {
            "min_singmos": 3.5,
            "check_asr": True,
            "max_asr_cer": 0.25,
            "_score_fn": lambda _y, _sr: 2.95,
            "_asr_fn": lambda p: "春风吹过江南岸" if p == voc_wav else "春风吹过江南岸",
        },
    )
    assert sm_low["passed"] is True
    assert sm_low["info_only"] is True
    assert sm_low["warnings"] == []
    assert sm_low["repair_hints"] == []
    assert sm_low["metrics"]["singmos_pro_score"] == 2.95
    assert any("2.95" in n for n in sm_low["info_notes"])

    # 验证 ASR CER 仍准确计算并记录在 info_notes，但不拦截 passed
    voc_alt = tmp_path / "m5_voc_alt.wav"
    sf.write(str(voc_alt), voc, sr, subtype="FLOAT")
    sm_cer = AUDITORS.create("singmos_auditor").audit(
        ctx,
        {"converted_wav": voc_alt, "source_wav": voc_wav},
        {
            "min_singmos": 3.0,
            "check_asr": True,
            "max_asr_cer": 0.25,
            "_score_fn": lambda _y, _sr: 4.1,
            "_asr_fn": lambda p: "春风吹过江南岸" if p == voc_wav else "春吹江南",
        },
    )
    assert sm_cer["passed"] is True and sm_cer["info_only"] is True
    assert sm_cer["warnings"] == [] and sm_cer["repair_hints"] == []
    assert sm_cer["metrics"]["asr_cer_vs_source"] > 0.25
    assert any("CER" in n for n in sm_cer["info_notes"])

    # 3. AudioboxMixAuditor 已降级 info_only=True（保留 PQ/CE 差值计算，但不拦截 passed）
    orig_wav = tmp_path / "01_input.wav"
    mix_wav = tmp_path / "m5_mix.wav"
    # 构造反相低频 (L = +bass, R = -bass) + 极低 PSR 的砖墙方波感测试 MixReferenceAuditor 护栏
    anti_l = (0.45 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    anti_r = (-0.45 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    sf.write(str(orig_wav), np.stack([anti_l, anti_l], axis=1), sr, subtype="FLOAT")
    sf.write(str(mix_wav), np.stack([anti_l, anti_r], axis=1), sr, subtype="FLOAT")

    ab = AUDITORS.create("audiobox_mix_auditor").audit(
        ctx,
        {"mix_path": mix_wav, "eval_wav": mix_wav},
        {
            "max_pq_drop": 0.5,
            "_predict_fn": lambda p: {"PQ": 6.2, "CE": 6.4} if p == mix_wav else {"PQ": 7.5, "CE": 7.4},
        },
    )
    assert ab["passed"] is True
    assert ab["info_only"] is True
    assert ab["warnings"] == []
    assert ab["repair_hints"] == []
    assert ab["metrics"]["pq_delta_vs_orig"] == -1.3
    assert any("PQ" in n for n in ab["info_notes"])

    # 4. MixReferenceAuditor: 抓出反相低频 (<150Hz phase_corr < 0.70) 与低 PSR 砖墙风险，并输出结构化 repair_hints
    mref = AUDITORS.create("mix_reference_auditor").audit(
        ctx,
        {"mix_path": mix_wav, "eval_wav": mix_wav},
        {"target_lufs": -14.0, "target_tp": -1.0},
    )
    assert mref["passed"] is False
    assert mref["metrics"]["phase_corr_low_150hz"] < 0.0
    assert mref["metrics"]["measured_psr_db"] is not None
    assert len(mref["repair_hints"]) >= 1
    assert any("hp_hz" in h["param_path"] or "width" in h["param_path"] for h in mref["repair_hints"])


def test_m6_dual_axis_phrase_routing_and_seedvc_envelope_regression(tmp_path: Path):
    from coverharness.analyzers.features import analyze_phrase_routing, match_ref_for_acoustic_features
    from coverharness.converters.seed_vc import _apply_envelope_and_gate, _resolve_phrase_routing_spans

    # 1. 双维匹配测试：高音实声 -> belt，高音气声假声 -> 绝不误切 belt（选 soft），低音轻唱 -> soft
    refs_profile = {
        "soft": {
            "file": "ref_soft.wav",
            "f0_p50_hz": 260.0,
            "f0_p90_hz": 310.0,
            "effort": {"measured": True, "h1_h2_db": 15.5, "spectral_tilt_db_per_oct": -7.5},
        },
        "mid": {
            "file": "ref_mid.wav",
            "f0_p50_hz": 350.0,
            "f0_p90_hz": 430.0,
            "effort": {"measured": True, "h1_h2_db": 2.0, "spectral_tilt_db_per_oct": -4.8},
        },
        "belt": {
            "file": "ref_belt.wav",
            "f0_p50_hz": 440.0,
            "f0_p90_hz": 560.0,
            "effort": {"measured": True, "h1_h2_db": -2.0, "spectral_tilt_db_per_oct": -2.8},
        },
    }
    m_soft = match_ref_for_acoustic_features(265.0, 305.0, 14.5, -7.0, refs_profile)
    m_belt = match_ref_for_acoustic_features(480.0, 620.0, -3.5, -2.5, refs_profile)
    m_falsetto = match_ref_for_acoustic_features(520.0, 610.0, 15.0, -8.0, refs_profile)
    assert m_soft["ref_key"] == "soft", f"低音轻唱应匹配 soft，实测 {m_soft}"
    assert m_belt["ref_key"] == "belt", f"高音强闭合爆发应匹配 belt，实测 {m_belt}"
    assert m_falsetto["ref_key"] == "soft", f"高音气声假声不得误切 belt，实测 {m_falsetto}"

    # 2. 乐句切分与逐句双维路由（合成 2 句：前句低音气声 + 静音谷 + 后句高音强谐波爆发）
    sr = 44100
    dur = 7.0
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    voc = np.zeros(n, dtype=np.float32)
    # 0.2~2.8s 低音纯基频气声（高 H1-H2）
    s0, e0 = int(0.2 * sr), int(2.8 * sr)
    voc[s0:e0] = (0.14 * np.sin(2.0 * np.pi * 260.0 * t[s0:e0]) + 0.015 * np.sin(2.0 * np.pi * 520.0 * t[s0:e0])).astype(np.float32)
    # 3.8~6.6s 高音强谐波爆发（低 H1-H2）
    s1, e1 = int(3.8 * sr), int(6.6 * sr)
    voc[s1:e1] = (
        0.15 * np.sin(2.0 * np.pi * 460.0 * t[s1:e1])
        + 0.22 * np.sin(2.0 * np.pi * 920.0 * t[s1:e1])
        + 0.16 * np.sin(2.0 * np.pi * 1380.0 * t[s1:e1])
        + 0.12 * np.sin(2.0 * np.pi * 1840.0 * t[s1:e1])
    ).astype(np.float32)

    f0_frame_sec = 512.0 / 22050.0
    n_f0 = int(dur / f0_frame_sec)
    f0 = np.zeros(n_f0, dtype=np.float32)
    voiced = np.zeros(n_f0, dtype=bool)
    f0[int(0.2 / f0_frame_sec) : int(2.8 / f0_frame_sec)] = 260.0
    voiced[int(0.2 / f0_frame_sec) : int(2.8 / f0_frame_sec)] = True
    f0[int(3.8 / f0_frame_sec) : int(6.6 / f0_frame_sec)] = 460.0
    voiced[int(3.8 / f0_frame_sec) : int(6.6 / f0_frame_sec)] = True

    char_prof = {"character": "test_m6", "acoustic_profile": {"measured": True, "refs_profile": refs_profile}}
    prm = analyze_phrase_routing(voc, sr, f0, voiced, f0_frame_sec, target_pitch=0, character_profile=char_prof)
    assert prm["measured"] is True and prm["phrase_count"] == 2
    assert prm["phrases"][0]["recommended_ref_key"] == "soft"
    assert prm["phrases"][1]["recommended_ref_key"] == "belt"

    # 验证 _resolve_phrase_routing_spans 无缝覆盖 [0.0, dur]
    src_p = tmp_path / "m6_voc.wav"
    sf.write(str(src_p), voc, sr, subtype="FLOAT")
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    ctx.song_profile_path.write_text(json.dumps({"phrase_routing_map": prm}), encoding="utf-8")
    spans = _resolve_phrase_routing_spans(ctx, src_p, char_prof, pitch=0)
    assert len(spans) == 2
    assert spans[0]["start_sec"] == 0.0 and abs(spans[-1]["end_sec"] - dur) < 0.05
    assert spans[0]["type"] == "soft" and spans[1]["type"] == "belt"

    # 3. 回归测试 (6f7bff0): Seed-VC 局部段落零填充时 _apply_envelope_and_gate 不得把有效段落静音归零
    conv_partial = np.zeros(n, dtype=np.float32)
    conv_partial[s0:e0] = voc[s0:e0]  # 仅前 2.6s 有音频，后 4.4s 零填充（比有效段更长）
    conv_p = tmp_path / "m6_conv_partial.wav"
    sf.write(str(conv_p), conv_partial, sr, subtype="FLOAT")
    _apply_envelope_and_gate(
        conv_p,
        src_p,
        {
            "rms_mix_rate": 0.25,
            "gate_open_threshold": 0.008,
            "gate_close_threshold": 0.004,
            "gate_pre_hold_ms": 30.0,
            "gate_post_hold_ms": 100.0,
            "gate_fade_ms": 25.0,
        },
    )
    after, _ = sf.read(str(conv_p), dtype="float32")
    rms_active = float(np.sqrt(np.mean(after[s0 + sr // 4 : e0 - sr // 4] ** 2)))
    assert rms_active > 0.04, f"局部段落不应被零填充中位数归零，实测 RMS={rms_active}"


def test_m7_parallel_vocal_crush_dsp_node(tmp_path: Path):
    sr = 44100
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # 合成含 300Hz 胸声基频 + 8000Hz 齿音的高动态人声（前半小声，后半大声）
    env = np.where(t < 1.0, 0.08, 0.35).astype(np.float32)
    y = (env * np.sin(2.0 * np.pi * 300.0 * t) + 0.04 * np.sin(2.0 * np.pi * 8000.0 * t)).astype(np.float32)
    y_st = np.stack([y, y], axis=1)
    in_wav = tmp_path / "m7_in.wav"
    sf.write(str(in_wav), y_st, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    node = DSP_NODES.create("parallel_vocal_crush")

    # 1. mix=0.0 严格透明无损
    r0 = node.process(ctx, {"vocal_wav": in_wav, "_step_idx": 1}, {"mix": 0.0})
    y0, _ = sf.read(str(r0["vocal_wav"]), dtype="float32")
    assert float(np.max(np.abs(y0 - y_st))) < 1e-6

    # 2. 开启并行重压 + 偶次谐波增厚：中低频厚度/RMS 显著增强，同时 600Hz 二次谐波出现且 8000Hz 齿音不放大
    r1 = node.process(
        ctx,
        {"vocal_wav": in_wav, "_step_idx": 2},
        {"hp_hz": 180.0, "lp_hz": 4500.0, "threshold_db": -26.0, "ratio": 6.0, "drive": 2.2, "bias": 0.12, "mix": 0.25},
    )
    y1, _ = sf.read(str(r1["vocal_wav"]), dtype="float32")
    rms_in = float(np.sqrt(np.mean(y_st[:, 0] ** 2)))
    rms_out = float(np.sqrt(np.mean(y1[:, 0] ** 2)))
    assert rms_out > rms_in * 1.08, f"并行重压缩应显著增厚密度，实测 in={rms_in:.4f}, out={rms_out:.4f}"

    spec_in = np.abs(np.fft.rfft(y_st[:, 0]))
    spec_out = np.abs(np.fft.rfft(y1[:, 0]))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    h2_in = float(np.max(spec_in[(freqs > 580) & (freqs < 620)]))
    h2_out = float(np.max(spec_out[(freqs > 580) & (freqs < 620)]))
    sib_in = float(np.max(spec_in[(freqs > 7900) & (freqs < 8100)]))
    sib_out = float(np.max(spec_out[(freqs > 7900) & (freqs < 8100)]))
    assert h2_out > h2_in * 3.0, "应注入可见的 600Hz 偶次温暖谐波"
    assert sib_out <= sib_in * 1.05, f"8kHz 齿音不应被并行通道放大: in={sib_in:.2f}, out={sib_out:.2f}"


def test_m8_octave_relief_and_harmony_polyphony_risk(tmp_path: Path):
    from coverharness.analyzers.features import analyze_harmony_polyphony

    sr = 44100
    dur = 3.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # 1. 和声多声部风险检测：单音干净和声 -> safe=True；C 大三和弦复调和声 -> safe=False
    mono_harm = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.09 * np.sin(2.0 * np.pi * 660.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 990.0 * t)
    ).astype(np.float32)
    poly_harm = (
        0.14 * np.sin(2.0 * np.pi * 261.63 * t)  # C4
        + 0.14 * np.sin(2.0 * np.pi * 329.63 * t)  # E4
        + 0.14 * np.sin(2.0 * np.pi * 392.00 * t)  # G4
        + 0.12 * np.sin(2.0 * np.pi * 493.88 * t)  # B4
    ).astype(np.float32)

    r_mono = analyze_harmony_polyphony(mono_harm, sr)
    r_poly = analyze_harmony_polyphony(poly_harm, sr)
    assert r_mono["measured"] is True and r_mono["convert_harmony_safe"] is True, f"单音和声应判安全: {r_mono}"
    assert r_poly["measured"] is True and r_poly["convert_harmony_safe"] is False, f"四声部复调和声应判高风险: {r_poly}"
    assert r_poly["polyphony_score"] > r_mono["polyphony_score"] + 0.25

    # 2. 跨性别大跨度八度解耦：男低中音 (165Hz~260Hz) 对女高音目标 (target_p50=430Hz)
    dur_s = 6.0
    ts = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
    male_voc = np.where(
        ts < 3.0,
        0.18 * np.sin(2.0 * np.pi * 175.0 * ts),
        0.18 * np.sin(2.0 * np.pi * 245.0 * ts),
    ).astype(np.float32)
    sf.write(str(tmp_path / "clean_vocals.wav"), male_voc, sr, subtype="FLOAT")
    sf.write(str(tmp_path / "backing_vocals.wav"), poly_harm, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    char_prof = {
        "character": "female_high",
        "vocal_range": {
            "comfortable_min_hz": 250.0,
            "target_p50_hz": 430.0,
            "target_p90_hz": 620.0,
            "ceiling_hz": 784.0,
        },
    }
    rep = ANALYZERS.create("acoustic_profiler").analyze(ctx, character_profile=char_prof)
    opts = rep["pitch_profile"]["octave_relief_options"]
    assert len(opts) >= 1, "跨性别大跨度应生成 octave_relief_options"
    top = opts[0]
    assert -2 <= top["inst_pitch"] <= 2 and top["vocal_pitch"] - top["inst_pitch"] == 12
    assert top["safe"] is True
    assert rep["harmony_profile"]["present"] is True and rep["harmony_profile"]["convert_harmony_safe"] is False


def test_m9_multi_ref_similarity_and_engine_aware_hints(tmp_path: Path):
    sr = 16000
    dur = 4.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # 1. 多参考声纹审计：前 2s (sparse) 声纹贴近 ref_soft（远离 ref_default），后 2s (dense) 贴近 ref_default
    char_dir = tmp_path / "char_m9"
    char_dir.mkdir()
    ref_soft_y = (0.12 * np.sin(2.0 * np.pi * 260.0 * t[: sr * 2])).astype(np.float32)
    ref_def_y = (0.28 * np.sin(2.0 * np.pi * 440.0 * t[: sr * 2])).astype(np.float32)
    sf.write(str(char_dir / "ref_soft.wav"), ref_soft_y, sr, subtype="FLOAT")
    sf.write(str(char_dir / "ref_default.wav"), ref_def_y, sr, subtype="FLOAT")

    conv_y = np.concatenate([ref_soft_y, ref_def_y]).astype(np.float32)
    conv_p = tmp_path / "m9_conv.wav"
    sf.write(str(conv_p), conv_y, sr, subtype="FLOAT")

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    ctx.song_profile_path.write_text(
        json.dumps(
            {
                "structure": {
                    "sections": [
                        {"type": "sparse", "start_sec": 0.0, "end_sec": 2.0, "has_vocal": True},
                        {"type": "dense", "start_sec": 2.0, "end_sec": 4.0, "has_vocal": True},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    # Mock embedding：按信号 RMS 映射到正交向量（低幅=soft [1, 0], 高幅=default [0, 1]）
    def _mock_embed(arr):
        rms = float(np.sqrt(np.mean(arr ** 2)))
        return np.array([1.0, 0.0], dtype=np.float32) if rms < 0.14 else np.array([0.0, 1.0], dtype=np.float32)

    char_prof = {
        "character": "char_m9",
        "_char_dir": str(char_dir),
        "refs": {"default": "ref_default.wav", "soft": "ref_soft.wav"},
    }
    sim_rep = AUDITORS.create("speaker_similarity_auditor").audit(
        ctx,
        {
            "converted_wav": conv_p,
            "character_profile": char_prof,
            "engine": "seed_vc",
            "convert_cfg": {"engine": "seed_vc", "params": {"ref_key": "default"}, "section_overrides": {"sparse": {"ref_key": "soft"}}},
        },
        {"min_cosine_similarity": 0.58, "_embed_fn": _mock_embed},
    )
    assert sim_rep["passed"] is True, f"多参考自适应审计应判 PASS，避免 sparse 误报: {sim_rep}"
    assert sim_rep["metrics"]["section_matched_refs"]["sparse"] == "soft"
    assert sim_rep["metrics"]["section_cosine_similarity"]["sparse"] > 0.95
    assert sim_rep["metrics"]["section_vs_default_similarity"]["sparse"] < 0.1

    # 2. Seed-VC 低分触发告警时，repair_hints 严禁出现 RVC 专属字段 index_rate / crepe
    conv_bad_p = tmp_path / "m9_conv_bad.wav"
    sf.write(str(conv_bad_p), (0.45 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32), sr, subtype="FLOAT")

    def _mock_embed_bad(arr):
        rms = float(np.sqrt(np.mean(arr ** 2)))
        if rms > 0.26:
            return np.array([0.1, 0.1, 0.99], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32) if rms < 0.14 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    sim_bad = AUDITORS.create("speaker_similarity_auditor").audit(
        ctx,
        {"converted_wav": conv_bad_p, "character_profile": char_prof, "engine": "seed_vc"},
        {"min_cosine_similarity": 0.58, "_embed_fn": _mock_embed_bad},
    )
    assert sim_bad["passed"] is False and len(sim_bad["repair_hints"]) >= 1
    for h in sim_bad["repair_hints"]:
        assert "index_rate" not in h["param_path"], f"Seed-VC 修复建议不应含 index_rate: {h}"

    # 3. PitchF0Auditor 对 seed_vc 引擎的八度跳变建议也不应含 index_rate / crepe
    sr44 = 44100
    t44 = np.linspace(0.0, 2.0, sr44 * 2, endpoint=False, dtype=np.float32)
    src_44 = (0.2 * np.sin(2.0 * np.pi * 300.0 * t44)).astype(np.float32)
    conv_44 = src_44.copy()
    conv_44[int(0.8 * sr44) : int(1.3 * sr44)] = (0.2 * np.sin(2.0 * np.pi * 600.0 * t44[int(0.8 * sr44) : int(1.3 * sr44)])).astype(np.float32)
    sp44 = tmp_path / "m9_src44.wav"
    cp44 = tmp_path / "m9_conv44.wav"
    sf.write(str(sp44), src_44, sr44, subtype="FLOAT")
    sf.write(str(cp44), conv_44, sr44, subtype="FLOAT")
    p_rep = AUDITORS.create("pitch_f0_auditor").audit(
        ctx,
        {"source_wav": sp44, "converted_wav": cp44, "pitch": 0, "engine": "seed_vc"},
    )
    assert p_rep["passed"] is False
    for h in p_rep["repair_hints"]:
        assert "crepe" not in json.dumps(h) and "index_rate" not in json.dumps(h), f"Seed-VC 八度跳变建议不应含 RVC 字段: {h}"


def test_m10_extract_refs_cli_and_four_quadrant_selection(tmp_path: Path):
    from coverharness.schema.character import extract_character_refs
    from coverharness.cli import build_parser

    sr = 44100
    dur = 12.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # 准备 3 条差异明显的干声素材（低音轻柔 / 中音平衡 / 高音强谐波爆发）
    stems_dir = tmp_path / "stems"
    d1, d2, d3 = stems_dir / "song_soft", stems_dir / "song_mid", stems_dir / "song_belt"
    for d in (d1, d2, d3):
        d.mkdir(parents=True)

    y_soft = (0.12 * np.sin(2.0 * np.pi * 240.0 * t) + 0.015 * np.sin(2.0 * np.pi * 480.0 * t)).astype(np.float32)
    y_mid = (0.18 * np.sin(2.0 * np.pi * 360.0 * t) + 0.10 * np.sin(2.0 * np.pi * 720.0 * t) + 0.05 * np.sin(2.0 * np.pi * 1080.0 * t)).astype(np.float32)
    y_belt = (
        0.16 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.24 * np.sin(2.0 * np.pi * 1040.0 * t)
        + 0.18 * np.sin(2.0 * np.pi * 1560.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 2080.0 * t)
    ).astype(np.float32)
    sf.write(str(d1 / "clean_vocals.wav"), y_soft, sr, subtype="FLOAT")
    sf.write(str(d2 / "clean_vocals.wav"), y_mid, sr, subtype="FLOAT")
    sf.write(str(d3 / "clean_vocals.wav"), y_belt, sr, subtype="FLOAT")

    char_dir = tmp_path / "char_m10"
    res = extract_character_refs(
        character="char_m10",
        input_dir=stems_dir,
        char_dir=char_dir,
        clip_sec=4.0,
        step_sec=2.0,
        save=True,
    )
    assert res["scanned_files"] == 3 and res["acoustic_profile_updated"] is True
    for slot in ("soft", "mid", "default", "belt", "high"):
        assert (char_dir / f"ref_{slot}.wav").is_file()
    assert res["extracted_refs"]["soft"]["source_parent"] == "song_soft"
    assert res["extracted_refs"]["belt"]["source_parent"] == "song_belt"
    assert res["extracted_refs"]["high"]["source_parent"] == "song_belt"

    saved_meta = json.loads((char_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "seed_vc" in saved_meta["available_engines"]
    assert saved_meta["acoustic_profile"]["measured"] is True
    assert saved_meta["acoustic_profile"]["profiled_refs_count"] == 5

    # 验证 CLI 子命令解析
    parser = build_parser()
    args = parser.parse_args(["extract-refs", "--character", "char_m10", "--input-dir", str(stems_dir), "--dry-run"])
    assert args.command == "extract-refs" and args.dry_run is True


def test_m11_anti_goodhart_guardrails(tmp_path: Path):
    from coverharness.analyzers.features import match_ref_for_acoustic_features
    from coverharness.schema.recipe import build_recipe_template

    # 1. M11.1: parallel_vocal_crush 默认安全低通 <= 1600Hz 且不放大 3kHz AI 毛刺区
    tpl = build_recipe_template("nina", engine="seed_vc")
    pvc_node = next(n for n in tpl["mix"]["vocal_chain"] if n["node"] == "parallel_vocal_crush")
    assert pvc_node["enabled"] is False
    assert pvc_node["params"]["lp_hz"] <= 1600.0 and pvc_node["params"]["drive"] <= 1.35

    sr = 44100
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    y = (0.18 * np.sin(2.0 * np.pi * 300.0 * t) + 0.06 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    in_w = tmp_path / "m11_pvc.wav"
    sf.write(str(in_w), np.stack([y, y], axis=1), sr, subtype="FLOAT")
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    res_pvc = DSP_NODES.create("parallel_vocal_crush").process(ctx, {"vocal_wav": in_w, "_step_idx": 1}, {})
    y_out, _ = sf.read(str(res_pvc["vocal_wav"]), dtype="float32")
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    sp_in = np.abs(np.fft.rfft(y))
    sp_out = np.abs(np.fft.rfft(y_out[:, 0]))
    g_3k2 = float(np.max(sp_out[(freqs > 3150) & (freqs < 3250)])) / (float(np.max(sp_in[(freqs > 3150) & (freqs < 3250)])) + 1e-9)
    assert g_3k2 <= 1.05, f"默认 parallel_vocal_crush 不应放大 3.2kHz 毛刺区，实测增益={g_3k2:.2f}"

    # 2. M11.3: sparse 稀疏伴奏段对 high 档施加平滑阻尼，防止钢琴过渡段突然切进极限高音档
    refs_profile = {
        "default": {"file": "ref_default.wav", "f0_p50_hz": 420.0, "f0_p90_hz": 520.0, "effort": {"measured": True, "h1_h2_db": -1.5, "spectral_tilt_db_per_oct": -3.2}},
        "high": {"file": "ref_high.wav", "f0_p50_hz": 445.0, "f0_p90_hz": 590.0, "effort": {"measured": True, "h1_h2_db": -2.2, "spectral_tilt_db_per_oct": -3.0}},
    }
    m_dense = match_ref_for_acoustic_features(460.0, 600.0, -2.0, -3.0, refs_profile, section_type="dense")
    m_sparse = match_ref_for_acoustic_features(460.0, 600.0, -2.0, -3.0, refs_profile, section_type="sparse")
    assert m_dense["ref_key"] == "high"
    assert m_sparse["ref_key"] == "default", f"sparse 段应平滑阻尼回退 default 而非硬切 high: {m_sparse}"

    # 3. M11.4: 2.0-4.2kHz 对比原唱差值指标仍精准算出，但已降级至 info_only_notes 不再拦截 passed
    src_v = (0.20 * np.sin(2.0 * np.pi * 600.0 * t) + 0.02 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    harsh_v = (0.20 * np.sin(2.0 * np.pi * 600.0 * t) + 0.10 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    sp = tmp_path / "m11_src.wav"
    hp = tmp_path / "m11_harsh.wav"
    sf.write(str(sp), src_v, sr, subtype="FLOAT")
    sf.write(str(hp), harsh_v, sr, subtype="FLOAT")
    va = AUDITORS.create("vocal_artifact_auditor").audit(ctx, {"source_wav": sp, "converted_wav": hp, "engine": "seed_vc"})
    assert va["metrics"]["fatigue_2k_4k2_delta_db"] > 6.0
    assert va["passed"] is True
    assert not any("2.0-4.2kHz" in w for w in va["warnings"])
    assert any("2.0-4.2kHz" in n for n in va["info_only_notes"])


def test_m12_blind_pack_single_and_ab_modes(tmp_path: Path):
    from coverharness.judges.blind_packer import pack_blind_audit_clips, select_blind_audit_windows
    from coverharness.cli import build_parser

    sr = 44100
    dur = 12.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    y_orig = np.stack([0.2 * np.sin(2.0 * np.pi * 300.0 * t)] * 2, axis=1).astype(np.float32)
    y_a = np.stack([0.2 * np.sin(2.0 * np.pi * 350.0 * t)] * 2, axis=1).astype(np.float32)
    y_b = np.stack([0.2 * np.sin(2.0 * np.pi * 400.0 * t)] * 2, axis=1).astype(np.float32)

    orig_p = tmp_path / "01_input.wav"
    cand_p = tmp_path / "new_v32_secret_name.wav"
    base_p = tmp_path / "old_v30_secret_name.wav"
    sf.write(str(orig_p), y_orig, sr, subtype="FLOAT")
    sf.write(str(cand_p), y_a, sr, subtype="FLOAT")
    sf.write(str(base_p), y_b, sr, subtype="FLOAT")

    # 模拟结构画像
    (tmp_path / "song_profile.json").write_text(
        json.dumps(
            {
                "structure": {
                    "sections": [
                        {"type": "sparse", "start_sec": 0.0, "end_sec": 5.0, "has_vocal": True},
                        {"type": "dense", "start_sec": 5.0, "end_sec": 12.0, "has_vocal": True},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    wins = select_blind_audit_windows(json.loads((tmp_path / "song_profile.json").read_text(encoding="utf-8")), 12.0, clip_sec=3.0)
    assert len(wins) == 3

    # 1. 模式一：新歌单曲盲审
    res_single = pack_blind_audit_clips(job_dir=tmp_path, candidate_path=cand_p, clip_sec=3.0)
    assert res_single["mode"] == "single"
    assert "orig" in res_single["blind_clips"] and "candidate" in res_single["blind_clips"]
    assert len(res_single["blind_clips"]["candidate"]) == 3
    for fp in res_single["blind_clips"]["candidate"]:
        assert Path(fp).is_file() and "secret" not in Path(fp).name

    # 2. 模式二：A/B 随机脱敏盲听 PK（谜底必须存放在 clips_dir 之外）
    res_ab = pack_blind_audit_clips(job_dir=tmp_path, candidate_path=cand_p, baseline_path=base_p, clip_sec=3.0)
    assert res_ab["mode"] == "ab_blind"
    assert set(res_ab["blind_clips"].keys()) == {"orig", "track_A", "track_B"}
    key_path = Path(res_ab["secret_key_path"])
    assert key_path.is_file() and key_path.parent != Path(res_ab["clips_dir"])
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    roles = {key_data["mapping"]["track_A"]["role"], key_data["mapping"]["track_B"]["role"]}
    assert roles == {"candidate", "baseline"}

    # 3. CLI 参数解析
    parser = build_parser()
    args = parser.parse_args(["blind-pack", "--job-dir", str(tmp_path), "--candidate", str(cand_p), "--baseline", str(base_p)])
    assert args.command == "blind-pack" and args.baseline == str(base_p)


def test_m13_seedvc_scientific_bridge_slerp_and_f0_filter(tmp_path: Path):
    from coverharness.converters.seed_vc import _collect_anchor_refs
    from coverharness.converters.seedvc_bridge import (
        compute_spherical_centroid,
        filter_f0_physiological,
        slerp_embeddings,
    )

    # 1. Anchored Style SLERP：球面插值方向与 L2 范数尺度严格保持
    a = np.array([10.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 20.0, 0.0], dtype=np.float32)
    c = compute_spherical_centroid([a, b])
    assert abs(float(np.linalg.norm(c)) - 15.0) < 1e-4
    assert abs(float(c[0]) - float(c[1])) < 1e-4

    m0 = slerp_embeddings(a, b, 0.0)
    m1 = slerp_embeddings(a, b, 1.0)
    mh = slerp_embeddings(a, b, 0.5)
    assert np.allclose(m0, a, atol=1e-4)
    assert np.allclose(m1, b, atol=1e-4)
    # 90 度正交球面中点应位于 45 度角且范数为 (10+20)/2 = 15.0
    assert abs(float(np.linalg.norm(mh)) - 15.0) < 1e-4
    assert abs(float(mh[0]) - float(mh[1])) < 1e-4

    # 2. 生理 F0 净化：保留 6Hz 真人颤音（>92% 振幅），大幅滤除 22Hz 机械抖动（>75% 衰减）+ 清除孤立八度跳刺 + 清音区 0 串扰
    fs = 100.0
    t = np.arange(200, dtype=np.float64) / fs  # 2.0s 连续浊音岛
    # 真实旋律：基准 440Hz + 6Hz 真人颤音（±0.50 半音）
    vib_semi = 0.50 * np.sin(2.0 * np.pi * 6.0 * t)
    # 叠加 22Hz RMVPE 机械微抖动（±0.30 半音）
    jitter_semi = 0.30 * np.sin(2.0 * np.pi * 22.0 * t)
    semi_noisy = 12.0 * np.log2(440.0) + vib_semi + jitter_semi
    # 在中段注入 1 帧 +12 半音八度跳刺
    semi_noisy[100] += 12.0
    f0_island = np.power(2.0, semi_noisy / 12.0)

    # 前后拼接清音零段，验证清音边界零串扰
    f0_full = np.concatenate([np.zeros(20), f0_island, np.zeros(20)]).astype(np.float32)
    f0_clean = filter_f0_physiological(f0_full, frame_rate_hz=100.0, cutoff_hz=10.0, glitch_semitones=1.5)

    assert np.all(f0_clean[:20] == 0.0) and np.all(f0_clean[-20:] == 0.0), "清音零段不得被滤波串扰"
    # 提取中间稳定段（避开起止边缘）对比 6Hz 颤音与 22Hz 抖动幅值
    mid_clean_semi = 12.0 * np.log2(f0_clean[20 + 30 : 20 + 170]) - 12.0 * np.log2(440.0)
    mid_t = t[30:170]
    # 跳刺点（原索引 100 -> 局部索引 70）绝不应残留 > 1.5 半音尖峰
    assert abs(float(mid_clean_semi[70])) < 0.8, f"孤立八度跳刺未被清除: {mid_clean_semi[70]:.2f}st"
    amp_6hz = 2.0 * float(abs(np.mean(mid_clean_semi * np.exp(-1j * 2.0 * np.pi * 6.0 * mid_t))))
    amp_22hz = 2.0 * float(abs(np.mean(mid_clean_semi * np.exp(-1j * 2.0 * np.pi * 22.0 * mid_t))))
    assert amp_6hz >= 0.50 * 0.90, f"6Hz 真人颤音被过度削弱: {amp_6hz:.3f}st"
    assert amp_22hz <= 0.30 * 0.15, f"22Hz 机械抖动滤除不足: {amp_22hz:.3f}st"

    # 3. 锚点参考收集去重验证
    for fn in ("ref_default.wav", "ref_soft.wav", "ref_belt.wav"):
        (tmp_path / fn).write_bytes(b"RIFF")
    refs = _collect_anchor_refs(
        {
            "_char_dir": str(tmp_path),
            "refs": {"default": "ref_default.wav", "soft": "ref_soft.wav", "belt": "ref_belt.wav", "dup": "ref_default.wav"},
        }
    )
    assert len(refs) == 3

    # 4. recipe 模板包含科学桥接默认字段
    tpl = build_recipe_template("nina", engine="seed_vc")
    assert tpl["convert"]["params"]["use_scientific_bridge"] is True
    assert tpl["convert"]["params"]["style_blend_alpha"] == 0.45
    assert tpl["convert"]["params"]["f0_smooth_cutoff_hz"] == 10.0


def test_m14_vocal_precision_dsp_nodes(tmp_path: Path):
    from scipy.signal import butter, sosfilt

    sr = 44100
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    rng = np.random.default_rng(2026)

    # 1. dynamic_deesser 相对能量比门限：在 -34 dBFS 轻唱尾声嘶声仍能精准触发，且不损伤低频元音
    dur = 1.6
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    # 0.0~0.7s: -34 dBFS 轻唱纯齿音（7.2kHz 窄带噪声）; 0.9~1.5s: 正常响度 320Hz 元音
    sos_s = butter(3, [6400.0 / (0.5 * sr), 8200.0 / (0.5 * sr)], btype="band", output="sos")
    sib_noise = sosfilt(sos_s, rng.standard_normal(n)).astype(np.float32)
    sib_noise = sib_noise / (float(np.sqrt(np.mean(sib_noise ** 2))) + 1e-9)
    sig_de = np.zeros(n, dtype=np.float32)
    sig_de[int(0.05 * sr) : int(0.70 * sr)] = 0.020 * sib_noise[int(0.05 * sr) : int(0.70 * sr)]  # ~ -34 dBFS
    sig_de[int(0.90 * sr) : int(1.50 * sr)] = 0.22 * np.sin(2.0 * np.pi * 320.0 * t[int(0.90 * sr) : int(1.50 * sr)])
    de_wav = tmp_path / "quiet_sib.wav"
    sf.write(str(de_wav), np.stack([sig_de, sig_de], axis=1), sr, subtype="FLOAT")

    de_abs = DSP_NODES.create("dynamic_deesser").process(
        ctx,
        {"vocal_wav": de_wav, "_step_idx": 1},
        {"center_hz": 7200.0, "bandwidth_hz": 2800.0, "threshold_mode": "absolute", "threshold_db": -26.0, "max_reduction_db": -6.0},
    )
    de_hyb = DSP_NODES.create("dynamic_deesser").process(
        ctx,
        {"vocal_wav": de_wav, "_step_idx": 2},
        {
            "center_hz": 7200.0,
            "bandwidth_hz": 2800.0,
            "threshold_mode": "hybrid",
            "threshold_db": -26.0,
            "relative_threshold_db": -11.5,
            "ratio": 4.0,
            "max_reduction_db": -6.0,
        },
    )
    y_abs, _ = sf.read(str(de_abs["vocal_wav"]), dtype="float32")
    y_hyb, _ = sf.read(str(de_hyb["vocal_wav"]), dtype="float32")
    s_orig = float(np.sqrt(np.mean(sig_de[int(0.15 * sr) : int(0.60 * sr)] ** 2)))
    s_abs = float(np.sqrt(np.mean(y_abs[int(0.15 * sr) : int(0.60 * sr), 0] ** 2)))
    s_hyb = float(np.sqrt(np.mean(y_hyb[int(0.15 * sr) : int(0.60 * sr), 0] ** 2)))
    v_orig = float(np.sqrt(np.mean(sig_de[int(1.0 * sr) : int(1.4 * sr)] ** 2)))
    v_hyb = float(np.sqrt(np.mean(y_hyb[int(1.0 * sr) : int(1.4 * sr), 0] ** 2)))
    assert abs(s_abs - s_orig) / s_orig < 0.05, "旧绝对门限在 -34dBFS 轻唱段确实无法触发"
    assert 20.0 * np.log10((s_hyb + 1e-9) / (s_orig + 1e-9)) <= -2.5, "hybrid 相对门限应在 -34dBFS 轻唱齿音触发 >=2.5dB 衰减"
    assert abs(v_hyb - v_orig) / v_orig < 0.03, "320Hz 元音段应保持几乎零衰减"

    # 2. dynamic_resonance_tamer：精准削掉 3500Hz 尖锐窄带刺耳峰，同时几乎不动宽带平稳噪声
    white = (0.04 * rng.standard_normal(n)).astype(np.float32)
    spike = (0.16 * np.sin(2.0 * np.pi * 3500.0 * t)).astype(np.float32)
    harsh_sig = white + spike
    harsh_wav = tmp_path / "harsh_in.wav"
    sf.write(str(harsh_wav), np.stack([harsh_sig, harsh_sig], axis=1), sr, subtype="FLOAT")

    tamed = DSP_NODES.create("dynamic_resonance_tamer").process(
        ctx,
        {"vocal_wav": harsh_wav, "_step_idx": 3},
        {"low_hz": 2000.0, "high_hz": 6200.0, "threshold_db": 4.0, "depth": 0.65, "max_reduction_db": -4.0},
    )
    yt, _ = sf.read(str(tamed["vocal_wav"]), dtype="float32")
    S_in = np.abs(np.fft.rfft(harsh_sig * np.hanning(n))) ** 2
    S_out = np.abs(np.fft.rfft(yt[:, 0] * np.hanning(n))) ** 2
    frq = np.fft.rfftfreq(n, d=1.0 / sr)
    pk_in = float(np.sum(S_in[(frq >= 3440.0) & (frq <= 3560.0)]))
    pk_out = float(np.sum(S_out[(frq >= 3440.0) & (frq <= 3560.0)]))
    base_in = float(np.sum(S_in[(frq >= 2300.0) & (frq <= 2900.0)]))
    base_out = float(np.sum(S_out[(frq >= 2300.0) & (frq <= 2900.0)]))
    assert 10.0 * np.log10((pk_out + 1e-12) / (pk_in + 1e-12)) <= -2.0, "3500Hz 针状刺耳共振峰应被明显削低"
    assert abs(10.0 * np.log10((base_out + 1e-12) / (base_in + 1e-12))) < 0.6, "无尖峰的平稳频带应基本不受损失"

    # 3. unvoiced_consonant_clarity：对 350Hz 浊音零修改，仅救活被抹暗的纯清音高频摩擦瞬态
    sos_uv = butter(3, [4000.0 / (0.5 * sr), 8000.0 / (0.5 * sr)], btype="band", output="sos")
    uv_fric = sosfilt(sos_uv, rng.standard_normal(n)).astype(np.float32)
    uv_fric = 0.12 * uv_fric / (float(np.sqrt(np.mean(uv_fric ** 2))) + 1e-9)

    src_lead = np.zeros(n, dtype=np.float32)
    conv_lead = np.zeros(n, dtype=np.float32)
    # 0.1~0.4s: 纯清辅音（转换版被抹暗至 35%）；0.6~1.4s: 350Hz 浊音元音
    src_lead[int(0.1 * sr) : int(0.4 * sr)] = uv_fric[int(0.1 * sr) : int(0.4 * sr)]
    conv_lead[int(0.1 * sr) : int(0.4 * sr)] = 0.35 * uv_fric[int(0.1 * sr) : int(0.4 * sr)]
    vowel = 0.25 * np.sin(2.0 * np.pi * 350.0 * t[int(0.6 * sr) : int(1.4 * sr)])
    src_lead[int(0.6 * sr) : int(1.4 * sr)] = vowel
    conv_lead[int(0.6 * sr) : int(1.4 * sr)] = vowel

    src_dry_p = tmp_path / "01_lead_dry.wav"
    conv_p = tmp_path / "conv_dull.wav"
    sf.write(str(src_dry_p), src_lead, sr, subtype="FLOAT")
    sf.write(str(conv_p), np.stack([conv_lead, conv_lead], axis=1), sr, subtype="FLOAT")

    clr = DSP_NODES.create("unvoiced_consonant_clarity").process(
        ctx,
        {"vocal_wav": conv_p, "_step_idx": 4},
        {"max_boost_db": 3.5, "reinject_mix": 0.18},
    )
    yc, _ = sf.read(str(clr["vocal_wav"]), dtype="float32")
    uv_before = float(np.sqrt(np.mean(conv_lead[int(0.15 * sr) : int(0.35 * sr)] ** 2)))
    uv_after = float(np.sqrt(np.mean(yc[int(0.15 * sr) : int(0.35 * sr), 0] ** 2)))
    vw_diff = float(np.max(np.abs(yc[int(0.7 * sr) : int(1.3 * sr), 0] - conv_lead[int(0.7 * sr) : int(1.3 * sr)])))
    assert uv_after > uv_before * 1.45, f"清辅音清晰度恢复不足: before={uv_before:.4f}, after={uv_after:.4f}"
    assert vw_diff < 1e-4, f"浊音元音段绝不允许被修改: max_diff={vw_diff:.6f}"


def test_m15_erb_ms_spectral_unmask_and_pitch_auditor_hint(tmp_path: Path):
    sr = 44100
    dur = 1.5
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")

    # 构造人声在 3200Hz 强唱；伴奏含 Mid(150Hz 底鼓 + 3200Hz 碰撞) + Side(400Hz 宽铺底 + 3200Hz 失真吉他/镲片碰撞)
    voc = (0.28 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    inst_mid = (0.25 * np.sin(2.0 * np.pi * 150.0 * t) + 0.25 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    inst_side = (0.22 * np.sin(2.0 * np.pi * 400.0 * t) + 0.22 * np.sin(2.0 * np.pi * 3200.0 * t)).astype(np.float32)
    inst_st = np.stack([inst_mid + inst_side, inst_mid - inst_side], axis=1).astype(np.float32)
    voc_st = np.stack([voc, voc], axis=1).astype(np.float32)

    vw = tmp_path / "m15_voc.wav"
    iw = tmp_path / "m15_inst.wav"
    sf.write(str(vw), voc_st, sr, subtype="FLOAT")
    sf.write(str(iw), inst_st, sr, subtype="FLOAT")

    res = DSP_NODES.create("spectral_unmask_mix").process(
        ctx,
        {"vocal_wav": vw, "inst_wav": iw},
        {
            "vocal_gain_db": 0.0,
            "inst_gain_db": 0.0,
            "num_bands": 28,
            "lo_hz": 280.0,
            "hi_hz": 7500.0,
            "max_duck_db": 3.5,
            "side_duck_db": 2.2,
            "side_lo_hz": 1800.0,
            "side_hi_hz": 7500.0,
        },
    )
    carved, _ = sf.read(str(res["carved_inst_wav"]), dtype="float32")
    c_mid = 0.5 * (carved[:, 0] + carved[:, 1])
    c_side = 0.5 * (carved[:, 0] - carved[:, 1])

    def _band_db(sig_a, sig_b, f0, f1):
        win = np.hanning(len(sig_a))
        Sa = np.abs(np.fft.rfft(sig_a * win)) ** 2
        Sb = np.abs(np.fft.rfft(sig_b * win)) ** 2
        frq = np.fft.rfftfreq(len(sig_a), d=1.0 / sr)
        m = (frq >= f0) & (frq <= f1)
        return float(10.0 * np.log10((np.sum(Sb[m]) + 1e-12) / (np.sum(Sa[m]) + 1e-12)))

    mid_150_delta = _band_db(inst_mid, c_mid, 130.0, 170.0)
    mid_3200_delta = _band_db(inst_mid, c_mid, 3100.0, 3300.0)
    side_400_delta = _band_db(inst_side, c_side, 370.0, 430.0)
    side_3200_delta = _band_db(inst_side, c_side, 3100.0, 3300.0)

    assert abs(mid_150_delta) < 0.25, f"Mid 150Hz 低频不应受损: {mid_150_delta:.2f}dB"
    assert mid_3200_delta <= -1.5, f"Mid 3200Hz 碰撞带避让不足: {mid_3200_delta:.2f}dB"
    assert abs(side_400_delta) < 0.25, f"Side 400Hz 低中频宽声场不应受损: {side_400_delta:.2f}dB"
    assert side_3200_delta <= -0.9, f"Side 3200Hz 吉他/镲片碰撞带避让不足: {side_3200_delta:.2f}dB"

    # 验证 pitch_f0_auditor 在 seed_vc 模式下 RMSE 偏高时不再误报 RVC f0_method
    src_p = tmp_path / "p_src.wav"
    conv_p = tmp_path / "p_conv.wav"
    # 故意偏移 +60 cents (约 1.0353 倍频，不触发八度跳变但触发 RMSE > 45c)
    sf.write(str(src_p), (0.25 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(conv_p), (0.25 * np.sin(2.0 * np.pi * (300.0 * (2.0 ** (0.60 / 12.0))) * t)).astype(np.float32), sr, subtype="FLOAT")
    prep = AUDITORS.create("pitch_f0_auditor").audit(
        ctx,
        {"source_wav": src_p, "converted_wav": conv_p, "pitch": 0, "engine": "seed_vc"},
        {"max_rmse_cents": 45.0},
    )
    assert any(h["param_path"] == "convert.params.f0_smooth_cutoff_hz" for h in prep["repair_hints"])
    assert not any(h["param_path"] == "convert.params.f0_method" for h in prep["repair_hints"])


def test_m17_post_dsp_speaker_similarity_and_blind_pack_char_refs(tmp_path: Path):
    from coverharness.judges.blind_packer import pack_blind_audit_clips
    from coverharness.cli import build_parser

    sr = 44100
    dur = 2.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # 1. 构造模拟角色目录 + 参考干声 + Post-DSP 干声，验证 dsp_timbre_drift 正常 PASS 与跌落告警
    char_dir = tmp_path / "mock_char"
    char_dir.mkdir()
    ref_p = char_dir / "ref_default.wav"
    dry_ok = tmp_path / "dsp_90_vi_match_dry.wav"
    dry_bad = tmp_path / "dry_over_processed.wav"
    sf.write(str(ref_p), (0.25 * np.sin(2.0 * np.pi * 350.0 * t)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(dry_ok), (0.25 * np.sin(2.0 * np.pi * 355.0 * t)).astype(np.float32), sr, subtype="FLOAT")
    sf.write(str(dry_bad), (0.25 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32), sr, subtype="FLOAT")

    char_profile = {
        "character": "mock_char",
        "_char_dir": str(char_dir),
        "refs": {"default": "ref_default.wav"},
    }
    # 写入 Stage 2 基线 vocal_audit.json (0.80)
    (tmp_path / "vocal_audit.json").write_text(
        json.dumps(
            {
                "reports": {
                    "speaker_similarity_auditor": {
                        "metrics": {"overall_cosine_similarity": 0.80, "section_cosine_similarity": {}}
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def _mock_embed(arr_16k: np.ndarray) -> np.ndarray:
        # 按主频粗分向量：ref (~350Hz) -> [1, 0], dry_ok (~355Hz) -> [0.99, 0.14] (~0.99), dry_bad (~120Hz) -> [0.68, 0.73] (~0.68)
        S = np.abs(np.fft.rfft(arr_16k * np.hanning(len(arr_16k))))
        freqs = np.fft.rfftfreq(len(arr_16k), d=1.0 / 16000.0)
        dom = float(freqs[int(np.argmax(S))])
        if dom > 250.0:
            return np.array([0.80, 0.60], dtype=np.float32) if abs(dom - 350.0) < 2.0 else np.array([0.79, 0.61], dtype=np.float32)
        return np.array([0.15, 0.988], dtype=np.float32)

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    aud = AUDITORS.create("post_dsp_speaker_similarity_auditor")

    rep_ok = aud.audit(
        ctx,
        {"dry_vocal_wav": dry_ok, "character_profile": char_profile},
        {"_embed_fn": _mock_embed, "max_timbre_drop": 0.045},
    )
    assert rep_ok["passed"] is True
    assert rep_ok["metrics"]["pre_dsp_cosine_similarity"] == 0.80
    assert rep_ok["metrics"]["dsp_timbre_drift"] >= -0.02

    rep_bad = aud.audit(
        ctx,
        {"dry_vocal_wav": dry_bad, "character_profile": char_profile},
        {"_embed_fn": _mock_embed, "max_timbre_drop": 0.045},
    )
    assert rep_bad["passed"] is False
    assert rep_bad["metrics"]["dsp_timbre_drift"] < -0.045
    assert any("dynamic_resonance_tamer" in h["param_path"] for h in rep_bad["repair_hints"])

    # 2. recipe 模板默认启用 post_dsp_speaker_similarity_auditor & blind-pack CLI 参数解析
    tpl = build_recipe_template("nina", engine="seed_vc")
    assert "post_dsp_speaker_similarity_auditor" in tpl["audit"]["mix_auditors"]
    args = build_parser().parse_args(
        ["blind-pack", "--job-dir", str(tmp_path), "--candidate", str(dry_ok), "--character", "nina"]
    )
    assert args.character == "nina" and args.no_char_refs is False


def test_m18_v42_universal_guardrails(tmp_path: Path):
    import sys
    import types
    from coverharness.analyzers.features import analyze_phrase_routing
    from coverharness.auditors import similarity_auditor

    # 1. 慢歌 auto_bpm_1_32 pre-delay 上限保护（<= 45ms 按 2 的幂次折半，防止 108ms 混响脱节贴片感）
    sr = 44100
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    voc = np.stack([0.2 * np.sin(2.0 * np.pi * 320.0 * t)] * 2, axis=1).astype(np.float32)
    voc_p = tmp_path / "m18_voc.wav"
    sf.write(str(voc_p), voc, sr, subtype="FLOAT")
    (tmp_path / "song_profile.json").write_text(
        json.dumps({"tempo_profile": {"measured": True, "tempo_bpm": 69.8, "pre_delay_1_32_ms": 107.5}}),
        encoding="utf-8",
    )
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    rev_node = DSP_NODES.create("studio_reverb_send")
    res_auto = rev_node.process(
        ctx,
        {"vocal_wav": voc_p, "_step_idx": 1},
        {"engine": "convolution", "ir_preset": "studio_hall", "pre_delay_ms": "auto_bpm_1_32", "wet_level": 0.22},
    )
    assert res_auto["reverb_pre_delay_ms"] <= 45.0, f"慢歌 auto_bpm_1_32 应自动折半至 <=45ms，实测={res_auto['reverb_pre_delay_ms']}"
    assert abs(res_auto["reverb_pre_delay_ms"] - 26.875) < 0.1
    # 显式数值 pre_delay_ms 不受自动折半影响
    res_manual = rev_node.process(
        ctx,
        {"vocal_wav": voc_p, "_step_idx": 2},
        {"engine": "convolution", "ir_preset": "studio_hall", "pre_delay_ms": 60.0, "wet_level": 0.22},
    )
    assert abs(res_manual["reverb_pre_delay_ms"] - 60.0) < 0.01

    # 2. analyze_phrase_routing 长乐句防粘连切分（跨 sparse/dense 边界 + 超长 50s 连续演唱按能量谷拆段）
    sr_p = 22050
    dur = 52.0
    n_tot = int(sr_p * dur)
    tp = np.linspace(0.0, dur, n_tot, endpoint=False, dtype=np.float32)
    # 模拟 50s 连续演唱（中间无 >0.45s 静音，仅在 12s/26s/38s 有短促气口低谷），且 20s 处为 sparse->dense 边界
    env = np.ones_like(tp, dtype=np.float32) * 0.22
    env[: int(1.0 * sr_p)] = 0.0
    env[int(51.0 * sr_p) :] = 0.0
    for dip_s in (12.0, 20.0, 32.0, 42.0):
        i0, i1 = int((dip_s - 0.12) * sr_p), int((dip_s + 0.12) * sr_p)
        env[i0:i1] = 0.04
    y_long = (env * np.sin(2.0 * np.pi * 260.0 * tp)).astype(np.float32)
    f0_n = int(dur / 0.02)
    f0_arr = np.full(f0_n, 260.0, dtype=np.float32)
    voiced_arr = np.ones(f0_n, dtype=bool)
    secs = [
        {"type": "sparse", "start_sec": 0.0, "end_sec": 20.0},
        {"type": "dense", "start_sec": 20.0, "end_sec": 52.0},
    ]
    prm = analyze_phrase_routing(
        y_long,
        sr_p,
        f0_hz=f0_arr,
        voiced_mask=voiced_arr,
        f0_frame_sec=0.02,
        target_pitch=0,
        max_phrase_sec=16.0,
        sections=secs,
    )
    assert prm["measured"] is True and prm["phrase_count"] >= 4, f"50s 连续演唱应自动拆为 >=4 个乐句: {prm}"
    for p in prm["phrases"]:
        span = p["end_sec"] - p["start_sec"]
        assert span <= 16.5, f"拆分后单个乐句不应超过 max_phrase_sec=16s，实测={span:.2f}s ({p})"
    # 确认 sparse 与 dense 边界处已拆开（存在 sparse 乐句与 dense 乐句）
    sec_types = {p["section_type"] for p in prm["phrases"]}
    assert "sparse" in sec_types and "dense" in sec_types

    # 3. _load_campplus_cls 隔离外部 sys.modules['modules'] 单文件冲突
    fake_seed_root = tmp_path / "fake_seed_vc"
    (fake_seed_root / "modules" / "campplus").mkdir(parents=True)
    (fake_seed_root / "modules" / "__init__.py").write_text("", encoding="utf-8")
    (fake_seed_root / "modules" / "campplus" / "__init__.py").write_text("", encoding="utf-8")
    (fake_seed_root / "modules" / "campplus" / "DTDNN.py").write_text(
        "class CAMPPlus:\n    marker = 'seedvc_isolated_ok'\n", encoding="utf-8"
    )
    bogus_mod = types.ModuleType("modules")  # 模拟非 package 的同名冲突模块
    orig_cached = similarity_auditor._CAMPPLUS_CLS
    orig_sys_mod = sys.modules.get("modules")
    try:
        similarity_auditor._CAMPPLUS_CLS = None
        sys.modules["modules"] = bogus_mod
        cls = similarity_auditor._load_campplus_cls(fake_seed_root)
        assert getattr(cls, "marker", None) == "seedvc_isolated_ok"
        assert sys.modules.get("modules") is bogus_mod, "加载完成后应无损恢复原 sys.modules['modules']"
    finally:
        similarity_auditor._CAMPPLUS_CLS = orig_cached
        if orig_sys_mod is not None:
            sys.modules["modules"] = orig_sys_mod
        else:
            sys.modules.pop("modules", None)
        if str(fake_seed_root) in sys.path:
            sys.path.remove(str(fake_seed_root))


def test_m19_v43_harmony_leak_guard_and_doubler(tmp_path: Path):
    from coverharness.analyzers.features import analyze_harmony_polyphony
    from coverharness.utils.audio import resolve_ffmpeg

    sr = 44100
    dur = 6.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)

    # 1. analyze_harmony_polyphony：复调 + 强原唱叠唱 + 跨音域翻唱 -> 必须标高风险且推荐 source='none'
    lead_m = (0.18 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    # 模拟多声部和弦叠唱（C4+E4+G4，能量与主唱持平）
    bg_chord = (
        0.11 * np.sin(2.0 * np.pi * 261.6 * t)
        + 0.11 * np.sin(2.0 * np.pi * 329.6 * t)
        + 0.11 * np.sin(2.0 * np.pi * 392.0 * t)
    ).astype(np.float32)
    hp_cross = analyze_harmony_polyphony(
        bg_chord, sr, vocal_mono=lead_m, src_f0_p50_hz=220.0, target_f0_p50_hz=380.0
    )
    assert hp_cross["measured"] is True
    assert hp_cross["convert_harmony_safe"] is False
    assert hp_cross["original_harmony_leak_risk"] == "high"
    assert hp_cross["recommended_harmony_source"] == "none"
    assert hp_cross["harmony_peak_window_to_vocal_db"] > -3.0
    assert hp_cross["cross_register_semitones"] >= 9.0

    # 2. mix_reference_auditor 原唱和声泄漏硬门禁
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
    mix_sig = np.stack([0.18 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1).astype(np.float32)
    voc_sig = np.stack([lead_m, lead_m], axis=1).astype(np.float32)
    bg_sig = np.stack([bg_chord, bg_chord], axis=1).astype(np.float32)
    mix_p = tmp_path / "m19_mix.wav"
    voc_p = tmp_path / "m19_voc.wav"
    bg_p = tmp_path / "m19_bg.wav"
    sf.write(str(mix_p), mix_sig, sr, subtype="FLOAT")
    sf.write(str(voc_p), voc_sig, sr, subtype="FLOAT")
    sf.write(str(bg_p), bg_sig, sr, subtype="FLOAT")
    (tmp_path / "song_profile.json").write_text(
        json.dumps({"harmony_profile": hp_cross, "pitch_profile": {"src_p50_hz": 220.0, "target_p50_hz": 380.0}}),
        encoding="utf-8",
    )

    aud = AUDITORS.create("mix_reference_auditor")
    rep_leak = aud.audit(
        ctx,
        {
            "mix_path": mix_p,
            "eval_wav": mix_p,
            "vocal_wav": voc_p,
            "harmony_wav": bg_p,
            "harmony_source": "original",
            "harmony_gain_db": -2.0,
            "harmony_cfg": {"mid_scale": 0.72, "side_scale": 1.30},
            "vocal_gain_db": 0.0,
        },
        params={"target_lufs": -14.0, "target_tp": -1.0},
    )
    assert rep_leak["metrics"]["effective_orig_harmony_peak_to_vocal_db"] > -10.0
    assert any("原唱和声高电平泄漏" in w for w in rep_leak["warnings"])
    assert any(h.get("param_path") == "mix.harmony.source" and h.get("suggested_delta") == "none" for h in rep_leak["repair_hints"])

    rep_clean = aud.audit(
        ctx,
        {
            "mix_path": mix_p,
            "eval_wav": mix_p,
            "vocal_wav": voc_p,
            "harmony_wav": None,
            "harmony_source": "none",
            "vocal_gain_db": 0.0,
        },
        params={"target_lufs": -14.0, "target_tp": -1.0},
    )
    assert rep_clean["metrics"]["effective_orig_harmony_peak_to_vocal_db"] is None
    assert not any("原唱和声高电平泄漏" in w for w in rep_clean["warnings"])

    # 3. vocal_stereo_doubler 通用立体声叠唱：注册可用、保留 dry_vocal_wav、显著增加 Side 宽度且保持单声道兼容
    assert "vocal_stereo_doubler" in DSP_NODES.names()
    tpl = build_recipe_template("nina", engine="seed_vc")
    dbl_cfg = next(n for n in tpl["mix"]["vocal_chain"] if n["node"] == "vocal_stereo_doubler")
    assert dbl_cfg["enabled"] is False

    mono_voc = (0.20 * np.sin(2.0 * np.pi * 650.0 * t) + 0.12 * np.sin(2.0 * np.pi * 1300.0 * t)).astype(np.float32)
    in_dbl = tmp_path / "m19_dbl_in.wav"
    sf.write(str(in_dbl), np.stack([mono_voc, mono_voc], axis=1), sr, subtype="FLOAT")
    res_dbl = DSP_NODES.create("vocal_stereo_doubler").process(
        ctx,
        {"vocal_wav": in_dbl, "_step_idx": 5},
        {"wet_level": 0.22, "delay_left_ms": 13.5, "delay_right_ms": 21.5, "mid_keep": 0.08},
    )
    assert Path(res_dbl["dry_vocal_wav"]).resolve() == in_dbl.resolve(), "doubler 不得覆盖 dry_vocal_wav"
    out_y, _ = sf.read(str(res_dbl["vocal_wav"]), dtype="float32")
    side_rms = float(np.sqrt(np.mean((0.5 * (out_y[:, 0] - out_y[:, 1])) ** 2)))
    mid_out_rms = float(np.sqrt(np.mean((0.5 * (out_y[:, 0] + out_y[:, 1])) ** 2)))
    in_rms = float(np.sqrt(np.mean(mono_voc ** 2)))
    assert side_rms > 0.012, f"立体声叠唱应显著增强 Side 宽度，实测 side_rms={side_rms:.5f}"
    assert abs(20.0 * np.log10((mid_out_rms + 1e-9) / (in_rms + 1e-9))) < 0.8, "单声道合并电平漂移应 < 0.8 dB"






















