#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/dsp/vocal_nodes.py - 人声声明式 DSP 节点插件（零硬编码）
"""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

from ..interfaces import DspNodePlugin, JobContext
from ..registry import DSP_NODES
from .ir_bank import load_or_synthesize_ir


def _resolve_bpm_ms(ctx: JobContext, val: Any, default_ms: float) -> float:
    """支持数值毫秒或 BPM 音符标记 ('auto_bpm_1_4' / 'auto_bpm_1_8' / 'auto_bpm_1_8d' / 'auto_bpm_1_16' / 'auto_bpm_1_32')。"""
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str) or not val.startswith("auto_bpm_"):
        return default_ms
    key_map = {
        "auto_bpm_1_4": "delay_1_4_ms",
        "auto_bpm_1_8": "delay_1_8_ms",
        "auto_bpm_1_8d": "delay_1_8d_ms",
        "auto_bpm_1_16": "pre_delay_1_16_ms",
        "auto_bpm_1_32": "pre_delay_1_32_ms",
    }
    target_key = key_map.get(val)
    if target_key and ctx.song_profile_path.is_file():
        try:
            prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
            tp = prof.get("tempo_profile") or {}
            if tp.get("measured") and target_key in tp:
                return float(tp[target_key])
        except Exception:
            pass
    return default_ms


def _apply_wet_ducking(
    dry_ch_first,
    wet_ch_first,
    sr: int,
    duck_depth_db: float = 2.5,
    attack_ms: float = 15.0,
    release_ms: float = 220.0,
):
    """以干声包络侧链柔和闪避湿声（发声时压低湿声保清晰度，句尾停顿瞬间空间尾音浮出）。"""
    import numpy as np

    depth_db = max(0.0, min(float(duck_depth_db), 8.0))
    if depth_db <= 0.05:
        return wet_ch_first

    dry_m = dry_ch_first.mean(axis=0) if dry_ch_first.ndim > 1 else dry_ch_first
    hop = max(1, int(round(sr * 0.01)))
    n_frames = max(1, len(dry_m) // hop)
    rms = np.sqrt(np.mean(dry_m[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    th = max(float(np.percentile(rms, 85)) * 0.12, 0.01)
    ceiling = max(float(np.percentile(rms, 90)), th * 2.0)

    # 归一化干声活跃度到 [0, 1]，再施加非对称 Attack / Release 平滑包络
    act = np.clip((rms - th) / max(ceiling - th, 1e-6), 0.0, 1.0).astype(np.float32)
    a_coef = float(np.exp(-10.0 / max(attack_ms, 1.0)))
    r_coef = float(np.exp(-10.0 / max(release_ms, 10.0)))
    env = np.zeros_like(act)
    cur = 0.0
    for i in range(n_frames):
        x = float(act[i])
        coef = a_coef if x > cur else r_coef
        cur = coef * cur + (1.0 - coef) * x
        env[i] = cur

    gain_f = (10.0 ** (-depth_db * env / 20.0)).astype(np.float32)
    t_f = (np.arange(n_frames, dtype=np.float32) + 0.5) * hop
    gain_s = np.interp(np.arange(wet_ch_first.shape[1], dtype=np.float32), t_f, gain_f).astype(np.float32)
    return wet_ch_first * gain_s[None, :]


@DSP_NODES.register("source_soft_gate")
class SourceSoftGateNode(DspNodePlugin):
    """以原唱纯净干声为侧链的柔和迟滞门控（消除前奏/间奏微弱底噪，保留自然气声尾音）"""

    description = "原唱侧链柔和迟滞门控 (open/close/pre_hold_ms/post_hold_ms/fade_ms)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.ndimage import uniform_filter1d

        in_wav = Path(inputs["vocal_wav"])
        src_wav = ctx.job_dir / "clean_vocals_for_vc.wav"
        if not src_wav.is_file():
            src_wav = ctx.clean_vocals_wav
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_soft_gate.wav"

        open_th = float(params.get("open_threshold", 0.008))
        close_th = float(params.get("close_threshold", 0.004))
        pre_ms = float(params.get("pre_hold_ms", 40.0))
        post_ms = float(params.get("post_hold_ms", 150.0))
        fade_ms = float(params.get("fade_ms", 35.0))

        conv, csr = sf.read(str(in_wav), dtype="float32")
        src, ssr = sf.read(str(src_wav), dtype="float32")
        src_m = src.mean(axis=1) if src.ndim > 1 else src
        hop_src = max(1, int(ssr * 0.01))
        n_src = len(src_m) // hop_src
        if n_src == 0 or len(conv) == 0:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        src_rms = uniform_filter1d(
            np.sqrt(np.mean(src_m[: n_src * hop_src].reshape(n_src, hop_src) ** 2, axis=1)), size=3
        )
        hop_conv = max(1, int(csr * 0.01))
        n_conv = max(1, len(conv) // hop_conv)
        t_conv = (np.arange(n_conv) + 0.5) * (hop_conv / csr)
        t_src = (np.arange(n_src) + 0.5) * (hop_src / ssr)
        src_aligned = np.interp(t_conv, t_src, src_rms).astype(np.float32)

        gate = np.zeros(n_conv, dtype=np.float32)
        is_open = False
        for i in range(n_conv):
            v = float(src_aligned[i])
            if not is_open and v >= open_th:
                is_open = True
            elif is_open and v < close_th:
                is_open = False
            if is_open:
                gate[i] = 1.0

        pre_f, post_f = max(0, int(round(pre_ms / 10.0))), max(0, int(round(post_ms / 10.0)))
        if pre_f > 0 or post_f > 0:
            dilated = gate.copy()
            for idx in np.where(gate > 0.5)[0]:
                dilated[max(0, idx - pre_f) : min(n_conv, idx + post_f + 1)] = 1.0
            gate = dilated

        fade_f = max(1, int(round(fade_ms / 10.0)))
        gate = uniform_filter1d(gate, size=fade_f * 2 + 1)
        g_samples = np.interp(np.arange(len(conv), dtype=np.float32) / csr, t_conv, gate).astype(np.float32)
        out = conv * (g_samples[:, None] if conv.ndim > 1 else g_samples)
        sf.write(str(out_wav), out.astype(np.float32), csr, subtype="FLOAT")
        print(
            f"[*] [DSP: source_soft_gate] open/close={open_th}/{close_th} | "
            f"pre/post={pre_ms:.0f}/{post_ms:.0f}ms"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("vocal_rider")
class VocalRiderNode(DspNodePlugin):
    """乐句级人声自动推子（所有目标电平与最大提升/削减由 recipe 显式控制）"""

    description = "乐句级自动推子 (target_rms_db / max_boost_db / max_cut_db / active_threshold)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_vocal_rider.wav"

        target_rms_db = float(params.get("target_rms_db", -18.5))
        max_boost_db = float(params.get("max_boost_db", 2.0))
        max_cut_db = float(params.get("max_cut_db", -3.5))
        active_th = float(params.get("active_threshold", 0.015))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            mono = audio
            audio_2d = np.stack([audio, audio], axis=1)
        else:
            mono = audio.mean(axis=1)
            audio_2d = audio

        n_samples = len(mono)
        hop = max(1, int(sr * 0.05))
        win = max(hop, int(sr * 0.25))
        n_frames = max(1, (n_samples + hop - 1) // hop)

        sq = mono.astype(np.float64) ** 2
        csum = np.concatenate([[0.0], np.cumsum(sq)])
        centers = np.arange(n_frames) * hop + hop // 2
        starts = np.clip(centers - win // 2, 0, n_samples)
        ends = np.clip(centers + win // 2, 1, n_samples)
        frame_rms = np.sqrt(np.maximum((csum[ends] - csum[starts]) / np.maximum(ends - starts, 1), 1e-12))

        active = frame_rms > active_th
        gain_db = np.zeros(n_frames, dtype=np.float64)
        if int(active.sum()) >= 5:
            frame_db = 20.0 * np.log10(frame_rms[active] + 1e-9)
            gain_db[active] = np.clip(target_rms_db - frame_db, max_cut_db, max_boost_db)

        smooth_len = max(3, int(round(0.60 / 0.05)) | 1)
        kernel = np.hanning(smooth_len + 2)[1:-1]
        kernel /= kernel.sum()
        smooth_db = np.convolve(np.pad(gain_db, smooth_len // 2, mode="edge"), kernel, mode="valid")[:n_frames]

        sample_idx = np.arange(n_samples, dtype=np.float64)
        frame_centers = np.clip(centers.astype(np.float64), 0.0, float(n_samples - 1))
        gain_lin = 10.0 ** (np.interp(sample_idx, frame_centers, smooth_db) / 20.0)

        out = (audio_2d * gain_lin[:, None]).astype(np.float32)
        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        print(
            f"[*] [DSP: vocal_rider] target={target_rms_db}dB | "
            f"boost={max_boost_db:+.1f}dB / cut={max_cut_db:+.1f}dB"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("vocal_eq_dynamics")
class VocalEqDynamicsNode(DspNodePlugin):
    """全参量 N 段人声 EQ（含浑浊/鼻音/任意扩展频段）+ De-Esser + 可控时间常数动态压缩"""

    description = "N 段参量 EQ (高通/暖度/浑浊/鼻音/存在感/空气感/extra_bands) + De-Esser + 可控时间常数压缩"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_eq_dyn.wav"

        hp_hz = float(params.get("highpass_hz", 80.0))
        warm_hz = float(params.get("warm_hz", 240.0))
        warm_q = float(params.get("warm_q", 1.1))
        warm_db = float(params.get("warm_db", 0.0))
        mud_hz = float(params.get("mud_hz", 420.0))
        mud_q = float(params.get("mud_q", 1.6))
        mud_db = float(params.get("mud_db", 0.0))
        nasal_hz = float(params.get("nasal_hz", 1100.0))
        nasal_q = float(params.get("nasal_q", 2.2))
        nasal_db = float(params.get("nasal_db", 0.0))
        pres_hz = float(params.get("presence_hz", 3600.0))
        pres_q = float(params.get("presence_q", 1.3))
        pres_db = float(params.get("presence_db", 0.0))
        air_hz = float(params.get("air_hz", 10000.0))
        air_db = float(params.get("air_db", 0.0))
        extra_bands = params.get("extra_bands") or []
        deesser_i = float(params.get("deesser_intensity", 0.35))
        comp_mode = str(params.get("comp_mode", "soft")).lower()

        filters = [
            "aresample=44100",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"highpass=f={hp_hz:.1f}",
        ]
        if abs(warm_db) > 0.05:
            filters.append(f"equalizer=f={warm_hz:.1f}:t=q:w={warm_q:.2f}:g={warm_db:.2f}")
        if abs(mud_db) > 0.05:
            filters.append(f"equalizer=f={mud_hz:.1f}:t=q:w={mud_q:.2f}:g={mud_db:.2f}")
        if abs(nasal_db) > 0.05:
            filters.append(f"equalizer=f={nasal_hz:.1f}:t=q:w={nasal_q:.2f}:g={nasal_db:.2f}")
        if abs(pres_db) > 0.05:
            filters.append(f"equalizer=f={pres_hz:.1f}:t=q:w={pres_q:.2f}:g={pres_db:.2f}")
        for band in extra_bands:
            if isinstance(band, dict) and abs(float(band.get("db", 0.0))) > 0.05:
                b_hz = max(30.0, min(18000.0, float(band.get("hz", 1000.0))))
                b_q = max(0.3, min(12.0, float(band.get("q", 1.5))))
                b_db = float(band["db"])
                filters.append(f"equalizer=f={b_hz:.1f}:t=q:w={b_q:.2f}:g={b_db:.2f}")
        if abs(air_db) > 0.05:
            filters.append(f"treble=g={air_db:.2f}:f={air_hz:.1f}")
        if deesser_i > 0.01:
            filters.append(f"deesser=i={deesser_i:.2f}:m=0.5:f=0.5:s=o")

        if comp_mode in ("soft", "dual"):
            c1_th = float(params.get("comp1_threshold_db", -16.0))
            c1_r = float(params.get("comp1_ratio", 2.4))
            c1_atk = max(0.5, float(params.get("comp1_attack_ms", 8.0)))
            c1_rel = max(10.0, float(params.get("comp1_release_ms", 110.0)))
            c1_mk = max(0.0, float(params.get("comp1_makeup_db", 0.4)))
            filters.append(
                f"acompressor=threshold={c1_th:.1f}dB:ratio={c1_r:.2f}:attack={c1_atk:.1f}:release={c1_rel:.1f}:makeup={c1_mk:.2f}dB"
            )
        if comp_mode == "dual":
            c2_th = float(params.get("comp2_threshold_db", -21.0))
            c2_r = float(params.get("comp2_ratio", 1.8))
            c2_atk = max(1.0, float(params.get("comp2_attack_ms", 24.0)))
            c2_rel = max(20.0, float(params.get("comp2_release_ms", 240.0)))
            c2_mk = max(0.0, float(params.get("comp2_makeup_db", 0.6)))
            filters.append(
                f"acompressor=threshold={c2_th:.1f}dB:ratio={c2_r:.2f}:attack={c2_atk:.1f}:release={c2_rel:.1f}:makeup={c2_mk:.2f}dB"
            )
        out_gain_db = float(params.get("output_gain_db", 0.0))
        if abs(out_gain_db) > 0.05:
            filters.append(f"volume={out_gain_db:+.2f}dB")

        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(in_wav),
                "-af",
                ",".join(filters),
                "-c:a",
                "pcm_f32le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(out_wav),
            ],
            check=True,
        )
        mud_s = f" | mud={mud_db:+.1f}dB@{mud_hz:.0f}" if abs(mud_db) > 0.05 else ""
        nas_s = f" | nasal={nasal_db:+.1f}dB@{nasal_hz:.0f}" if abs(nasal_db) > 0.05 else ""
        ext_s = f" | extra={len(extra_bands)}" if extra_bands else ""
        print(
            f"[*] [DSP: vocal_eq_dynamics] HP={hp_hz:.0f}Hz | warm={warm_db:+.1f}dB@{warm_hz:.0f}{mud_s}{nas_s} | "
            f"pres={pres_db:+.1f}dB@{pres_hz:.0f} | air={air_db:+.1f}dB{ext_s} | deess={deesser_i:.2f} | comp={comp_mode}"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("studio_reverb_send")
class StudioReverbSendNode(DspNodePlugin):
    """Abbey Road 并联空间混响 Aux Send（支持卷积 IR / 算法混响、BPM 预延迟对齐与人声侧链 Ducking）"""

    description = "并联空间混响发送 (卷积 IR / pedalboard.Reverb + BPM Pre-Delay + HPF/LPF + 侧链 Ducking)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, fftconvolve, sosfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_reverb.wav"

        wet_level = float(params.get("wet_level", 0.18))
        if wet_level <= 0.001:
            shutil.copy2(in_wav, out_wav)
            return {
                **inputs,
                "dry_vocal_wav": inputs.get("dry_vocal_wav") or in_wav,
                "vocal_wav": out_wav,
                "reverb_pre_delay_ms": 0.0,
            }

        engine = str(params.get("engine", "convolution" if (params.get("ir_preset") or params.get("ir_path")) else "algorithmic")).lower()
        raw_pre_delay = params.get("pre_delay_ms", 30.0)
        pre_delay_ms = _resolve_bpm_ms(ctx, raw_pre_delay, default_ms=30.0)
        max_auto_pre_delay_ms = float(params.get("max_auto_pre_delay_ms", 45.0))
        if isinstance(raw_pre_delay, str) and raw_pre_delay.startswith("auto_bpm_") and max_auto_pre_delay_ms > 0:
            # 慢歌 1/32 音符常高达 95-130ms，会导致混响与人声干湿脱节（贴片感）；自动按 2 的幂次折半锁入贴耳节奏同步甜区
            while pre_delay_ms > max_auto_pre_delay_ms and pre_delay_ms > 15.0:
                pre_delay_ms *= 0.5
        hp_hz = float(params.get("hp_hz", 220.0))
        lp_hz = float(params.get("lp_hz", 5500.0))
        duck_enabled = bool(params.get("duck_enabled", False))
        duck_depth_db = float(params.get("duck_depth_db", 2.5))
        duck_atk_ms = float(params.get("duck_attack_ms", 15.0))
        duck_rel_ms = float(params.get("duck_release_ms", 220.0))
        wet_mid_cut_db = max(0.0, min(float(params.get("wet_mid_cut_db", 2.0)), 9.0))
        preserve_tail_sec = max(0.0, min(float(params.get("preserve_tail_sec", 0.0)), 4.0))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        orig_n = audio.shape[0]
        tail_pad = int(round(preserve_tail_sec * sr))
        if tail_pad > 0:
            audio = np.vstack([audio, np.zeros((tail_pad, audio.shape[1]), dtype=np.float32)])
        ch_first = np.ascontiguousarray(audio.T, dtype=np.float32)

        if engine == "convolution":
            ir_preset = str(params.get("ir_preset", "vocal_plate"))
            ir_path = params.get("ir_path")
            rt60_ov = params.get("rt60_sec")
            ir, ir_tag = load_or_synthesize_ir(
                ir_preset=ir_preset,
                ir_path=ir_path,
                sr=sr,
                rt60_override=float(rt60_ov) if rt60_ov is not None else None,
            )
            # 对输入到混响总线的干声做 Abbey Road 高低切后再与立体声 IR 卷积（支持 preserve_tail_sec 保留结尾自然尾音）
            nyq = sr * 0.5
            send_sig = ch_first[:, :orig_n].copy()
            if 20.0 < hp_hz < nyq * 0.5:
                send_sig = sosfilt(butter(2, hp_hz / nyq, btype="high", output="sos"), send_sig, axis=1).astype(np.float32)
            if hp_hz < lp_hz < nyq * 0.95:
                send_sig = sosfilt(butter(2, lp_hz / nyq, btype="low", output="sos"), send_sig, axis=1).astype(np.float32)
            out_n = ch_first.shape[1]
            wet_l_full = fftconvolve(send_sig[0], ir[:, 0], mode="full")
            wet_r_full = fftconvolve(send_sig[1], ir[:, 1], mode="full")
            wet_l = np.zeros(out_n, dtype=np.float32)
            wet_r = np.zeros(out_n, dtype=np.float32)
            copy_n = min(out_n, len(wet_l_full))
            wet_l[:copy_n] = wet_l_full[:copy_n]
            wet_r[:copy_n] = wet_r_full[:copy_n]
            if tail_pad > 0:
                fade_tail = min(tail_pad, int(sr * 0.12))
                if fade_tail > 1:
                    ramp_out = np.linspace(1.0, 0.0, fade_tail, dtype=np.float32)
                    wet_l[-fade_tail:] *= ramp_out
                    wet_r[-fade_tail:] *= ramp_out
            wet = np.stack([wet_l, wet_r], axis=0).astype(np.float32)
            mode_info = f"conv({ir_tag})"
        else:
            from pedalboard import HighpassFilter, LowpassFilter, Pedalboard, Reverb

            room_size = float(params.get("room_size", 0.62))
            damping = float(params.get("damping", 0.65))
            width = float(params.get("width", 0.88))
            pre_board = Pedalboard(
                [
                    HighpassFilter(cutoff_frequency_hz=hp_hz),
                    LowpassFilter(cutoff_frequency_hz=lp_hz),
                ]
            )
            send_sig = pre_board(ch_first, sr)
            rev_board = Pedalboard(
                [
                    Reverb(room_size=room_size, damping=damping, wet_level=1.0, dry_level=0.0, width=width),
                ]
            )
            wet = rev_board(send_sig, sr)
            # Freeverb 稳态积分增益随 room_size 增大显著高于 1.0，校准基准 RMS 防止湿声失控
            s_rms = float(np.sqrt(np.mean(send_sig ** 2))) + 1e-9
            w_rms = float(np.sqrt(np.mean(wet ** 2))) + 1e-9
            if w_rms > s_rms * 1.05:
                wet = (wet * (s_rms / w_rms)).astype(np.float32)
            mode_info = f"algo(room={room_size:.2f},damp={damping:.2f})"

        # M/S 湿声塑形：衰减正中 Mid 湿声为居中干声让位，保留两侧立体声空间包围感
        if wet_mid_cut_db > 0.05 and wet.shape[0] >= 2:
            w_mid = 0.5 * (wet[0] + wet[1]) * float(10.0 ** (-wet_mid_cut_db / 20.0))
            w_side = 0.5 * (wet[0] - wet[1])
            wet = np.stack([w_mid + w_side, w_mid - w_side], axis=0).astype(np.float32)

        delay_samples = max(0, int(round(sr * pre_delay_ms / 1000.0)))
        if 0 < delay_samples < wet.shape[1]:
            wet_delayed = np.zeros_like(wet)
            wet_delayed[:, delay_samples:] = wet[:, :-delay_samples]
        else:
            wet_delayed = wet

        if duck_enabled:
            wet_delayed = _apply_wet_ducking(
                ch_first,
                wet_delayed,
                sr=sr,
                duck_depth_db=duck_depth_db,
                attack_ms=duck_atk_ms,
                release_ms=duck_rel_ms,
            )

        scaled_wet = wet_delayed * wet_level
        dry_rms_all = float(np.sqrt(np.mean(ch_first ** 2))) + 1e-9
        wet_rms_all = float(np.sqrt(np.mean(scaled_wet ** 2))) + 1e-9
        actual_wd_db = float(20.0 * np.log10(wet_rms_all / dry_rms_all))

        mixed = (ch_first + scaled_wet).T.astype(np.float32)
        sf.write(str(out_wav), mixed, sr, subtype="FLOAT")
        duck_str = f" | duck=-{duck_depth_db:.1f}dB" if duck_enabled else ""
        mid_str = f" | wet_mid=-{wet_mid_cut_db:.1f}dB" if wet_mid_cut_db > 0.05 else ""
        print(
            f"[*] [DSP: studio_reverb_send] {mode_info} | wet={wet_level:.2f} (actual W/D={actual_wd_db:+.1f}dB) | "
            f"predelay={pre_delay_ms:.0f}ms | {hp_hz:.0f}-{lp_hz:.0f}Hz{mid_str}{duck_str}"
        )
        return {
            **inputs,
            "dry_vocal_wav": inputs.get("dry_vocal_wav") or in_wav,
            "vocal_wav": out_wav,
            "reverb_pre_delay_ms": round(pre_delay_ms, 3),
        }


@DSP_NODES.register("tube_warmth")
class TubeWarmthNode(DspNodePlugin):
    """电子管/磁带模拟偶次谐波润色节点（专治 40kHz HiFi-GAN 干涩颗粒感，增加模拟丝滑厚度）"""

    description = "电子管偶次谐波温润饱和 + 高频柔化滚降 (drive / bias / mix / lp_hz)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_tube_warmth.wav"

        drive = float(params.get("drive", 1.8))
        bias = float(params.get("bias", 0.08))
        mix = float(params.get("mix", 0.25))
        lp_hz = float(params.get("lp_hz", 7500.0))
        oversample = int(params.get("oversample", 2))
        if oversample not in (1, 2, 4):
            oversample = 2

        if mix <= 0.001:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)

        # 2x/4x 超采样非对称 tanh 软削波：产生温暖偶次谐波同时大幅抑制高频齿音区的混叠毛刺
        if oversample > 1 and len(audio) >= 32:
            from scipy.signal import resample_poly

            up = resample_poly(audio, oversample, 1, axis=0).astype(np.float32)
            sat_up = (np.tanh(up * drive + bias) - np.tanh(bias)) / max(drive, 1.0)
            sat = resample_poly(sat_up, 1, oversample, axis=0)[: len(audio)].astype(np.float32)
            if len(sat) < len(audio):
                sat = np.vstack([sat, np.zeros((len(audio) - len(sat), sat.shape[1]), dtype=np.float32)])
        else:
            sat = (np.tanh(audio * drive + bias) - np.tanh(bias)) / max(drive, 1.0)

        # 对饱和湿声轨做柔和高频滚降，避免高次谐波发刺
        nyq = sr * 0.5
        if 500.0 < lp_hz < nyq * 0.95:
            sos = butter(2, lp_hz / nyq, btype="low", output="sos")
            sat = sosfiltfilt(sos, sat, axis=0).astype(np.float32)

        # 能量对齐，避免染色导致整体响度漂移
        dry_rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-9
        sat_rms = float(np.sqrt(np.mean(sat ** 2))) + 1e-9
        sat = sat * (dry_rms / sat_rms)

        out = (audio * (1.0 - mix) + sat * mix).astype(np.float32)
        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        print(
            f"[*] [DSP: tube_warmth] drive={drive:.2f} | bias={bias:.2f} | mix={mix:.2f} | "
            f"lp={lp_hz:.0f}Hz | os={oversample}x"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("stereo_delay_send")
class StereoDelaySendNode(DspNodePlugin):
    """柔和滤波立体声 Delay Aux Send（增加抒情慢歌尾音的空气包裹感）"""

    description = "带高低切滤波的并联立体声 Delay 发送 (pedalboard.Delay)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_delay.wav"

        wet_level = float(params.get("wet_level", 0.06))
        if wet_level <= 0.001:
            shutil.copy2(in_wav, out_wav)
            return {
                **inputs,
                "dry_vocal_wav": inputs.get("dry_vocal_wav") or in_wav,
                "vocal_wav": out_wav,
            }

        mode = str(params.get("mode", "mono")).lower()
        delay_ms = _resolve_bpm_ms(ctx, params.get("delay_ms", 240.0), default_ms=240.0)
        delay_l_ms = _resolve_bpm_ms(ctx, params.get("delay_left_ms", delay_ms), default_ms=delay_ms)
        delay_r_ms = _resolve_bpm_ms(
            ctx,
            params.get("delay_right_ms", delay_ms * 1.5 if mode == "dual" else delay_l_ms),
            default_ms=delay_ms * 1.5 if mode == "dual" else delay_l_ms,
        )
        feedback = float(np.clip(params.get("feedback", 0.18), 0.0, 0.82))
        hp_hz = float(params.get("hp_hz", 300.0))
        lp_hz = float(params.get("lp_hz", 3800.0))
        duck_enabled = bool(params.get("duck_enabled", False))
        duck_depth_db = float(params.get("duck_depth_db", 2.5))
        duck_atk_ms = float(params.get("duck_attack_ms", 15.0))
        duck_rel_ms = float(params.get("duck_release_ms", 220.0))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        ch_first = np.ascontiguousarray(audio.T, dtype=np.float32)

        if mode in ("dual", "pingpong"):
            from scipy.signal import butter, sosfilt

            nyq = sr * 0.5
            send_sig = ch_first.copy()
            if 20.0 < hp_hz < nyq * 0.5:
                send_sig = sosfilt(butter(2, hp_hz / nyq, btype="high", output="sos"), send_sig, axis=1).astype(np.float32)
            if hp_hz < lp_hz < nyq * 0.95:
                send_sig = sosfilt(butter(2, lp_hz / nyq, btype="low", output="sos"), send_sig, axis=1).astype(np.float32)

            n_samp = send_sig.shape[1]
            d_l = max(1, int(round(sr * delay_l_ms / 1000.0)))
            d_r = max(1, int(round(sr * delay_r_ms / 1000.0)))
            wet_l = np.zeros(n_samp, dtype=np.float32)
            wet_r = np.zeros(n_samp, dtype=np.float32)

            if mode == "dual":
                # 独立左右延迟（例如左 1/8、右 1/8D），逐次叠加反馈回声至 -60dB 以下
                for ch_idx, (d_step, out_arr) in enumerate(((d_l, wet_l), (d_r, wet_r))):
                    tap_gain = 1.0
                    offset = d_step
                    while offset < n_samp and tap_gain > 1e-3:
                        out_arr[offset:] += send_sig[ch_idx, : n_samp - offset] * tap_gain
                        tap_gain *= feedback
                        offset += d_step
                        if feedback <= 1e-4:
                            break
            else:
                # 真乒乓延迟：单声道发送先落左声道 (d_l)，再弹右声道 (+d_r)，交替衰减
                mono_send = 0.5 * (send_sig[0] + send_sig[1])
                tap_gain = 1.0
                offset = d_l
                to_left = True
                while offset < n_samp and tap_gain > 1e-3:
                    if to_left:
                        wet_l[offset:] += mono_send[: n_samp - offset] * tap_gain
                        offset += d_r
                    else:
                        wet_r[offset:] += mono_send[: n_samp - offset] * tap_gain
                        offset += d_l
                    tap_gain *= feedback
                    to_left = not to_left
                    if feedback <= 1e-4:
                        break
            wet = np.stack([wet_l, wet_r], axis=0).astype(np.float32)
            mode_tag = f"{mode}(L={delay_l_ms:.0f}ms,R={delay_r_ms:.0f}ms)"
        else:
            from pedalboard import Delay, HighpassFilter, LowpassFilter, Pedalboard

            board = Pedalboard(
                [
                    HighpassFilter(cutoff_frequency_hz=hp_hz),
                    LowpassFilter(cutoff_frequency_hz=lp_hz),
                    Delay(delay_seconds=delay_ms / 1000.0, feedback=feedback, mix=1.0),
                ]
            )
            wet = board(ch_first, sr)
            mode_tag = f"mono({delay_ms:.0f}ms)"

        if duck_enabled:
            wet = _apply_wet_ducking(
                ch_first,
                wet,
                sr=sr,
                duck_depth_db=duck_depth_db,
                attack_ms=duck_atk_ms,
                release_ms=duck_rel_ms,
            )
        mixed = (ch_first + wet * wet_level).T.astype(np.float32)
        sf.write(str(out_wav), mixed, sr, subtype="FLOAT")
        duck_str = f" | duck=-{duck_depth_db:.1f}dB" if duck_enabled else ""
        print(f"[*] [DSP: stereo_delay_send] {mode_tag} | fb={feedback:.2f} | wet={wet_level:.2f}{duck_str}")
        return {
            **inputs,
            "dry_vocal_wav": inputs.get("dry_vocal_wav") or in_wav,
            "vocal_wav": out_wav,
        }


@DSP_NODES.register("dynamic_deesser")
class DynamicDeEsserNode(DspNodePlugin):
    """自适应扫频动态去齿音节点（支持音量无关相对能量比门限，轻唱尾声与高潮强混全覆盖）"""

    description = "自适应扫频动态去齿音 (支持 hybrid/relative/absolute 相对能量比门限，防止轻唱齿音漏网)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_deesser.wav"

        threshold_db = float(params.get("threshold_db", -22.0))
        threshold_mode = str(params.get("threshold_mode", "hybrid")).strip().lower()
        rel_threshold_db = float(params.get("relative_threshold_db", -11.5))
        noise_floor_db = float(params.get("noise_floor_db", -52.0))
        ratio = max(1.2, float(params.get("ratio", 3.0)))
        max_red_db = -abs(float(params.get("max_reduction_db", -4.0)))
        bw_hz = float(params.get("bandwidth_hz", 2600.0))
        atk_ms = float(params.get("attack_ms", 3.0))
        rel_ms = float(params.get("release_ms", 45.0))
        center_cfg = params.get("center_hz", "auto")

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        nyq = sr * 0.5
        if nyq <= 10000.0 or len(audio) < 1024:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        mono = audio.mean(axis=1)
        if isinstance(center_cfg, (int, float)):
            center_hz = float(center_cfg)
        else:
            # 在全曲人声活跃帧上做分帧平均功率谱 (Welch PSD) 扫描 5800-9200Hz 齿音主峰，避免前 20s 静音或单帧窄带毛刺误判
            from scipy.ndimage import uniform_filter1d

            n_fft = 2048
            hop_scan = 512
            if len(mono) >= n_fft:
                n_frames = (len(mono) - n_fft) // hop_scan + 1
                frames = np.lib.stride_tricks.as_strided(
                    mono,
                    shape=(n_frames, n_fft),
                    strides=(mono.strides[0] * hop_scan, mono.strides[0]),
                )
                f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
                act = f_rms >= max(float(np.percentile(f_rms, 85)) * 0.15, 0.005)
                sel = frames[act] if int(act.sum()) >= 5 else frames
                win = np.hanning(n_fft).astype(np.float32)
                psd = np.mean(np.abs(np.fft.rfft(sel * win[None, :], axis=1)) ** 2, axis=0)
                psd_smooth = uniform_filter1d(psd, size=5)
                freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
                mask = (freqs >= 5800.0) & (freqs <= 9200.0)
                center_hz = float(freqs[mask][int(np.argmax(psd_smooth[mask]))]) if np.any(mask) else 7200.0
            else:
                center_hz = 7200.0

        lo_hz = max(4500.0, center_hz - bw_hz * 0.5)
        hi_hz = min(nyq * 0.92, center_hz + bw_hz * 0.5)
        sos = butter(2, [lo_hz / nyq, hi_hz / nyq], btype="band", output="sos")
        sib_band = sosfiltfilt(sos, audio, axis=0).astype(np.float32)

        # 快速包络追踪（5ms 步长）计算动态齿音衰减曲线（支持音量无关相对能量比门限）
        hop = max(1, int(round(sr * 0.005)))
        sib_m = sib_band.mean(axis=1)
        nf = max(1, len(sib_m) // hop)
        sib_rms = np.sqrt(np.mean(sib_m[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        full_rms = np.sqrt(np.mean(mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        sib_db = 20.0 * np.log10(sib_rms + 1e-9)
        full_db = 20.0 * np.log10(full_rms + 1e-9)

        abs_over = np.maximum(0.0, sib_db - threshold_db)
        rel_ratio_db = sib_db - full_db
        rel_over = np.where(full_db >= noise_floor_db, np.maximum(0.0, rel_ratio_db - rel_threshold_db), 0.0)

        if threshold_mode == "absolute":
            over_db = abs_over
        elif threshold_mode == "relative":
            over_db = rel_over
        else:
            # hybrid: 兼顾高潮绝对能量封顶与低音量轻唱相对比例防漏网
            over_db = np.maximum(abs_over, rel_over)

        target_red = np.maximum(max_red_db, -over_db * (1.0 - 1.0 / ratio)).astype(np.float32)

        a_c = float(np.exp(-5.0 / max(atk_ms, 0.5)))
        r_c = float(np.exp(-5.0 / max(rel_ms, 5.0)))
        smooth_red = np.zeros_like(target_red)
        cur = 0.0
        for i in range(nf):
            x = float(target_red[i])
            coef = a_c if x < cur else r_c
            cur = coef * cur + (1.0 - coef) * x
            smooth_red[i] = cur

        t_f = (np.arange(nf, dtype=np.float32) + 0.5) * hop
        red_s = np.interp(np.arange(len(audio), dtype=np.float32), t_f, smooth_red).astype(np.float32)
        gain_s = (10.0 ** (red_s / 20.0)).astype(np.float32)

        # 仅衰减齿音频带，非齿音频段（含基干与超高频空气感）保持完全无损
        out = (audio - sib_band * (1.0 - gain_s[:, None])).astype(np.float32)
        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        min_red = float(np.min(smooth_red)) if len(smooth_red) else 0.0
        print(
            f"[*] [DSP: dynamic_deesser] mode={threshold_mode} | center={center_hz:.0f}Hz ({lo_hz:.0f}-{hi_hz:.0f}Hz) | "
            f"th={threshold_db:.1f}dB rel_th={rel_threshold_db:.1f}dB | max_red={max_red_db:.1f}dB | applied_peak={min_red:.2f}dB"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("breath_controller")
class BreathControllerNode(DspNodePlugin):
    """自然气口柔和衰减节点（定量衰减 -12~-24dB 换气声而非硬切静音，可选回混原唱纯净 aspiration.wav）"""

    description = "自然气口柔和衰减与可选原声呼吸回混 (reduction_db / hi_lo_ratio / aspiration_reblend_db)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_breath_ctrl.wav"

        reduction_db = -abs(float(params.get("reduction_db", -14.0)))
        min_rms = float(params.get("min_rms", 0.003))
        max_rel_ratio = float(params.get("max_rel_to_p85", 0.55))
        hi_lo_ratio = float(params.get("hi_lo_ratio", 1.15))
        min_zcr = float(params.get("min_zcr", 0.08))
        atk_ms = float(params.get("attack_ms", 12.0))
        rel_ms = float(params.get("release_ms", 80.0))
        reblend_db = params.get("aspiration_reblend_db")

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        nyq = sr * 0.5
        if len(audio) < 1024 or nyq <= 5000.0:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        mono = audio.mean(axis=1)
        sos_hi = butter(2, [1800.0 / nyq, min(9000.0, nyq * 0.9) / nyq], btype="band", output="sos")
        sos_lo = butter(2, [80.0 / nyq, 650.0 / nyq], btype="band", output="sos")
        y_hi = sosfilt(sos_hi, mono).astype(np.float32)
        y_lo = sosfilt(sos_lo, mono).astype(np.float32)

        hop = max(1, int(round(sr * 0.01)))  # 10ms
        nf = max(1, len(mono) // hop)
        m_blk = mono[: nf * hop].reshape(nf, hop)
        full_rms = np.sqrt(np.mean(m_blk ** 2, axis=1) + 1e-12)
        hi_rms = np.sqrt(np.mean(y_hi[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        lo_rms = np.sqrt(np.mean(y_lo[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        zcr = np.mean(np.abs(np.diff(np.signbit(m_blk).astype(np.int8), axis=1)), axis=1)

        p85 = float(np.percentile(full_rms, 85))
        max_breath_rms = max(p85 * max_rel_ratio, 0.02)
        # 严格识别非浊音气口：中低电平 + 高频气流压倒基频低频 + 较高过零率（绝不误伤柔和元音！）
        is_breath = (
            (full_rms >= min_rms)
            & (full_rms <= max_breath_rms)
            & (hi_rms > lo_rms * hi_lo_ratio)
            & (zcr >= min_zcr)
        )

        target_db = np.where(is_breath, reduction_db, 0.0).astype(np.float32)
        a_c = float(np.exp(-10.0 / max(atk_ms, 1.0)))
        r_c = float(np.exp(-10.0 / max(rel_ms, 5.0)))
        smooth_db = np.zeros_like(target_db)
        cur = 0.0
        for i in range(nf):
            x = float(target_db[i])
            c = a_c if x < cur else r_c
            cur = c * cur + (1.0 - c) * x
            smooth_db[i] = cur

        t_f = (np.arange(nf, dtype=np.float32) + 0.5) * hop
        db_s = np.interp(np.arange(len(audio), dtype=np.float32), t_f, smooth_db).astype(np.float32)
        gain_s = (10.0 ** (db_s / 20.0)).astype(np.float32)
        out = (audio * gain_s[:, None]).astype(np.float32)

        # 若存在 prep 分离出的纯净原唱气口轨 aspiration.wav 且配置了回混电平，则平滑回混自然呼吸
        asp_wav = ctx.job_dir / "aspiration.wav"
        reblend_info = ""
        if reblend_db is not None and asp_wav.is_file():
            ay, asr = sf.read(str(asp_wav), dtype="float32")
            if ay.ndim == 1:
                ay = np.stack([ay, ay], axis=1)
            if asr == sr and len(ay) > 0:
                na = min(len(out), len(ay))
                out[:na] += ay[:na, : out.shape[1]] * float(10.0 ** (float(reblend_db) / 20.0))
                reblend_info = f" | asp_reblend={float(reblend_db):+.1f}dB"

        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        breath_pct = float(np.mean(is_breath) * 100.0)
        print(
            f"[*] [DSP: breath_controller] detected={breath_pct:.1f}% | red={reduction_db:.1f}dB{reblend_info}"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("parallel_vocal_crush")
class ParallelVocalCrushNode(DspNodePlugin):
    """录音室并行重压缩 + 胸声谐波增厚节点（1176 风格 180-1600Hz 零相位带通防梳状滤波，严避 2k-5kHz AI 金属毛刺区）"""

    description = "中低频胸声并行重压缩增厚 (默认 180-1600Hz / drive=1.25 / mix=0.12)，严避 2k-5kHz 毛刺雷区"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, resample_poly, sosfiltfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_parallel_crush.wav"

        mix = max(0.0, min(1.0, float(params.get("mix", 0.12))))
        if mix <= 0.001:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        hp_hz = max(40.0, float(params.get("hp_hz", 180.0)))
        lp_hz = float(params.get("lp_hz", 1600.0))
        threshold_db = float(params.get("threshold_db", -24.0))
        ratio = max(1.0, float(params.get("ratio", 6.0)))
        attack_ms = max(0.5, float(params.get("attack_ms", 4.0)))
        release_ms = max(15.0, float(params.get("release_ms", 85.0)))
        drive = max(1.0, float(params.get("drive", 1.25)))
        bias = float(params.get("bias", 0.05))
        oversample = int(params.get("oversample", 2))
        makeup_db = float(params.get("makeup_db", 6.0))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        n_samples = len(audio)
        nyq = sr * 0.5
        if n_samples < 64 or nyq <= hp_hz * 1.5:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        # 1. 零相位带通聚焦胸声与基干区（防止并行叠回时产生相位梳状滤波，同时天然避开 6-9kHz 齿音区）
        lo_n = max(1e-4, min(hp_hz / nyq, 0.90))
        hi_n = max(lo_n + 0.02, min(lp_hz / nyq, 0.95))
        sos_bp = butter(2, [lo_n, hi_n], btype="band", output="sos")
        padlen = min(n_samples - 1, 3 * (2 * len(sos_bp) + 1))
        branch = sosfiltfilt(sos_bp, audio.astype(np.float64), axis=0, padlen=padlen).astype(np.float32)

        # 2. 1176 风格快启动重压缩（2ms 细帧包络）
        hop = max(1, int(round(sr * 0.002)))
        nf = max(1, n_samples // hop)
        mono_b = branch[: nf * hop].mean(axis=1).reshape(nf, hop)
        frame_rms = np.sqrt(np.mean(mono_b ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(frame_rms + 1e-9)

        over_db = np.maximum(0.0, frame_db - threshold_db)
        target_gr = -over_db * (1.0 - 1.0 / ratio)

        frame_ms = (hop / float(sr)) * 1000.0
        a_c = float(np.exp(-frame_ms / attack_ms))
        r_c = float(np.exp(-frame_ms / release_ms))
        smooth_gr = np.zeros(nf, dtype=np.float32)
        cur = 0.0
        for i in range(nf):
            x = float(target_gr[i])
            c = a_c if x < cur else r_c
            cur = c * cur + (1.0 - c) * x
            smooth_gr[i] = cur

        t_f = (np.arange(nf, dtype=np.float32) + 0.5) * hop
        gr_s = np.interp(np.arange(n_samples, dtype=np.float32), t_f, smooth_gr).astype(np.float32)
        comp_gain = (10.0 ** ((gr_s + makeup_db) / 20.0)).astype(np.float32)
        crushed = (branch * comp_gain[:, None]).astype(np.float32)

        # 3. 抗混叠超采样偶次谐波饱和（给高音长音补温暖厚度与颗粒张力）
        if drive > 1.01 or abs(bias) > 1e-4:
            os_fac = oversample if oversample in (1, 2, 4) else 2
            work = resample_poly(crushed, os_fac, 1, axis=0).astype(np.float32) if os_fac > 1 else crushed
            norm_fac = float(np.tanh(drive)) + 1e-9
            sat = (np.tanh(work * drive + bias) - float(np.tanh(bias))) / norm_fac
            if os_fac > 1:
                sat = resample_poly(sat, 1, os_fac, axis=0).astype(np.float32)[:n_samples]
            # 再次零相位低通压制饱和后溢出到 6kHz 以上的高频毛刺
            sos_lp = butter(2, hi_n, btype="low", output="sos")
            pad_lp = min(len(sat) - 1, 3 * (2 * len(sos_lp) + 1))
            crushed = sosfiltfilt(sos_lp, sat.astype(np.float64), axis=0, padlen=pad_lp).astype(np.float32)

        # 匹配干湿支路活跃 RMS 防止 makeup 过猛破坏电平，再按 mix 并行叠加
        dry_rms = float(np.sqrt(np.mean(audio ** 2))) + 1e-9
        wet_rms = float(np.sqrt(np.mean(crushed ** 2))) + 1e-9
        if wet_rms > dry_rms * 1.6:
            crushed = crushed * (dry_rms * 1.6 / wet_rms)

        out = (audio + crushed * mix).astype(np.float32)
        # 极轻柔防削波保护（仅在超过 0.96 时起效）
        peak = float(np.max(np.abs(out)))
        if peak > 0.96:
            out = (out * (0.96 / peak)).astype(np.float32)

        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        min_gr = float(np.min(smooth_gr)) if len(smooth_gr) else 0.0
        print(
            f"[*] [DSP: parallel_vocal_crush] {hp_hz:.0f}-{lp_hz:.0f}Hz | "
            f"th={threshold_db:.1f}dB ratio={ratio:.1f}:1 (peak_GR={min_gr:.1f}dB) | "
            f"drive={drive:.2f} | mix={mix:.2f}"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("dynamic_resonance_tamer")
class DynamicResonanceTamerNode(DspNodePlugin):
    """
    自适应频谱共振刺耳峰抑制节点（Soothe2 / DyERS 原理，零相位 WOLA STFT）：
    仅在心理声学疲劳带（默认 2000-6200Hz）通过局部中值包络差分精准捕捉高出基底的窄带刺耳尖峰与声码器金属颗粒，
    动态柔和削峰并 100% 保留原始相位与宽带摇滚张力。
    """

    description = "Soothe2/DyERS 级自适应频谱共振抑制 (2.0-6.2kHz 窄带刺耳峰动态柔压，零相位保真)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.ndimage import median_filter, uniform_filter1d
        from scipy.signal import istft, stft

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_resonance_tamer.wav"

        depth = max(0.0, min(1.0, float(params.get("depth", 0.55))))
        max_red_db = -abs(float(params.get("max_reduction_db", -3.5)))
        if depth <= 1e-4 or abs(max_red_db) <= 0.05:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        low_hz = max(400.0, float(params.get("low_hz", 2000.0)))
        high_hz = float(params.get("high_hz", 6200.0))
        threshold_db = max(1.0, float(params.get("threshold_db", 4.5)))
        sharpness_bins = max(5, int(params.get("sharpness_bins", 13)))
        if sharpness_bins % 2 == 0:
            sharpness_bins += 1
        freq_smooth_bins = max(1, int(params.get("freq_smooth_bins", 3)))
        attack_ms = max(1.0, float(params.get("attack_ms", 8.0)))
        release_ms = max(10.0, float(params.get("release_ms", 65.0)))
        noise_floor_db = float(params.get("noise_floor_db", -52.0))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        n_samples = len(audio)
        n_fft = 2048
        hop = 512
        if n_samples < n_fft:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        nyq = sr * 0.5
        high_hz = min(high_hz, nyq * 0.92)
        if high_hz <= low_hz + 150.0:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        mono = audio.mean(axis=1).astype(np.float32)
        freqs, _t, Z_mono = stft(mono, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.abs(Z_mono)
        # 跨帧相干幅度平滑（~58ms）：抑制随机气声/白噪声的瑞利单帧起伏，仅精准狙击跨帧持续存在的真实刺耳共振峰
        detect_mag = uniform_filter1d(mag, size=5, axis=1, mode="nearest")
        mag_db = 20.0 * np.log10(detect_mag + 1e-7)

        # 局部中值 + 轻均滑估算抗尖峰拉偏的真实局部频谱基底包络
        local_med = median_filter(mag_db, size=(sharpness_bins, 1), mode="nearest")
        local_env = uniform_filter1d(local_med, size=5, axis=0, mode="nearest")

        # 仅在有效发声帧激活（低于静音底噪不削峰）
        frame_rms_db = 20.0 * np.log10(np.sqrt(np.mean(mag ** 2, axis=0) + 1e-12) + 1e-9)
        active_frames = (frame_rms_db >= noise_floor_db).astype(np.float32)

        # 平滑余弦过渡的目标频段权重（彻底避免带通硬边缘振铃）
        trans_hz = 250.0
        band_w = np.zeros_like(freqs, dtype=np.float32)
        for bi, f in enumerate(freqs):
            if low_hz <= f <= high_hz:
                band_w[bi] = 1.0
            elif low_hz - trans_hz < f < low_hz:
                band_w[bi] = 0.5 * (1.0 - np.cos(np.pi * (f - (low_hz - trans_hz)) / trans_hz))
            elif high_hz < f < high_hz + trans_hz:
                band_w[bi] = 0.5 * (1.0 + np.cos(np.pi * (f - high_hz) / trans_hz))

        excess_db = np.maximum(0.0, mag_db - local_env - threshold_db)
        target_red = np.maximum(max_red_db, -excess_db * depth * band_w[:, None]) * active_frames[None, :]

        # 时间轴 Attack/Release 平滑（每帧 ~11.6ms）
        frame_ms = (hop / float(sr)) * 1000.0
        a_c = float(np.exp(-frame_ms / attack_ms))
        r_c = float(np.exp(-frame_ms / release_ms))
        smooth_red = np.zeros_like(target_red, dtype=np.float32)
        cur = np.zeros(target_red.shape[0], dtype=np.float32)
        for ti in range(target_red.shape[1]):
            x = target_red[:, ti]
            coef = np.where(x < cur, a_c, r_c)
            cur = coef * cur + (1.0 - coef) * x
            smooth_red[:, ti] = cur

        if freq_smooth_bins > 1:
            smooth_red = uniform_filter1d(smooth_red, size=freq_smooth_bins, axis=0, mode="nearest")

        gain_mask = np.power(10.0, smooth_red / 20.0).astype(np.float32)

        # 对左右声道施加相同实数增益掩码（100% 保持立体声像与原始相位）
        out_chs = []
        for ch in range(audio.shape[1]):
            _, _, Z_ch = stft(audio[:, ch], fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
            _, y_ch = istft(Z_ch * gain_mask, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
            if len(y_ch) >= n_samples:
                y_ch = y_ch[:n_samples]
            else:
                y_ch = np.pad(y_ch, (0, n_samples - len(y_ch)))
            out_chs.append(y_ch.astype(np.float32))
        out = np.stack(out_chs, axis=1)

        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        peak_red = float(np.min(smooth_red)) if smooth_red.size else 0.0
        active_red = smooth_red[band_w > 0.5]
        mean_red = float(np.mean(active_red)) if active_red.size else 0.0
        print(
            f"[*] [DSP: dynamic_resonance_tamer] {low_hz:.0f}-{high_hz:.0f}Hz | "
            f"th={threshold_db:.1f}dB depth={depth:.2f} | peak_GR={peak_red:.2f}dB mean_GR={mean_red:.2f}dB"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("unvoiced_consonant_clarity")
class UnvoicedConsonantClarityNode(DspNodePlugin):
    """
    清辅音高频瞬态清晰度保护节点（语音学清浊音非周期解耦原则）：
    严格锁定原唱干声中纯清音瞬态帧（F0=0 / 低自相关周期性 + 高过零率 + 高低频能量比），
    绝不触碰任何带基频的浊音/元音（0 泄露原唱音色），温和补齐被扩散模型抹软的 3.2-8.8kHz 清辅音咬字清晰度。
    """

    description = "清辅音高频瞬态保护 (严格纯清音非周期门控，零原唱浊音泄露，修复高音快字吞字)"

    @staticmethod
    def _detect_unvoiced_mask(
        src_mono,
        sr: int,
        min_rms: float = 0.006,
        min_zcr: float = 0.15,
        min_hf_lf_ratio: float = 1.35,
        max_periodicity: float = 0.42,
    ):
        import numpy as np
        from scipy.ndimage import uniform_filter1d
        from scipy.signal import butter, sosfiltfilt

        n = len(src_mono)
        nyq = sr * 0.5
        hop = max(1, int(round(sr * 0.01)))
        win = max(hop * 2, int(round(sr * 0.02)))
        nf = max(1, n // hop)
        if nyq <= 9500.0 or n < win + 64:
            return np.zeros(n, dtype=np.float32), 0.0

        sos_lf = butter(2, [120.0 / nyq, 1500.0 / nyq], btype="band", output="sos")
        sos_hf = butter(2, [3200.0 / nyq, min(9000.0, nyq * 0.92) / nyq], btype="band", output="sos")
        lf = sosfiltfilt(sos_lf, src_mono).astype(np.float32)
        hf = sosfiltfilt(sos_hf, src_mono).astype(np.float32)

        lag_min = max(2, int(round(sr / 900.0)))
        lag_max = min(win - 2, int(round(sr / 75.0)))

        frame_mask = np.zeros(nf, dtype=np.float32)
        for i in range(nf):
            s0 = i * hop
            s1 = min(n, s0 + win)
            seg = src_mono[s0:s1]
            if len(seg) < lag_max + 2:
                continue
            rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
            if rms < min_rms:
                continue
            zcr = float(np.mean(seg[:-1] * seg[1:] < 0.0))
            if zcr < min_zcr:
                continue
            lf_seg = lf[s0:s1]
            hf_seg = hf[s0:s1]
            lf_e = float(np.sqrt(np.mean(lf_seg ** 2) + 1e-12))
            hf_e = float(np.sqrt(np.mean(hf_seg ** 2) + 1e-12))
            if (hf_e / (lf_e + 1e-9)) < min_hf_lf_ratio:
                continue

            # 归一化自相关周期性校验：只要存在声带周期振动（浊音/元音），立刻排除！
            lf_z = lf_seg - float(np.mean(lf_seg))
            denom = float(np.dot(lf_z, lf_z)) + 1e-12
            ac = np.correlate(lf_z, lf_z, mode="full")[len(lf_z) - 1 :]
            max_ac = float(np.max(ac[lag_min : min(lag_max, len(ac))])) / denom if lag_min < len(ac) else 0.0
            if max_ac <= max_periodicity:
                frame_mask[i] = 1.0

        uv_pct = float(np.mean(frame_mask > 0.5)) * 100.0
        # 15ms 极短柔和包络，避免瞬态爆音
        smooth_f = uniform_filter1d(frame_mask, size=3, mode="nearest")
        t_f = (np.arange(nf, dtype=np.float32) + 0.5) * hop
        mask_s = np.interp(np.arange(n, dtype=np.float32), t_f, smooth_f).astype(np.float32)
        return np.clip(mask_s, 0.0, 1.0), uv_pct

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_consonant_clarity.wav"

        max_boost_db = max(0.0, min(6.0, float(params.get("max_boost_db", 3.5))))
        reinject_mix = max(0.0, min(0.35, float(params.get("reinject_mix", 0.16))))
        if max_boost_db <= 0.05 and reinject_mix <= 1e-3:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        src_ref = None
        if params.get("source_wav"):
            cand = Path(str(params["source_wav"]))
            if cand.is_file():
                src_ref = cand
        if src_ref is None:
            for cand in (
                ctx.clean_vocals_wav,
                ctx.job_dir / "clean_vocals_for_vc.wav",
                ctx.job_dir / "vocals.wav",
                ctx.job_dir / "01_lead_dry.wav",
                ctx.job_dir / "01_lead_vocals.wav",
            ):
                if cand.is_file() and cand.stat().st_size > 10000:
                    src_ref = cand
                    break
        if src_ref is None:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        src_y, ssr = sf.read(str(src_ref), dtype="float32")
        src_m = src_y.mean(axis=1).astype(np.float32) if src_y.ndim > 1 else src_y.astype(np.float32)
        if ssr != sr:
            import librosa

            src_m = librosa.resample(src_m, orig_sr=ssr, target_sr=sr).astype(np.float32)

        n = len(audio)
        if len(src_m) >= n:
            src_m = src_m[:n]
        else:
            src_m = np.pad(src_m, (0, n - len(src_m)))

        nyq = sr * 0.5
        if nyq <= 9500.0 or n < 1024:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        uv_mask, uv_pct = self._detect_unvoiced_mask(
            src_m,
            sr=sr,
            min_rms=float(params.get("min_rms", 0.006)),
            min_zcr=float(params.get("min_zcr", 0.15)),
            min_hf_lf_ratio=float(params.get("min_hf_lf_ratio", 1.35)),
            max_periodicity=float(params.get("max_periodicity", 0.42)),
        )
        if float(np.max(uv_mask)) < 0.05:
            shutil.copy2(in_wav, out_wav)
            print("[*] [DSP: unvoiced_consonant_clarity] 未检测到显著纯清音瞬态，直通")
            return {**inputs, "vocal_wav": out_wav}

        # 提取 3.2-8.8kHz 口腔清辅音清晰度带通
        lo_hz = max(2500.0, float(params.get("clarity_low_hz", 3200.0)))
        hi_hz = min(nyq * 0.92, float(params.get("clarity_high_hz", 8800.0)))
        sos_c = butter(2, [lo_hz / nyq, hi_hz / nyq], btype="band", output="sos")
        voc_hf = sosfiltfilt(sos_c, audio, axis=0).astype(np.float32)
        src_hf = sosfiltfilt(sos_c, src_m).astype(np.float32)

        # 全曲活跃段响度对齐，防止原干声与转换干声参考电平不一致
        voc_m = audio.mean(axis=1)
        act_v = np.abs(voc_m) > 0.015
        act_s = np.abs(src_m) > 0.015
        if int(np.sum(act_v)) > 200 and int(np.sum(act_s)) > 200:
            lvl_scale = float(np.sqrt(np.mean(voc_m[act_v] ** 2))) / (float(np.sqrt(np.mean(src_m[act_s] ** 2))) + 1e-9)
            lvl_scale = float(np.clip(lvl_scale, 0.25, 4.0))
        else:
            lvl_scale = 1.0
        src_hf_aligned = src_hf * lvl_scale

        # 1) 逐 10ms 帧计算转换干声在清音瞬态中缺失的高频包络补齐增益（仅在变暗变糊时补，绝不过冲）
        hop = max(1, int(round(sr * 0.01)))
        nf = max(1, n // hop)
        vh_rms = np.sqrt(np.mean(voc_hf[: nf * hop].mean(axis=1).reshape(nf, hop) ** 2, axis=1) + 1e-12)
        sh_rms = np.sqrt(np.mean(src_hf_aligned[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        deficit_db = np.clip(20.0 * np.log10((sh_rms + 1e-6) / (vh_rms + 1e-6)), 0.0, max_boost_db)
        t_f = (np.arange(nf, dtype=np.float32) + 0.5) * hop
        boost_db_s = np.interp(np.arange(n, dtype=np.float32), t_f, deficit_db).astype(np.float32)
        boost_lin = (np.power(10.0, (boost_db_s * uv_mask) / 20.0) - 1.0).astype(np.float32)

        # 2) 仅在纯清音非周期瞬态窗内温和回补清晰度（boost + 极克制摩擦瞬态对齐）
        out = (
            audio
            + voc_hf * boost_lin[:, None]
            + (src_hf_aligned * uv_mask * reinject_mix)[:, None]
        ).astype(np.float32)

        peak = float(np.max(np.abs(out)))
        if peak > 0.97:
            out = (out * (0.97 / peak)).astype(np.float32)

        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        print(
            f"[*] [DSP: unvoiced_consonant_clarity] unvoiced={uv_pct:.2f}% | "
            f"{lo_hz:.0f}-{hi_hz:.0f}Hz | max_boost=+{max_boost_db:.1f}dB | reinject={reinject_mix:.2f}"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("vocal_stereo_doubler")
class VocalStereoDoublerNode(DspNodePlugin):
    """
    录音棚 ADT / Micro-Pitch 立体声微叠唱节点（纯翻唱角色自建宽声场厚度，零原唱残留）：
    采用左右非对称 Haas 微延迟（默认 13.5ms / 21.5ms）+ 非谐波正交慢速 LFO 调制（自然多普勒微失谐，无 FFT 金属味）
    + 280–4800Hz 零相位带通（避开低频浑浊与齿音双影）+ 高 Side/极低 Mid 注入（单声道合并几乎零梳状滤波）。
    作为空间效果发送层，透传 dry_vocal_wav 不污染声纹与干湿比审计。
    """

    description = "ADT 立体声微叠唱增厚（无原唱残留、单声道防梳状滤波，适合高复调歌曲关闭原唱和声后副歌补厚度）"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_doubler.wav"
        dry_ref = inputs.get("dry_vocal_wav") or in_wav

        wet_level = max(0.0, min(0.65, float(params.get("wet_level", 0.15))))
        if wet_level <= 1e-4:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "dry_vocal_wav": dry_ref, "vocal_wav": out_wav}

        delay_l_ms = max(5.0, min(40.0, float(params.get("delay_left_ms", 13.5))))
        delay_r_ms = max(5.0, min(45.0, float(params.get("delay_right_ms", 21.5))))
        mod_rate_hz = max(0.05, min(2.5, float(params.get("mod_rate_hz", 0.38))))
        mod_depth_ms = max(0.0, min(3.5, float(params.get("mod_depth_ms", 1.1))))
        hp_hz = max(80.0, float(params.get("hp_hz", 280.0)))
        lp_hz = float(params.get("lp_hz", 4800.0))
        mid_keep = max(0.0, min(0.6, float(params.get("mid_keep", 0.10))))
        duck_enabled = bool(params.get("duck_enabled", True))
        duck_depth_db = max(0.0, min(8.0, float(params.get("duck_depth_db", 2.5))))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        n = len(audio)
        nyq = sr * 0.5
        if n < 256 or nyq <= hp_hz * 1.5:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "dry_vocal_wav": dry_ref, "vocal_wav": out_wav}

        mono = audio.mean(axis=1).astype(np.float64)
        lo_n = max(1e-4, min(hp_hz / nyq, 0.85))
        hi_n = max(lo_n + 0.02, min(lp_hz / nyq, 0.92))
        sos_bp = butter(2, [lo_n, hi_n], btype="band", output="sos")
        padlen = min(n - 1, 3 * (2 * len(sos_bp) + 1))
        bp = sosfiltfilt(sos_bp, mono, padlen=padlen)

        idx = np.arange(n, dtype=np.float64)
        t = idx / float(sr)
        dl_samp = (delay_l_ms / 1000.0) * sr + (mod_depth_ms / 1000.0) * sr * np.sin(2.0 * np.pi * mod_rate_hz * t)
        dr_samp = (delay_r_ms / 1000.0) * sr + (mod_depth_ms / 1000.0) * sr * np.sin(
            2.0 * np.pi * (mod_rate_hz * 1.17) * t + 0.5 * np.pi
        )

        wl = np.interp(idx - dl_samp, idx, bp, left=0.0, right=0.0)
        wr = np.interp(idx - dr_samp, idx, bp, left=0.0, right=0.0)

        # 高 Side / 极低 Mid 注入：立体声宽阔丰满，单声道求和几乎零梳状滤波
        w_mid = 0.5 * (wl + wr) * mid_keep
        w_side = 0.5 * (wl - wr)
        wet = np.stack([w_mid + w_side, w_mid - w_side], axis=1).astype(np.float32)

        if duck_enabled and duck_depth_db > 0.05:
            hop = max(1, int(round(sr * 0.01)))
            nf = max(1, n // hop)
            env_f = np.sqrt(np.mean(mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
            p85 = max(float(np.percentile(env_f, 85)), 0.01)
            norm_e = np.clip((env_f - p85 * 0.15) / (p85 * 1.2 + 1e-6), 0.0, 1.0)
            a_c = float(np.exp(-10.0 / 12.0))
            r_c = float(np.exp(-10.0 / 140.0))
            sm = np.zeros(nf, dtype=np.float32)
            cur = 0.0
            for i_f in range(nf):
                x = float(norm_e[i_f])
                c = a_c if x > cur else r_c
                cur = c * cur + (1.0 - c) * x
                sm[i_f] = cur
            t_f = (np.arange(nf, dtype=np.float32) + 0.5) * hop
            duck_s = np.interp(np.arange(n, dtype=np.float32), t_f, sm).astype(np.float32)
            duck_lin = (10.0 ** (-duck_depth_db * duck_s / 20.0)).astype(np.float32)
            wet = wet * duck_lin[:, None]

        out = (audio + wet * wet_level).astype(np.float32)
        peak = float(np.max(np.abs(out)))
        if peak > 0.97:
            out = (out * (0.97 / peak)).astype(np.float32)

        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        print(
            f"[*] [DSP: vocal_stereo_doubler] L/R={delay_l_ms:.1f}/{delay_r_ms:.1f}ms "
            f"mod={mod_rate_hz:.2f}Hz/{mod_depth_ms:.1f}ms | {hp_hz:.0f}-{lp_hz:.0f}Hz | "
            f"mid_keep={mid_keep:.2f} | wet={wet_level:.2f}"
        )
        return {**inputs, "dry_vocal_wav": dry_ref, "vocal_wav": out_wav}


@DSP_NODES.register("hetero_double_track")
class HeteroDoubleTrackNode(DspNodePlugin):
    """副歌异源双轨叠唱节点（Top-1 主唱居中，Top-2 极左极右微延迟 + 微音差 + 轻微带通叠入，严格保留 dry_vocal_wav）。"""

    description = "副歌异源双轨叠唱 (Top-1 居中，Top-2 ±delay_ms / ±detune_cents / gain_db)"

    @staticmethod
    def _detune_fractional(sig, cents: float):
        import numpy as np

        if len(sig) == 0 or abs(cents) <= 1e-6:
            return sig.astype(np.float32, copy=True)
        ratio = float(2.0 ** (cents / 1200.0))
        n = len(sig)
        x = np.arange(n, dtype=np.float64)
        query = x * ratio
        return np.interp(query, x, sig.astype(np.float64), left=0.0, right=0.0).astype(np.float32)

    @staticmethod
    def _delay_samples(sig, delay_samp: int):
        import numpy as np

        if delay_samp <= 0 or len(sig) == 0:
            return sig.astype(np.float32, copy=True)
        out = np.zeros_like(sig, dtype=np.float32)
        if delay_samp < len(sig):
            out[delay_samp:] = sig[:-delay_samp]
        return out

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        from ..utils.audio import resample_audio

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_hetero_double.wav"
        dry_ref = inputs.get("dry_vocal_wav") or in_wav

        if not bool(params.get("enabled", True)):
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "dry_vocal_wav": dry_ref, "vocal_wav": out_wav}

        delay_ms = max(0.0, float(params.get("delay_ms", 12.0)))
        detune_cents = float(params.get("detune_cents", 4.0))
        gain_db = float(params.get("gain_db", -14.0))
        hp_hz = max(20.0, float(params.get("hp_hz", 220.0)))
        lp_hz = float(params.get("lp_hz", 6500.0))

        lead_y, sr = sf.read(str(in_wav), dtype="float32")
        if lead_y.ndim == 1:
            lead_st = np.stack([lead_y, lead_y], axis=1)
        elif lead_y.shape[1] >= 2:
            lead_st = np.ascontiguousarray(lead_y[:, :2], dtype=np.float32)
        else:
            lead_st = np.repeat(lead_y[:, :1], 2, axis=1).astype(np.float32)

        dbl_candidate = inputs.get("double_track_wav")
        dbl_path = Path(dbl_candidate) if dbl_candidate else in_wav
        used_hetero = False
        if dbl_path.is_file() and dbl_path != in_wav:
            dbl_y, dbl_sr = sf.read(str(dbl_path), dtype="float32")
            used_hetero = True
        else:
            dbl_y, dbl_sr = lead_y, sr

        dbl_mono = dbl_y.mean(axis=1).astype(np.float32) if dbl_y.ndim > 1 else dbl_y.astype(np.float32)
        if dbl_sr != sr:
            dbl_mono = resample_audio(dbl_mono, int(dbl_sr), int(sr))

        n = lead_st.shape[0]
        if len(dbl_mono) > n:
            dbl_mono = dbl_mono[:n]
        elif len(dbl_mono) < n:
            dbl_mono = np.pad(dbl_mono, (0, n - len(dbl_mono))).astype(np.float32)

        # 对叠唱声道做轻度零相位带通滤波，避开低频浑浊与刺耳齿音双影
        nyq = sr * 0.5
        bp = dbl_mono
        if n >= 32 and nyq > hp_hz * 1.2:
            hi_eff = min(lp_hz, nyq * 0.92)
            lo_eff = min(hp_hz, hi_eff * 0.5)
            if lo_eff > 10.0 and hi_eff > lo_eff + 50.0:
                sos_bp = butter(2, [lo_eff / nyq, hi_eff / nyq], btype="band", output="sos")
                padlen = min(n - 1, 3 * (2 * len(sos_bp) + 1))
                bp = sosfiltfilt(sos_bp, dbl_mono.astype(np.float64), padlen=padlen).astype(np.float32)

        # 左耳 +detune / delay_ms，右耳 -detune / delay_ms * 1.5（非对称展宽提高 Side 宽度且保持单声道兼容）
        d_left = max(0, int(round(sr * delay_ms / 1000.0)))
        d_right = max(0, int(round(sr * (delay_ms * 1.5) / 1000.0)))
        wet_l = self._delay_samples(self._detune_fractional(bp, +detune_cents), d_left)
        wet_r = self._delay_samples(self._detune_fractional(bp, -detune_cents), d_right)

        gain_lin = float(10.0 ** (gain_db / 20.0))
        out = lead_st.copy()
        out[:, 0] = out[:, 0] + wet_l * gain_lin
        out[:, 1] = out[:, 1] + wet_r * gain_lin

        sf.write(str(out_wav), out.astype(np.float32), sr, subtype="FLOAT")
        src_tag = "hetero" if used_hetero else "self_fallback"
        print(
            f"[*] [DSP: hetero_double_track] src={src_tag} | delay={delay_ms:.1f}/{delay_ms * 1.5:.1f}ms | "
            f"detune=±{detune_cents:.1f}c | gain={gain_db:+.1f}dB | {hp_hz:.0f}-{lp_hz:.0f}Hz"
        )
        return {**inputs, "dry_vocal_wav": dry_ref, "vocal_wav": out_wav}


@DSP_NODES.register("vst3_plugin_chain")
class Vst3PluginChainNode(DspNodePlugin):
    """本地 VST3 插件链挂载节点（延迟导入 pedalboard.load_plugin，支持 _plugin_loader Mock 与缺失优雅跳过）。"""

    description = "本地 .vst3 插件链 (lazy pedalboard.load_plugin / _plugin_loader Mock / float32 无削波)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_vst3_chain.wav"
        dry_ref = inputs.get("dry_vocal_wav") or in_wav

        plugin_paths = [str(p) for p in (params.get("plugin_paths") or []) if str(p).strip()]
        plugin_params: Dict[str, Dict[str, Any]] = dict(params.get("plugin_params") or {})
        mock_loader = params.get("_plugin_loader")

        warnings = []
        if not plugin_paths:
            warnings.append("vst3_plugin_chain skipped: plugin_paths is empty")
            shutil.copy2(in_wav, out_wav)
            print(f"[!] [DSP: vst3_plugin_chain] {warnings[-1]}")
            return {
                **inputs,
                "dry_vocal_wav": dry_ref,
                "vocal_wav": out_wav,
                "vst3_skipped": True,
                "vst3_applied": [],
                "vst3_warnings": warnings,
            }

        valid_paths = []
        for raw_p in plugin_paths:
            if mock_loader is not None or Path(raw_p).exists():
                valid_paths.append(raw_p)
            else:
                warnings.append(f"VST3 plugin not found, skipped: {raw_p}")

        if not valid_paths:
            shutil.copy2(in_wav, out_wav)
            print(f"[!] [DSP: vst3_plugin_chain] 无可用插件，透传跳过 ({len(warnings)} missing)")
            return {
                **inputs,
                "dry_vocal_wav": dry_ref,
                "vocal_wav": out_wav,
                "vst3_skipped": True,
                "vst3_applied": [],
                "vst3_warnings": warnings,
            }

        if mock_loader is not None:
            loader = mock_loader
        else:
            from pedalboard import load_plugin

            loader = load_plugin

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            ch_first = np.ascontiguousarray(audio[None, :], dtype=np.float32)
            was_mono = True
        else:
            ch_first = np.ascontiguousarray(audio.T, dtype=np.float32)
            was_mono = False

        applied = []
        for raw_p in valid_paths:
            plugin = loader(raw_p)
            p_obj = Path(raw_p)
            cfg = plugin_params.get(raw_p) or plugin_params.get(p_obj.name) or plugin_params.get(p_obj.stem) or {}
            for k, v in cfg.items():
                setattr(plugin, k, v)
            processed = plugin(ch_first, sr)
            ch_first = np.ascontiguousarray(np.asarray(processed, dtype=np.float32), dtype=np.float32)
            applied.append(raw_p)

        out_arr = ch_first[0] if (was_mono and ch_first.shape[0] == 1) else ch_first.T
        sf.write(str(out_wav), out_arr.astype(np.float32), sr, subtype="FLOAT")
        print(f"[*] [DSP: vst3_plugin_chain] applied={len(applied)} | warnings={len(warnings)}")
        return {
            **inputs,
            "dry_vocal_wav": dry_ref,
            "vocal_wav": out_wav,
            "vst3_skipped": False,
            "vst3_applied": applied,
            "vst3_warnings": warnings,
        }


@DSP_NODES.register("source_vocal_preprocess")
class SourceVocalPreprocessNode(DspNodePlugin):
    """Stage 2 原唱干声 44.1kHz float32 直通预处理节点（低切 + 可选共振峰补偿 + 6kHz+ 清辅音包络 sidecar）。"""

    description = "Stage 2 44.1kHz 直通预处理 (80Hz 零相位高通 + 可选 Parselmouth 共振峰补偿 + 6kHz+ 辅音包络)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        from ..utils.audio import resample_audio

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_source_preprocess.wav"
        env_path = ctx.job_dir / "consonant_envelope_6k.npz"

        hpf_hz = max(0.0, float(params.get("hpf_hz", 80.0)))
        formant_shift_ratio = float(params.get("formant_shift_ratio", 1.0))
        consonant_hp_hz = max(1000.0, float(params.get("consonant_hp_hz", 6000.0)))
        parselmouth_fn = params.get("_parselmouth_fn")

        audio, sr = sf.read(str(in_wav), dtype="float32")
        target_sr = 44100
        if sr != target_sr:
            audio = resample_audio(audio, int(sr), target_sr)
            sr = target_sr

        work = np.asarray(audio, dtype=np.float32)
        n_samples = work.shape[0]
        nyq = sr * 0.5

        # 1. 零相位高通低切（去除男声浑浊低频与直流偏移）
        if hpf_hz > 1.0 and n_samples >= 32 and hpf_hz < nyq * 0.8:
            sos_hp = butter(4, hpf_hz / nyq, btype="high", output="sos")
            padlen = min(n_samples - 1, 3 * (2 * len(sos_hp) + 1))
            work = sosfiltfilt(sos_hp, work.astype(np.float64), axis=0, padlen=padlen).astype(np.float32)

        # 2. 可选 Parselmouth 共振峰补偿
        if abs(formant_shift_ratio - 1.0) > 1e-3 and n_samples > 0:
            if parselmouth_fn is not None:
                work = np.asarray(parselmouth_fn(work, sr, formant_shift_ratio), dtype=np.float32)
            else:
                try:
                    import parselmouth  # type: ignore[import-not-found]
                    from parselmouth.praat import call  # type: ignore[import-not-found]

                    mono_pm = work.mean(axis=1) if work.ndim > 1 else work
                    snd = parselmouth.Sound(mono_pm.astype(np.float64), sampling_frequency=float(sr))
                    shifted_snd = call(
                        snd,
                        "Change gender",
                        75.0,
                        600.0,
                        float(formant_shift_ratio),
                        0.0,
                        1.0,
                        1.0,
                    )
                    shifted_arr = np.asarray(shifted_snd.values[0], dtype=np.float32)
                    if len(shifted_arr) > n_samples:
                        shifted_arr = shifted_arr[:n_samples]
                    elif len(shifted_arr) < n_samples:
                        shifted_arr = np.pad(shifted_arr, (0, n_samples - len(shifted_arr))).astype(np.float32)
                    if work.ndim == 2:
                        work = np.repeat(shifted_arr[:, None], work.shape[1], axis=1).astype(np.float32)
                    else:
                        work = shifted_arr
                except Exception as exc:
                    print(f"[!] [DSP: source_vocal_preprocess] parselmouth 不可用或执行失败 ({exc})，跳过共振峰补偿")

        # 3. 提取并保存 6kHz+ 清辅音瞬态 RMS 包络 sidecar
        mono_env = work.mean(axis=1) if work.ndim > 1 else work
        hop = max(1, int(round(sr * 0.01)))
        if len(mono_env) >= 32 and consonant_hp_hz < nyq * 0.95:
            sos_c = butter(2, consonant_hp_hz / nyq, btype="high", output="sos")
            padlen_c = min(len(mono_env) - 1, 3 * (2 * len(sos_c) + 1))
            hf_sig = sosfiltfilt(sos_c, mono_env.astype(np.float64), padlen=padlen_c).astype(np.float32)
        else:
            hf_sig = np.zeros_like(mono_env, dtype=np.float32)

        n_frames = max(1, len(hf_sig) // hop)
        if len(hf_sig) >= hop:
            blocks = hf_sig[: n_frames * hop].reshape(n_frames, hop)
            env_rms = np.sqrt(np.mean(blocks ** 2, axis=1) + 1e-12).astype(np.float32)
        else:
            env_rms = np.array([float(np.sqrt(np.mean(hf_sig ** 2) + 1e-12))], dtype=np.float32)
        times_sec = ((np.arange(len(env_rms), dtype=np.float32) + 0.5) * (hop / float(sr))).astype(np.float32)

        np.savez_compressed(
            str(env_path),
            envelope_rms=env_rms,
            times_sec=times_sec,
            sample_rate=np.int32(sr),
            hop_samples=np.int32(hop),
            hp_hz=np.float32(consonant_hp_hz),
        )

        sf.write(str(out_wav), work.astype(np.float32), sr, subtype="FLOAT")
        print(
            f"[*] [DSP: source_vocal_preprocess] sr={sr}Hz | hpf={hpf_hz:.1f}Hz | "
            f"formant={formant_shift_ratio:.3f} | env={env_path.name} ({len(env_rms)} frames)"
        )
        return {**inputs, "vocal_wav": out_wav, "consonant_envelope_path": env_path}



