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
    """全参量人声 EQ + De-Esser + 可选动态压缩 (none / soft / dual)"""

    description = "参量 EQ (高通/暖度/存在感去干涩/空气感) + De-Esser + 可控压缩"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_eq_dyn.wav"

        hp_hz = float(params.get("highpass_hz", 80.0))
        warm_hz = float(params.get("warm_hz", 240.0))
        warm_q = float(params.get("warm_q", 1.1))
        warm_db = float(params.get("warm_db", 0.0))
        pres_hz = float(params.get("presence_hz", 3600.0))
        pres_q = float(params.get("presence_q", 1.3))
        pres_db = float(params.get("presence_db", 0.0))
        air_hz = float(params.get("air_hz", 10000.0))
        air_db = float(params.get("air_db", 0.0))
        deesser_i = float(params.get("deesser_intensity", 0.35))
        comp_mode = str(params.get("comp_mode", "soft")).lower()

        filters = [
            "aresample=44100",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            f"highpass=f={hp_hz:.1f}",
        ]
        if abs(warm_db) > 0.05:
            filters.append(f"equalizer=f={warm_hz:.1f}:t=q:w={warm_q:.2f}:g={warm_db:.2f}")
        if abs(pres_db) > 0.05:
            filters.append(f"equalizer=f={pres_hz:.1f}:t=q:w={pres_q:.2f}:g={pres_db:.2f}")
        if abs(air_db) > 0.05:
            filters.append(f"treble=g={air_db:.2f}:f={air_hz:.1f}")
        if deesser_i > 0.01:
            filters.append(f"deesser=i={deesser_i:.2f}:m=0.5:f=0.5:s=o")

        if comp_mode in ("soft", "dual"):
            c1_th = float(params.get("comp1_threshold_db", -16.0))
            c1_r = float(params.get("comp1_ratio", 2.4))
            c1_mk = max(0.0, float(params.get("comp1_makeup_db", 0.4)))
            filters.append(
                f"acompressor=threshold={c1_th:.1f}dB:ratio={c1_r:.2f}:attack=8:release=110:makeup={c1_mk:.2f}dB"
            )
        if comp_mode == "dual":
            c2_th = float(params.get("comp2_threshold_db", -21.0))
            c2_r = float(params.get("comp2_ratio", 1.8))
            c2_mk = max(0.0, float(params.get("comp2_makeup_db", 0.6)))
            filters.append(
                f"acompressor=threshold={c2_th:.1f}dB:ratio={c2_r:.2f}:attack=24:release=240:makeup={c2_mk:.2f}dB"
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
        print(
            f"[*] [DSP: vocal_eq_dynamics] HP={hp_hz:.0f}Hz | warm={warm_db:+.1f}dB@{warm_hz:.0f} | "
            f"pres={pres_db:+.1f}dB@{pres_hz:.0f} | air={air_db:+.1f}dB | deess={deesser_i:.2f} | comp={comp_mode}"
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
        }

        engine = str(params.get("engine", "convolution" if (params.get("ir_preset") or params.get("ir_path")) else "algorithmic")).lower()
        pre_delay_ms = _resolve_bpm_ms(ctx, params.get("pre_delay_ms", 30.0), default_ms=30.0)
        hp_hz = float(params.get("hp_hz", 220.0))
        lp_hz = float(params.get("lp_hz", 5500.0))
        duck_enabled = bool(params.get("duck_enabled", False))
        duck_depth_db = float(params.get("duck_depth_db", 2.5))
        duck_atk_ms = float(params.get("duck_attack_ms", 15.0))
        duck_rel_ms = float(params.get("duck_release_ms", 220.0))
        wet_mid_cut_db = max(0.0, min(float(params.get("wet_mid_cut_db", 2.0)), 9.0))

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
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
            # 对输入到混响总线的干声做 Abbey Road 高低切后再与立体声 IR 卷积
            nyq = sr * 0.5
            send_sig = ch_first.copy()
            if 20.0 < hp_hz < nyq * 0.5:
                send_sig = sosfilt(butter(2, hp_hz / nyq, btype="high", output="sos"), send_sig, axis=1).astype(np.float32)
            if hp_hz < lp_hz < nyq * 0.95:
                send_sig = sosfilt(butter(2, lp_hz / nyq, btype="low", output="sos"), send_sig, axis=1).astype(np.float32)
            wet_l = fftconvolve(send_sig[0], ir[:, 0], mode="full")[: send_sig.shape[1]]
            wet_r = fftconvolve(send_sig[1], ir[:, 1], mode="full")[: send_sig.shape[1]]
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

        if mix <= 0.001:
            shutil.copy2(in_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)

        # 非对称 tanh 软削波产生温暖的偶次谐波，并移除直流偏置
        sat = np.tanh(audio * drive + bias) - np.tanh(bias)
        sat = sat / max(drive, 1.0)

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
        print(f"[*] [DSP: tube_warmth] drive={drive:.2f} | bias={bias:.2f} | mix={mix:.2f} | lp={lp_hz:.0f}Hz")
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

        from pedalboard import Delay, HighpassFilter, LowpassFilter, Pedalboard

        delay_ms = _resolve_bpm_ms(ctx, params.get("delay_ms", 240.0), default_ms=240.0)
        feedback = float(params.get("feedback", 0.18))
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

        board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=hp_hz),
                LowpassFilter(cutoff_frequency_hz=lp_hz),
                Delay(delay_seconds=delay_ms / 1000.0, feedback=feedback, mix=1.0),
            ]
        )
        wet = board(ch_first, sr)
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
        print(f"[*] [DSP: stereo_delay_send] delay={delay_ms:.0f}ms | fb={feedback:.2f} | wet={wet_level:.2f}{duck_str}")
        return {
            **inputs,
            "dry_vocal_wav": inputs.get("dry_vocal_wav") or in_wav,
            "vocal_wav": out_wav,
        }


@DSP_NODES.register("dynamic_deesser")
class DynamicDeEsserNode(DspNodePlugin):
    """自适应扫频动态去齿音节点（仅衰减 5.5-9.5kHz 齿音瞬态，强制封顶最大衰减量防止气声发闷）"""

    description = "自适应扫频动态去齿音 (center_hz='auto' / threshold_db / max_reduction_db)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf
        from scipy.signal import butter, sosfiltfilt

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_deesser.wav"

        threshold_db = float(params.get("threshold_db", -22.0))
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

        # 快速包络追踪（5ms 步长）计算动态齿音衰减曲线
        hop = max(1, int(round(sr * 0.005)))
        sib_m = sib_band.mean(axis=1)
        nf = max(1, len(sib_m) // hop)
        rms = np.sqrt(np.mean(sib_m[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
        rms_db = 20.0 * np.log10(rms + 1e-9)

        over_db = np.maximum(0.0, rms_db - threshold_db)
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
            f"[*] [DSP: dynamic_deesser] center={center_hz:.0f}Hz ({lo_hz:.0f}-{hi_hz:.0f}Hz) | "
            f"th={threshold_db:.1f}dB | max_red={max_red_db:.1f}dB | applied_peak={min_red:.2f}dB"
        )
        return {**inputs, "vocal_wav": out_wav}
