#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/dsp/mix_nodes.py - 伴奏无损变调、三频段侧链混音与两遍线性响度母带节点（FFmpeg 4.3.2 兼容）
"""

import re
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from ..interfaces import DspNodePlugin, JobContext
from ..registry import DSP_NODES


@DSP_NODES.register("inst_pitch_shift")
class InstPitchShiftNode(DspNodePlugin):
    """伴奏无损等速升降调（优先 RubberBand / pedalboard.PitchShift，回退 FFmpeg）"""

    description = "伴奏无损等速升降调 (RubberBand / pedalboard.PitchShift)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        inst_wav = Path(inputs["inst_wav"])
        semitones = int(params.get("semitones", 0))
        if semitones == 0:
            return inputs

        shifted_wav = ctx.job_dir / f"instrumental_pitch_{semitones:+d}.wav"
        if shifted_wav.is_file() and shifted_wav.stat().st_size > 10000:
            print(f"[*] [DSP: inst_pitch_shift] 复用已缓存变调伴奏: {shifted_wav.name}")
            return {**inputs, "inst_wav": shifted_wav}

        import numpy as np
        import soundfile as sf
        from pedalboard import Pedalboard, PitchShift

        print(f"[*] [DSP: inst_pitch_shift] RubberBand 无损变调伴奏 ({semitones:+d} 半音)...")
        audio, sr = sf.read(str(inst_wav), dtype="float32")
        orig_len = audio.shape[0]
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=1)
        board = Pedalboard([PitchShift(semitones=float(semitones))])
        shifted = board(np.ascontiguousarray(audio.T, dtype=np.float32), sr).T
        if shifted.shape[0] > orig_len:
            shifted = shifted[:orig_len]
        elif shifted.shape[0] < orig_len:
            shifted = np.vstack([shifted, np.zeros((orig_len - shifted.shape[0], shifted.shape[1]), dtype=np.float32)])
        sf.write(str(shifted_wav), shifted.astype(np.float32), sr, subtype="FLOAT")
        return {**inputs, "inst_wav": shifted_wav}


def _resolve_sidechain_mode(ctx: JobContext, inst_wav: Path, requested: str) -> str:
    mode = requested.lower().strip()
    if mode in ("ms_mid", "stereo"):
        return mode
    if ctx.song_profile_path.is_file():
        try:
            prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
            rec = (prof.get("stereo_profile") or {}).get("recommended_sidechain_mode")
            if rec in ("ms_mid", "stereo"):
                return rec
        except Exception:
            pass
    try:
        import numpy as np
        import soundfile as sf

        y, _ = sf.read(str(inst_wav), dtype="float32")
        if y.ndim == 2 and y.shape[1] >= 2:
            mid_rms = float(np.sqrt(np.mean((0.5 * (y[:, 0] + y[:, 1])) ** 2))) + 1e-9
            side_rms = float(np.sqrt(np.mean((0.5 * (y[:, 0] - y[:, 1])) ** 2))) + 1e-9
            if side_rms / mid_rms > 0.25:
                return "ms_mid"
    except Exception:
        pass
    return "stereo"


@DSP_NODES.register("sidechain_mix")
class SidechainMixNode(DspNodePlugin):
    """三频分频 + 自适应 M/S 中侧闪避 + 可选立体声和声铺底（兼容 FFmpeg 4.3.2 dbl/fltp）"""

    description = "三频分频自适应 M/S 中置侧链闪避混音与可选和声铺底 (FFmpeg 4.3.2 兼容)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        vocal_wav = Path(inputs["vocal_wav"])
        inst_wav = Path(inputs["inst_wav"])
        harmony_wav: Optional[Path] = inputs.get("harmony_wav")
        raw_mix_wav = ctx.job_dir / "mix_pre_master.wav"

        v_gain = float(params.get("vocal_gain_db", 0.5))
        i_gain = float(params.get("inst_gain_db", -0.5))
        h_gain = float(params.get("harmony_gain_db", -8.0))
        sc_enabled = bool(params.get("sidechain_enabled", True))
        sc_mode = _resolve_sidechain_mode(ctx, inst_wav, str(params.get("sidechain_mode", "auto")))
        sc_th = float(params.get("sidechain_threshold", 0.04))
        sc_ratio = float(params.get("sidechain_ratio", 1.8))
        sc_atk = float(params.get("sidechain_attack_ms", 18.0))
        sc_rel = float(params.get("sidechain_release_ms", 200.0))

        use_harmony = harmony_wav is not None and Path(harmony_wav).is_file() and Path(harmony_wav).stat().st_size > 10000

        if sc_enabled and sc_mode == "ms_mid":
            voc_head = (
                f"[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={v_gain:.2f}dB,asplit=2[voc_mix][voc_sc_st];"
                f"[voc_sc_st]pan=mono|c0=0.5*c0+0.5*c1,aformat=sample_fmts=dbl:channel_layouts=mono[voc_sc_m];"
            )
            inst_chain = (
                f"[1:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={i_gain:.2f}dB,asplit=2[inst_for_m][inst_for_s];"
                f"[inst_for_m]pan=mono|c0=0.5*c0+0.5*c1,aformat=sample_fmts=fltp:channel_layouts=mono,"
                f"acrossover=split=450 4500[im_low][im_mid][im_high];"
                f"[inst_for_s]pan=mono|c0=0.5*c0-0.5*c1,aformat=sample_fmts=fltp:channel_layouts=mono[inst_side];"
                f"[im_mid]aformat=sample_fmts=dbl:channel_layouts=mono[im_mid_f];"
                f"[im_mid_f][voc_sc_m]sidechaincompress=threshold={sc_th}:ratio={sc_ratio:.2f}:"
                f"attack={sc_atk:.1f}:release={sc_rel:.1f}:knee=4,"
                f"aformat=sample_fmts=fltp:channel_layouts=mono[im_mid_duck];"
                f"[im_low]aformat=sample_fmts=fltp:channel_layouts=mono[im_low_f];"
                f"[im_high]aformat=sample_fmts=fltp:channel_layouts=mono[im_high_f];"
                f"[im_low_f][im_mid_duck][im_high_f]amix=inputs=3:duration=longest,volume=3.0,"
                f"aformat=sample_fmts=fltp:channel_layouts=mono[inst_mid_pocket];"
                f"[inst_mid_pocket][inst_side]amerge=inputs=2,"
                f"pan=stereo|c0=c0+c1|c1=c0-c1,aformat=sample_fmts=fltp:channel_layouts=stereo[inst_pocket];"
            )
        elif sc_enabled:
            inst_chain = (
                f"[1:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={i_gain:.2f}dB,acrossover=split=450 4500[inst_low][inst_mid][inst_high];"
                f"[inst_mid]aformat=sample_fmts=dbl:channel_layouts=stereo[inst_mid_f];"
                f"[voc_sc]aformat=sample_fmts=dbl:channel_layouts=stereo[voc_sc_f];"
                f"[inst_mid_f][voc_sc_f]sidechaincompress=threshold={sc_th}:ratio={sc_ratio:.2f}:"
                f"attack={sc_atk:.1f}:release={sc_rel:.1f}:knee=4,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo[inst_mid_duck];"
                f"[inst_low]aformat=sample_fmts=fltp:channel_layouts=stereo[inst_low_f];"
                f"[inst_high]aformat=sample_fmts=fltp:channel_layouts=stereo[inst_high_f];"
                f"[inst_low_f][inst_mid_duck][inst_high_f]amix=inputs=3:duration=longest,volume=3.0[inst_pocket];"
            )
            voc_head = (
                f"[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={v_gain:.2f}dB,asplit=2[voc_mix][voc_sc];"
            )
        else:
            voc_head = (
                f"[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={v_gain:.2f}dB[voc_mix];"
            )
            inst_chain = (
                f"[1:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={i_gain:.2f}dB[inst_pocket];"
            )

        if use_harmony:
            fc = (
                voc_head
                + inst_chain
                + f"[2:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"highpass=f=150,lowpass=f=11000,stereowiden=delay=18:feedback=0.25:crossfeed=0.3:drymix=0.75,"
                f"volume={h_gain:.2f}dB[harm];"
                f"[voc_mix][inst_pocket][harm]amix=inputs=3:duration=longest:dropout_transition=2,volume=2.4,"
                f"alimiter=limit=0.95:attack=3:release=50:level=disabled[out]"
            )
            mix_inputs = ["-i", str(vocal_wav), "-i", str(inst_wav), "-i", str(harmony_wav)]
        else:
            fc = (
                voc_head
                + inst_chain
                + f"[voc_mix][inst_pocket]amix=inputs=2:duration=longest:dropout_transition=2,volume=1.8,"
                f"alimiter=limit=0.95:attack=3:release=50:level=disabled[out]"
            )
            mix_inputs = ["-i", str(vocal_wav), "-i", str(inst_wav)]

        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                *mix_inputs,
                "-filter_complex",
                fc,
                "-map",
                "[out]",
                "-c:a",
                "pcm_f32le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(raw_mix_wav),
            ],
            check=True,
        )
        print(
            f"[*] [DSP: sidechain_mix] vocal={v_gain:+.1f}dB | inst={i_gain:+.1f}dB | "
            f"sidechain={sc_enabled} ({sc_mode}, ratio={sc_ratio}) | harmony={use_harmony}"
        )
        return {**inputs, "pre_master_wav": raw_mix_wav}


@DSP_NODES.register("two_pass_loudnorm")
class TwoPassLoudnormNode(DspNodePlugin):
    """EBU R128 两遍线性响度母带导出（320kbps MP3 + 可选 24-bit FLAC）"""

    description = "EBU R128 两遍线性响度标准化与 MP3/FLAC 母带导出"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        raw_mix_wav = Path(inputs["pre_master_wav"])
        output_mp3 = Path(inputs["output_mp3"])
        output_mp3.parent.mkdir(parents=True, exist_ok=True)

        target_i = float(params.get("target_lufs", -14.0))
        target_tp = float(params.get("target_tp", -1.0))
        target_lra = float(params.get("target_lra", 9.0))
        export_flac = bool(params.get("export_flac", True))
        glue_enabled = bool(params.get("glue_comp_enabled", False))
        glue_prefix = ""
        if glue_enabled:
            g_th = float(params.get("glue_threshold_db", -14.0))
            g_ratio = float(params.get("glue_ratio", 1.6))
            g_atk = float(params.get("glue_attack_ms", 25.0))
            g_rel = float(params.get("glue_release_ms", 180.0))
            g_mk = max(0.0, float(params.get("glue_makeup_db", 0.5)))
            glue_prefix = (
                f"acompressor=threshold={g_th:.1f}dB:ratio={g_ratio:.2f}:"
                f"attack={g_atk:.1f}:release={g_rel:.1f}:makeup={g_mk:.2f}dB:knee=4,"
            )

        res = subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(raw_mix_wav),
                "-af",
                f"{glue_prefix}loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr or "", flags=re.DOTALL)
        if m:
            st = json.loads(m.group(0))
            ln_filter = (
                f"{glue_prefix}loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
                f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
                f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
                f"offset={st['target_offset']}:linear=true"
            )
            glue_str = f" | glue=on(ratio={params.get('glue_ratio', 1.6)})" if glue_enabled else ""
            print(
                f"[*] [DSP: two_pass_loudnorm] input_I={st['input_i']} LUFS -> "
                f"target={target_i} LUFS / {target_tp} dBTP{glue_str}"
            )
        else:
            ln_filter = f"{glue_prefix}loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"

        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_mix_wav),
                "-af",
                ln_filter,
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(output_mp3),
            ],
            check=True,
        )

        output_flac: Optional[Path] = None
        if export_flac:
            output_flac = output_mp3.with_suffix(".flac")
            subprocess.run(
                [
                    ctx.ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_mix_wav),
                    "-af",
                    ln_filter,
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    "-c:a",
                    "flac",
                    "-sample_fmt",
                    "s32",
                    "-bits_per_raw_sample",
                    "24",
                    str(output_flac),
                ],
                check=True,
            )

        return {**inputs, "output_mp3": output_mp3, "output_flac": output_flac}


def _k_weighted_rms_db(y, sr: int) -> float:
    """ITU-R BS.1770 风格 K-weighting 感知响度近似（防跨性别翻唱机械对齐裸 RMS 导致女声过冲）。"""
    import math
    import numpy as np
    from scipy.signal import butter, sosfilt

    if len(y) < 512:
        return -90.0
    nyq = sr * 0.5
    # 1. 高通 60Hz 过滤次声波  2. 2-5kHz 轻微感知加权
    sos_hp = butter(2, min(60.0 / nyq, 0.4), btype="high", output="sos")
    yk = sosfilt(sos_hp, y).astype(np.float32)
    sos_pres = butter(2, [1500.0 / nyq, min(5000.0 / nyq, 0.9)], btype="band", output="sos")
    yp = sosfilt(sos_pres, yk).astype(np.float32)
    y_weighted = yk + 0.45 * yp
    rms = float(np.sqrt(np.mean(y_weighted ** 2)))
    return 20.0 * math.log10(max(rms, 1e-9))


@DSP_NODES.register("section_vi_matcher")
class SectionViMatcherNode(DspNodePlugin):
    """K-Weighted 分段落 V/I 感知响度对齐节点（按原曲主歌/副歌 V/I 动态自动生成平滑增益包络）"""

    description = "K-Weighted 分段落 V/I 感知响度自动对齐 (brightness_offset_db / max_adj_db)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import shutil
        import numpy as np
        import soundfile as sf

        voc_wav = Path(inputs["vocal_wav"])
        inst_wav = Path(inputs.get("inst_wav", ctx.instrumental_base_wav))
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_vi_match.wav"

        if not (ctx.song_profile_path.is_file() and ctx.clean_vocals_wav.is_file() and inst_wav.is_file()):
            shutil.copy2(voc_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
        sections = [s for s in (prof.get("structure", {}).get("sections") or []) if s.get("has_vocal")]
        if not sections:
            shutil.copy2(voc_wav, out_wav)
            return {**inputs, "vocal_wav": out_wav}

        brightness_offset_db = float(params.get("brightness_offset_db", 0.0))
        max_adj_db = abs(float(params.get("max_adj_db", 3.5)))

        voc_y, sr = sf.read(str(voc_wav), dtype="float32")
        orig_v, ov_sr = sf.read(str(ctx.clean_vocals_wav), dtype="float32")
        inst_y, isr = sf.read(str(inst_wav), dtype="float32")
        if voc_y.ndim == 1:
            voc_y = np.stack([voc_y, voc_y], axis=1)
        vm = voc_y.mean(axis=1)
        ovm = orig_v.mean(axis=1) if orig_v.ndim > 1 else orig_v
        im = inst_y.mean(axis=1) if inst_y.ndim > 1 else inst_y

        n_samples = len(vm)
        gain_db_curve = np.zeros(n_samples, dtype=np.float32)
        for sec in sections:
            s0 = max(0, int(round(float(sec["start_sec"]) * sr)))
            s1 = min(n_samples, int(round(float(sec["end_sec"]) * sr)))
            if s1 - s0 < int(sr * 0.4):
                continue
            ov0, ov1 = min(len(ovm), int(round(float(sec["start_sec"]) * ov_sr))), min(len(ovm), int(round(float(sec["end_sec"]) * ov_sr)))
            i0, i1 = min(len(im), int(round(float(sec["start_sec"]) * isr))), min(len(im), int(round(float(sec["end_sec"]) * isr)))
            if ov1 - ov0 < 512 or i1 - i0 < 512:
                continue
            # 仅在原唱活跃帧上计算 V/I 比，避免长休止或混响尾拉偏段落响度估计
            ov_seg = ovm[ov0:ov1]
            v_seg = vm[s0:s1]
            i_seg = im[i0:i1]
            hop_ov = max(1, int(ov_sr * 0.02))
            nf_ov = len(ov_seg) // hop_ov
            used_active = False
            if nf_ov >= 5:
                ov_f = ov_seg[: nf_ov * hop_ov].reshape(nf_ov, hop_ov)
                ov_rms = np.sqrt(np.mean(ov_f ** 2, axis=1) + 1e-12)
                act = ov_rms >= max(float(np.percentile(ov_rms, 85)) * 0.15, 0.008)
                if int(act.sum()) >= 5:
                    hop_v = max(1, len(v_seg) // nf_ov)
                    hop_i = max(1, len(i_seg) // nf_ov)
                    if nf_ov * hop_v <= len(v_seg) and nf_ov * hop_i <= len(i_seg):
                        ov_act = ov_f[act].ravel()
                        v_act = v_seg[: nf_ov * hop_v].reshape(nf_ov, hop_v)[act].ravel()
                        i_act = i_seg[: nf_ov * hop_i].reshape(nf_ov, hop_i)[act].ravel()
                        orig_vi = _k_weighted_rms_db(ov_act, ov_sr) - _k_weighted_rms_db(i_act, isr)
                        curr_vi = _k_weighted_rms_db(v_act, sr) - _k_weighted_rms_db(i_act, isr)
                        used_active = True
            if not used_active:
                orig_vi = _k_weighted_rms_db(ov_seg, ov_sr) - _k_weighted_rms_db(i_seg, isr)
                curr_vi = _k_weighted_rms_db(v_seg, sr) - _k_weighted_rms_db(i_seg, isr)
            delta = float(np.clip((orig_vi + brightness_offset_db) - curr_vi, -max_adj_db, max_adj_db))
            gain_db_curve[s0:s1] = delta

        # 1.2s 平滑过渡防止段落边界跳变
        from scipy.ndimage import uniform_filter1d

        smooth_db = uniform_filter1d(gain_db_curve, size=max(1, int(sr * 1.2)))
        gain_lin = (10.0 ** (smooth_db / 20.0)).astype(np.float32)
        out = (voc_y * gain_lin[:, None]).astype(np.float32)
        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        print(
            f"[*] [DSP: section_vi_matcher] sections={len(sections)} | "
            f"offset={brightness_offset_db:+.1f}dB | max_adj=±{max_adj_db:.1f}dB"
        )
        return {**inputs, "vocal_wav": out_wav}


@DSP_NODES.register("spectral_pocket_mix")
class SpectralPocketMixNode(DspNodePlugin):
    """16 频带 Bark/ERB 动态 EQ 挖槽混音（Trackspacer 逻辑：仅对伴奏 Mid 声道冲突频带做 <= 2.5dB 柔和让位）"""

    description = "16 频带 M/S 动态 EQ 挖槽混音 (Trackspacer 逻辑，严格保留伴奏 Side 宽度与音色厚度)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        import librosa
        import numpy as np
        import soundfile as sf

        vocal_wav = Path(inputs["vocal_wav"])
        inst_wav = Path(inputs["inst_wav"])
        harmony_wav: Optional[Path] = inputs.get("harmony_wav")
        raw_mix_wav = ctx.job_dir / "mix_pre_master.wav"

        v_gain = 10.0 ** (float(params.get("vocal_gain_db", 0.5)) / 20.0)
        i_gain = 10.0 ** (float(params.get("inst_gain_db", -0.5)) / 20.0)
        h_gain = 10.0 ** (float(params.get("harmony_gain_db", -8.0)) / 20.0)
        max_duck_db = max(0.0, min(abs(float(params.get("max_duck_db", 2.5))), 4.0))
        lo_hz = float(params.get("lo_hz", 300.0))
        hi_hz = float(params.get("hi_hz", 5500.0))

        vy, sr = sf.read(str(vocal_wav), dtype="float32")
        iy, isr = sf.read(str(inst_wav), dtype="float32")
        if vy.ndim == 1:
            vy = np.stack([vy, vy], axis=1)
        if iy.ndim == 1:
            iy = np.stack([iy, iy], axis=1)
        if isr != sr:
            iy = np.stack(
                [librosa.resample(iy[:, 0], orig_sr=isr, target_sr=sr), librosa.resample(iy[:, 1], orig_sr=isr, target_sr=sr)],
                axis=1,
            ).astype(np.float32)

        n = max(len(vy), len(iy))
        if len(vy) < n:
            vy = np.vstack([vy, np.zeros((n - len(vy), 2), dtype=np.float32)])
        if len(iy) < n:
            iy = np.vstack([iy, np.zeros((n - len(iy), 2), dtype=np.float32)])

        vy = vy * v_gain
        iy = iy * i_gain

        # M/S 分离伴奏，仅对 Mid 声道执行 16 频带动态挖槽，Side 声道保持完全无损
        inst_mid = 0.5 * (iy[:, 0] + iy[:, 1])
        inst_side = 0.5 * (iy[:, 0] - iy[:, 1])
        voc_mono = 0.5 * (vy[:, 0] + vy[:, 1])

        n_fft = 2048
        hop = 512
        S_voc = np.abs(librosa.stft(voc_mono, n_fft=n_fft, hop_length=hop))
        Z_mid = librosa.stft(inst_mid, n_fft=n_fft, hop_length=hop)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        # 构建 16 个对数/Bark 近似临界频带 (300Hz - 5500Hz)
        edges = np.geomspace(lo_hz, min(hi_hz, sr * 0.45), 17)
        gain_mat = np.ones_like(S_voc, dtype=np.float32)
        nf = S_voc.shape[1]
        a_c = float(np.exp(-(hop / sr) / 0.015))
        r_c = float(np.exp(-(hop / sr) / 0.120))

        for b in range(16):
            bm = (freqs >= edges[b]) & (freqs < edges[b + 1])
            if not np.any(bm):
                continue
            v_e = np.sqrt(np.mean(S_voc[bm] ** 2, axis=0) + 1e-12)
            m_e = np.sqrt(np.mean(np.abs(Z_mid[bm]) ** 2, axis=0) + 1e-12)
            v_th = max(float(np.percentile(v_e, 85)) * 0.15, 1e-4)
            m_th = max(float(np.percentile(m_e, 85)) * 0.10, 1e-4)
            # 仅当人声与伴奏 Mid 在该频带同时活跃时计算温和让位比例（伴奏越强且人声越活跃，让位越充分）
            v_act = np.clip((v_e - v_th) / (v_th * 3.0 + 1e-6), 0.0, 1.0)
            m_comp = np.clip(m_e / (v_e * 0.5 + m_th + 1e-6), 0.0, 1.0)
            conflict = v_act * m_comp
            env = np.zeros(nf, dtype=np.float32)
            cur = 0.0
            for t_i in range(nf):
                x = float(conflict[t_i])
                c = a_c if x > cur else r_c
                cur = c * cur + (1.0 - c) * x
                env[t_i] = cur
            band_gain = (10.0 ** (-max_duck_db * env / 20.0)).astype(np.float32)
            gain_mat[bm, :] = band_gain[None, :]

        # 沿频率轴做温和的高斯平滑，消除相邻 Bark 频带间的硬边界阶跃与 STFT 振铃
        from scipy.ndimage import gaussian_filter1d

        gain_mat = gaussian_filter1d(gain_mat, sigma=1.5, axis=0).astype(np.float32)
        mid_carved = librosa.istft(Z_mid * gain_mat, hop_length=hop, length=n).astype(np.float32)
        inst_out = np.stack([mid_carved + inst_side, mid_carved - inst_side], axis=1)
        mixed = vy + inst_out

        if harmony_wav is not None and Path(harmony_wav).is_file() and Path(harmony_wav).stat().st_size > 10000:
            from scipy.signal import butter, sosfiltfilt

            hy, hsr = sf.read(str(harmony_wav), dtype="float32")
            if hy.ndim == 1:
                hy = np.stack([hy, hy], axis=1)
            if hsr != sr:
                hy = np.stack(
                    [librosa.resample(hy[:, 0], orig_sr=hsr, target_sr=sr), librosa.resample(hy[:, 1], orig_sr=hsr, target_sr=sr)],
                    axis=1,
                ).astype(np.float32)
            if len(hy) < n:
                hy = np.vstack([hy, np.zeros((n - len(hy), 2), dtype=np.float32)])
            hy_seg = hy[:n]
            # 和声轨施加 150Hz 高通与轻度 M/S 立体声展宽，避免与中置主唱低中频打架
            if len(hy_seg) > 64 and sr > 400:
                sos_hp = butter(2, 150.0 / (sr * 0.5), btype="high", output="sos")
                hy_seg = sosfiltfilt(sos_hp, hy_seg, axis=0).astype(np.float32)
            h_mid = 0.5 * (hy_seg[:, 0] + hy_seg[:, 1]) * 0.85
            h_side = 0.5 * (hy_seg[:, 0] - hy_seg[:, 1]) * 1.25
            hy_wide = np.stack([h_mid + h_side, h_mid - h_side], axis=1)
            mixed = mixed + hy_wide * h_gain

        sf.write(str(raw_mix_wav), mixed.astype(np.float32), sr, subtype="FLOAT")
        print(
            f"[*] [DSP: spectral_pocket_mix] 16-band M/S pocket ({lo_hz:.0f}-{hi_hz:.0f}Hz) | "
            f"max_duck=-{max_duck_db:.1f}dB"
        )
        return {**inputs, "pre_master_wav": raw_mix_wav}
