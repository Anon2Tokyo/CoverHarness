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


def _pitch_shift_array(audio, sr: int, semitones: float, backend: str = "pedalboard"):
    """对立体声 float32 数组做等速升降调（支持 pedalboard 与可选 signalsmith-stretch）。"""
    import numpy as np

    orig_len = audio.shape[0]
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    audio_f = np.ascontiguousarray(audio, dtype=np.float32)

    if str(backend).lower() in ("signalsmith", "signalsmith_stretch", "python_stretch"):
        try:
            try:
                import python_stretch as _ps  # type: ignore

                stretch = _ps.Signalsmith.Stretch()
            except ImportError:
                import signalsmith_stretch as _ss  # type: ignore

                stretch = _ss.Stretch()

            stretch.preset(audio_f.shape[1], sr)
            stretch.setTransposeSemitones(float(semitones))
            shifted = np.asarray(stretch.process(np.ascontiguousarray(audio_f.T, dtype=np.float32)), dtype=np.float32).T
            if shifted.shape[0] > orig_len:
                shifted = shifted[:orig_len]
            elif shifted.shape[0] < orig_len:
                shifted = np.vstack([shifted, np.zeros((orig_len - shifted.shape[0], shifted.shape[1]), dtype=np.float32)])
            return shifted
        except Exception as exc:
            print(f"[!] signalsmith-stretch (python-stretch) 不可用 ({exc})，优雅回退至 pedalboard.PitchShift")

    from pedalboard import Pedalboard, PitchShift

    board = Pedalboard([PitchShift(semitones=float(semitones))])
    shifted = board(np.ascontiguousarray(audio_f.T, dtype=np.float32), sr).T.astype(np.float32)
    if shifted.shape[0] > orig_len:
        shifted = shifted[:orig_len]
    elif shifted.shape[0] < orig_len:
        shifted = np.vstack([shifted, np.zeros((orig_len - shifted.shape[0], shifted.shape[1]), dtype=np.float32)])
    return shifted


def _separate_drums_stem(ctx: JobContext, inst_wav: Path, drums_model: str = "htdemucs_ft.yaml"):
    """
    将伴奏拆分为 drums.wav 与 no_drums.wav（带 workspace 缓存），供鼓组免疫伴奏变调使用。
    返回 (drums_wav, no_drums_wav)，若依赖/模型不可用则抛出异常由调用方优雅回退。
    """
    import shutil
    import numpy as np
    import soundfile as sf
    from audio_separator.separator import Separator

    from ..schema.config import get_config
    from ..utils.audio import free_cuda_cache

    drums_cache = ctx.job_dir / "inst_drums.wav"
    nodrums_cache = ctx.job_dir / "inst_no_drums.wav"
    if drums_cache.is_file() and nodrums_cache.is_file() and drums_cache.stat().st_size > 10000:
        return drums_cache, nodrums_cache

    tmp_dir = ctx.job_dir / "_drums_split_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(
        output_dir=str(tmp_dir),
        model_file_dir=str(get_config().separator_model_dir),
        output_format="WAV",
        output_single_stem="Drums",
        normalization_threshold=1.0,
        use_soundfile=True,
        use_autocast=True,
    )
    sep.load_model(model_filename=drums_model)
    outputs = sep.separate(str(inst_wav))
    del sep
    free_cuda_cache()

    drums_out = None
    for f in outputs:
        fp = Path(f) if Path(f).is_absolute() else (tmp_dir / f)
        if fp.is_file() and "drum" in fp.name.lower():
            drums_out = fp
            break
    if drums_out is None:
        raise RuntimeError("鼓组分离未产出有效 Drums 文件")

    iy, sr = sf.read(str(inst_wav), dtype="float32")
    dy, dsr = sf.read(str(drums_out), dtype="float32")
    if iy.ndim == 1:
        iy = np.stack([iy, iy], axis=1)
    if dy.ndim == 1:
        dy = np.stack([dy, dy], axis=1)
    if dsr != sr:
        import librosa

        dy = np.stack(
            [librosa.resample(dy[:, 0], orig_sr=dsr, target_sr=sr), librosa.resample(dy[:, 1], orig_sr=dsr, target_sr=sr)],
            axis=1,
        ).astype(np.float32)
    n = min(len(iy), len(dy))
    drums_arr = np.zeros_like(iy, dtype=np.float32)
    drums_arr[:n] = dy[:n, : iy.shape[1]]
    nodrums_arr = (iy - drums_arr).astype(np.float32)

    sf.write(str(drums_cache), drums_arr, sr, subtype="FLOAT")
    sf.write(str(nodrums_cache), nodrums_arr, sr, subtype="FLOAT")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return drums_cache, nodrums_cache


@DSP_NODES.register("inst_pitch_shift")
class InstPitchShiftNode(DspNodePlugin):
    """伴奏无损等速升降调（支持「鼓组免疫」只移调谐波声部 + pedalboard / signalsmith 后端）"""

    description = "伴奏无损等速升降调（支持 preserve_drums 鼓组免疫变调 + pedalboard / signalsmith）"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        inst_wav = Path(inputs["inst_wav"])
        semitones = int(params.get("semitones", 0))
        if semitones == 0:
            return inputs

        preserve_drums = bool(params.get("preserve_drums", False))
        backend = str(params.get("backend", "pedalboard"))
        drums_model = str(params.get("drums_model", "htdemucs_ft.yaml"))
        suffix = "_nodrums" if preserve_drums else ""
        shifted_wav = ctx.job_dir / f"instrumental_pitch_{semitones:+d}{suffix}.wav"
        if shifted_wav.is_file() and shifted_wav.stat().st_size > 10000:
            print(f"[*] [DSP: inst_pitch_shift] 复用已缓存变调伴奏: {shifted_wav.name}")
            return {**inputs, "inst_wav": shifted_wav}

        import numpy as np
        import soundfile as sf

        if preserve_drums:
            try:
                sep_fn = params.get("_drum_separator") or _separate_drums_stem
                drums_wav, nodrums_wav = sep_fn(ctx, inst_wav, drums_model)
                drums_y, dsr = sf.read(str(drums_wav), dtype="float32")
                harm_y, hsr = sf.read(str(nodrums_wav), dtype="float32")
                if drums_y.ndim == 1:
                    drums_y = np.stack([drums_y, drums_y], axis=1)
                if harm_y.ndim == 1:
                    harm_y = np.stack([harm_y, harm_y], axis=1)
                print(f"[*] [DSP: inst_pitch_shift] 鼓组免疫变调 ({semitones:+d} 半音, backend={backend})：仅移调谐波声部，原样保留鼓点瞬态...")
                harm_shifted = _pitch_shift_array(harm_y, hsr, semitones, backend=backend)
                n = min(len(drums_y), len(harm_shifted))
                merged = np.zeros((max(len(drums_y), len(harm_shifted)), 2), dtype=np.float32)
                merged[: len(harm_shifted)] += harm_shifted[:, :2]
                merged[: len(drums_y)] += drums_y[:, :2]
                sf.write(str(shifted_wav), merged[:n].astype(np.float32), hsr, subtype="FLOAT")
                return {**inputs, "inst_wav": shifted_wav}
            except Exception as exc:
                print(f"[!] 鼓组分离不可用 ({exc})，优雅回退至全伴奏等速变调")

        print(f"[*] [DSP: inst_pitch_shift] 等速变调伴奏 ({semitones:+d} 半音, backend={backend})...")
        audio, sr = sf.read(str(inst_wav), dtype="float32")
        shifted = _pitch_shift_array(audio, sr, semitones, backend=backend)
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
    """EBU R128 纯线性响度母带 + 4x 过采样真峰值透明限幅（彻底杜绝 FFmpeg loudnorm 静默回退 dynamic AGC 破坏动态）"""

    description = "EBU R128 纯线性响度标准化 + 4x 过采样真峰值限幅与 MP3/FLAC 母带导出"

    @staticmethod
    def _measure_lufs(ffmpeg_bin: str, in_wav: Path, af: str) -> Optional[Dict[str, Any]]:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(in_wav),
                "-af",
                af,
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
        return json.loads(m.group(0)) if m else None

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        raw_mix_wav = Path(inputs["pre_master_wav"])
        output_mp3 = Path(inputs["output_mp3"])
        output_mp3.parent.mkdir(parents=True, exist_ok=True)

        target_i = float(params.get("target_lufs", -14.0))
        target_tp = float(params.get("target_tp", -1.0))
        target_lra = float(params.get("target_lra", 14.0))
        export_flac = bool(params.get("export_flac", True))
        lossless_master_48k24 = bool(params.get("lossless_master_48k24", False))
        export_flac_sr_param = params.get("export_flac_sr")
        export_flac_bit_depth = int(params.get("export_flac_bit_depth", 24))
        if lossless_master_48k24:
            flac_sr = int(export_flac_sr_param) if export_flac_sr_param is not None else 48000
            flac_bits = 24
        elif export_flac_sr_param is not None:
            flac_sr = int(export_flac_sr_param)
            flac_bits = export_flac_bit_depth
        else:
            flac_sr = 44100
            flac_bits = export_flac_bit_depth
        flac_sample_fmt = "s16" if flac_bits <= 16 else "s32"
        master_mode = str(params.get("mode", "linear_true_peak")).lower().strip()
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

        st = self._measure_lufs(
            ctx.ffmpeg_bin,
            raw_mix_wav,
            f"{glue_prefix}loudnorm=I={target_i}:TP={target_tp}:LRA={max(target_lra, 20.0)}:print_format=json",
        )
        glue_str = f" | glue=on(ratio={params.get('glue_ratio', 1.6)})" if glue_enabled else ""
        if st and master_mode == "linear_true_peak":
            in_i = float(st["input_i"])
            in_tp = float(st["input_tp"])
            gain_db = float(target_i - in_i)
            # 留 0.15 dB 余量应对 MP3 编码器的微弱滤波过冲，确保成品真峰值严格 <= target_tp
            tp_limit_lin = min(0.99, max(0.1, float(10.0 ** ((target_tp - 0.15) / 20.0))))

            def _build_linear_chain(g_db: float) -> str:
                return (
                    f"{glue_prefix}volume={g_db:+.3f}dB,"
                    f"aresample=176400,"
                    f"alimiter=limit={tp_limit_lin:.5f}:attack=1.5:release=60:level=disabled,"
                    f"aresample=44100"
                )

            ln_filter = _build_linear_chain(gain_db)
            # 若线性抬升后峰值超出限幅器阈值较多，做一次快速响度闭环补偿（仍保持纯线性增益，零动态倒挂）
            if in_tp + gain_db > target_tp + 0.5:
                st2 = self._measure_lufs(
                    ctx.ffmpeg_bin,
                    raw_mix_wav,
                    f"{ln_filter},loudnorm=I={target_i}:TP={target_tp}:LRA=20:print_format=json",
                )
                if st2:
                    post_i = float(st2["input_i"])
                    corr = float(max(-1.5, min(1.5, target_i - post_i)))
                    if abs(corr) >= 0.25:
                        gain_db += corr
                        ln_filter = _build_linear_chain(gain_db)
            print(
                f"[*] [DSP: two_pass_loudnorm] linear_true_peak | input_I={in_i:.2f} LUFS (TP={in_tp:.2f}) | "
                f"gain={gain_db:+.2f}dB -> target={target_i} LUFS / {target_tp} dBTP{glue_str}"
            )
        elif st:
            eff_lra = max(target_lra, float(st["input_lra"]) + 1.0)
            ln_filter = (
                f"{glue_prefix}loudnorm=I={target_i}:TP={target_tp}:LRA={eff_lra:.1f}:"
                f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
                f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
                f"offset={st['target_offset']}:linear=true"
            )
            print(
                f"[*] [DSP: two_pass_loudnorm] ffmpeg_loudnorm | input_I={st['input_i']} LUFS -> "
                f"target={target_i} LUFS / {target_tp} dBTP (LRA={eff_lra:.1f}){glue_str}"
            )
        else:
            ln_filter = f"{glue_prefix}loudnorm=I={target_i}:TP={target_tp}:LRA={max(target_lra, 14.0)}"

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
                    str(flac_sr),
                    "-ac",
                    "2",
                    "-c:a",
                    "flac",
                    "-sample_fmt",
                    flac_sample_fmt,
                    "-bits_per_raw_sample",
                    str(flac_bits),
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
        match_wet_ref = bool(params.get("match_wet_reference", True))
        max_window_sec = max(8.0, float(params.get("max_window_sec", 25.0)))

        voc_y, sr = sf.read(str(voc_wav), dtype="float32")
        orig_v, ov_sr = sf.read(str(ctx.clean_vocals_wav), dtype="float32")
        inst_y, isr = sf.read(str(inst_wav), dtype="float32")
        orig_inst_path = ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else inst_wav
        orig_i, oisr = sf.read(str(orig_inst_path), dtype="float32")
        if voc_y.ndim == 1:
            voc_y = np.stack([voc_y, voc_y], axis=1)
        vm = voc_y.mean(axis=1)
        ovm = orig_v.mean(axis=1) if orig_v.ndim > 1 else orig_v
        if match_wet_ref and ctx.reverb_tail_wav.is_file():
            rev_y, rsr = sf.read(str(ctx.reverb_tail_wav), dtype="float32")
            rm = rev_y.mean(axis=1) if rev_y.ndim > 1 else rev_y
            if rsr == ov_sr:
                nr = min(len(ovm), len(rm))
                ovm = ovm.copy()
                ovm[:nr] = ovm[:nr] + rm[:nr]
        im = inst_y.mean(axis=1) if inst_y.ndim > 1 else inst_y
        oim = orig_i.mean(axis=1) if orig_i.ndim > 1 else orig_i

        # 超长段落自动细分为 15-25s 子窗口，平滑贴合长副歌/过渡段的动态层次
        sub_spans = []
        for sec in sections:
            t0 = float(sec["start_sec"])
            t1 = float(sec["end_sec"])
            dur_s = t1 - t0
            if dur_s <= max_window_sec * 1.4:
                sub_spans.append((t0, t1))
            else:
                n_sub = max(2, int(round(dur_s / max_window_sec)))
                step_s = dur_s / n_sub
                for k in range(n_sub):
                    sub_spans.append((t0 + k * step_s, t0 + (k + 1) * step_s))

        n_samples = len(vm)
        gain_db_curve = np.zeros(n_samples, dtype=np.float32)
        for t0, t1 in sub_spans:
            s0 = max(0, int(round(t0 * sr)))
            s1 = min(n_samples, int(round(t1 * sr)))
            if s1 - s0 < int(sr * 0.4):
                continue
            ov0, ov1 = min(len(ovm), int(round(t0 * ov_sr))), min(len(ovm), int(round(t1 * ov_sr)))
            i0, i1 = min(len(im), int(round(t0 * isr))), min(len(im), int(round(t1 * isr)))
            oi0, oi1 = min(len(oim), int(round(t0 * oisr))), min(len(oim), int(round(t1 * oisr)))
            if ov1 - ov0 < 512 or i1 - i0 < 512 or oi1 - oi0 < 512:
                continue
            # 仅在原唱活跃帧上计算 V/I 比，避免长休止或混响尾拉偏段落响度估计
            ov_seg = ovm[ov0:ov1]
            v_seg = vm[s0:s1]
            i_seg = im[i0:i1]
            oi_seg = oim[oi0:oi1]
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
                    hop_oi = max(1, len(oi_seg) // nf_ov)
                    if (
                        nf_ov * hop_v <= len(v_seg)
                        and nf_ov * hop_i <= len(i_seg)
                        and nf_ov * hop_oi <= len(oi_seg)
                    ):
                        ov_act = ov_f[act].ravel()
                        v_act = v_seg[: nf_ov * hop_v].reshape(nf_ov, hop_v)[act].ravel()
                        i_act = i_seg[: nf_ov * hop_i].reshape(nf_ov, hop_i)[act].ravel()
                        oi_act = oi_seg[: nf_ov * hop_oi].reshape(nf_ov, hop_oi)[act].ravel()
                        orig_vi = _k_weighted_rms_db(ov_act, ov_sr) - _k_weighted_rms_db(oi_act, oisr)
                        curr_vi = _k_weighted_rms_db(v_act, sr) - _k_weighted_rms_db(i_act, isr)
                        used_active = True
            if not used_active:
                orig_vi = _k_weighted_rms_db(ov_seg, ov_sr) - _k_weighted_rms_db(oi_seg, oisr)
                curr_vi = _k_weighted_rms_db(v_seg, sr) - _k_weighted_rms_db(i_seg, isr)
            delta = float(np.clip((orig_vi + brightness_offset_db) - curr_vi, -max_adj_db, max_adj_db))
            gain_db_curve[s0:s1] = delta

        # 1.5s 平滑过渡防止段落边界跳变
        from scipy.ndimage import uniform_filter1d

        smooth_db = uniform_filter1d(gain_db_curve, size=max(1, int(sr * 1.5)))
        gain_lin = (10.0 ** (smooth_db / 20.0)).astype(np.float32)
        out = (voc_y * gain_lin[:, None]).astype(np.float32)
        sf.write(str(out_wav), out, sr, subtype="FLOAT")
        # 同步将相同的平滑增益包络应用到 dry_vocal_wav（若存在），保持干湿参考一致供混响门禁审计
        out_state = {**inputs, "vocal_wav": out_wav}
        if inputs.get("dry_vocal_wav") and Path(inputs["dry_vocal_wav"]).is_file():
            dry_y, dsr = sf.read(str(inputs["dry_vocal_wav"]), dtype="float32")
            if dsr == sr and len(dry_y) > 0:
                if dry_y.ndim == 1:
                    dry_y = np.stack([dry_y, dry_y], axis=1)
                nd = min(len(dry_y), len(gain_lin))
                dry_matched = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_vi_match_dry.wav"
                dry_out = dry_y.copy()
                dry_out[:nd] = (dry_y[:nd] * gain_lin[:nd, None]).astype(np.float32)
                sf.write(str(dry_matched), dry_out, sr, subtype="FLOAT")
                out_state["dry_vocal_wav"] = dry_matched
        print(
            f"[*] [DSP: section_vi_matcher] spans={len(sub_spans)} | "
            f"offset={brightness_offset_db:+.1f}dB | max_adj=±{max_adj_db:.1f}dB | wet_ref={match_wet_ref}"
        )
        return out_state


def _hz_to_erb(f_hz):
    import numpy as np

    return 21.4 * np.log10(0.00437 * np.maximum(f_hz, 0.0) + 1.0)


def _erb_to_hz(erb):
    import numpy as np

    return (np.power(10.0, erb / 21.4) - 1.0) / 0.00437


def _compute_erb_duck_mask(
    S_voc,
    Z_carrier,
    freqs,
    sr: int,
    hop: int,
    lo_hz: float,
    hi_hz: float,
    num_bands: int,
    max_duck_db: float,
    attack_sec: float = 0.012,
    release_sec: float = 0.120,
):
    """按 Glasberg-Moore ERB 心理声学临界频带计算单通道（Mid 或 Side）零相位动态频谱避让增益矩阵。"""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    gain_mat = np.ones_like(S_voc, dtype=np.float32)
    if max_duck_db <= 1e-3 or hi_hz <= lo_hz + 50.0:
        return gain_mat

    hi_eff = min(hi_hz, sr * 0.46)
    erb_edges = np.linspace(float(_hz_to_erb(lo_hz)), float(_hz_to_erb(hi_eff)), max(4, int(num_bands)) + 1)
    edges = _erb_to_hz(erb_edges)
    nf = S_voc.shape[1]
    a_c = float(np.exp(-(hop / float(sr)) / max(attack_sec, 0.002)))
    r_c = float(np.exp(-(hop / float(sr)) / max(release_sec, 0.015)))

    for b in range(len(edges) - 1):
        bm = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(bm):
            continue
        v_e = np.sqrt(np.mean(S_voc[bm] ** 2, axis=0) + 1e-12)
        c_e = np.sqrt(np.mean(np.abs(Z_carrier[bm]) ** 2, axis=0) + 1e-12)
        v_th = max(float(np.percentile(v_e, 85)) * 0.15, 1e-4)
        c_th = max(float(np.percentile(c_e, 85)) * 0.10, 1e-4)
        # 仅当人声与伴奏载体在该 ERB 临界频带同时活跃竞争时触发温和让位
        v_act = np.clip((v_e - v_th) / (v_th * 3.0 + 1e-6), 0.0, 1.0)
        c_comp = np.clip(c_e / (v_e * 0.5 + c_th + 1e-6), 0.0, 1.0)
        conflict = v_act * c_comp
        env = np.zeros(nf, dtype=np.float32)
        cur = 0.0
        for t_i in range(nf):
            x = float(conflict[t_i])
            c = a_c if x > cur else r_c
            cur = c * cur + (1.0 - c) * x
            env[t_i] = cur
        band_gain = (10.0 ** (-max_duck_db * env / 20.0)).astype(np.float32)
        gain_mat[bm, :] = band_gain[None, :]

    # 频域轻平滑消除相邻 ERB 频带硬边界振铃
    gain_mat = gaussian_filter1d(gain_mat, sigma=1.4, axis=0).astype(np.float32)
    return gain_mat


@DSP_NODES.register("spectral_pocket_mix")
@DSP_NODES.register("spectral_unmask_mix")
class SpectralPocketMixNode(DspNodePlugin):
    """ERB 28 频带 M/S 双通道频谱解掩蔽混音（Trackspacer 原理：Mid 全带深让位 + Side 高频吉他/镲片碰撞区轻让位）"""

    description = "ERB 28 频带 M/S 频谱解掩蔽混音 (Mid 280-7500Hz 深让位 + Side 1800-7500Hz 吉他/镲片碰撞区轻让位)"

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
        max_duck_db = max(0.0, min(abs(float(params.get("max_duck_db", 2.8))), 4.5))
        lo_hz = float(params.get("lo_hz", 280.0))
        hi_hz = float(params.get("hi_hz", 7500.0))
        num_bands = max(8, min(48, int(params.get("num_bands", 28))))
        side_duck_db = max(0.0, min(abs(float(params.get("side_duck_db", 1.5))), 3.0))
        side_lo_hz = float(params.get("side_lo_hz", 1800.0))
        side_hi_hz = float(params.get("side_hi_hz", 7500.0))
        attack_sec = max(0.002, float(params.get("spectral_attack_ms", 12.0)) / 1000.0)
        release_sec = max(0.015, float(params.get("spectral_release_ms", 120.0)) / 1000.0)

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

        # M/S 分离伴奏：Mid 全碰撞带深避让 + Side 仅 1.8k-7.5kHz 吉他/镲片碰撞区轻避让（低频立体声铺底 100% 零损伤）
        inst_mid = 0.5 * (iy[:, 0] + iy[:, 1])
        inst_side = 0.5 * (iy[:, 0] - iy[:, 1])
        voc_mono = 0.5 * (vy[:, 0] + vy[:, 1])

        n_fft = 2048
        hop = 512
        S_voc = np.abs(librosa.stft(voc_mono, n_fft=n_fft, hop_length=hop))
        Z_mid = librosa.stft(inst_mid, n_fft=n_fft, hop_length=hop)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

        mid_gain = _compute_erb_duck_mask(
            S_voc,
            Z_mid,
            freqs,
            sr=sr,
            hop=hop,
            lo_hz=lo_hz,
            hi_hz=hi_hz,
            num_bands=num_bands,
            max_duck_db=max_duck_db,
            attack_sec=attack_sec,
            release_sec=release_sec,
        )
        mid_carved = librosa.istft(Z_mid * mid_gain, hop_length=hop, length=n).astype(np.float32)

        if side_duck_db > 1e-3:
            Z_side = librosa.stft(inst_side, n_fft=n_fft, hop_length=hop)
            side_bands = max(8, num_bands // 2)
            side_gain = _compute_erb_duck_mask(
                S_voc,
                Z_side,
                freqs,
                sr=sr,
                hop=hop,
                lo_hz=side_lo_hz,
                hi_hz=side_hi_hz,
                num_bands=side_bands,
                max_duck_db=side_duck_db,
                attack_sec=attack_sec,
                release_sec=release_sec,
            )
            side_carved = librosa.istft(Z_side * side_gain, hop_length=hop, length=n).astype(np.float32)
        else:
            side_carved = inst_side

        inst_out = np.stack([mid_carved + side_carved, mid_carved - side_carved], axis=1)
        carved_inst_wav = ctx.job_dir / "mix_carved_inst.wav"
        sf.write(str(carved_inst_wav), inst_out.astype(np.float32), sr, subtype="FLOAT")
        mixed = vy + inst_out

        harm_cfg = params.get("harmony_cfg") or {}
        if harmony_wav is not None and Path(harmony_wav).is_file() and Path(harmony_wav).stat().st_size > 10000:
            from scipy.signal import butter, sosfiltfilt

            h_hp_hz = float(harm_cfg.get("hp_hz", 150.0))
            h_lp_hz = float(harm_cfg.get("lp_hz", 10500.0))
            h_mid_scale = float(harm_cfg.get("mid_scale", 0.85))
            h_side_scale = float(harm_cfg.get("side_scale", 1.25))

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
            # 和声轨独立高通/低通与 M/S 立体声展宽，避免与中置主唱打架
            if len(hy_seg) > 64 and sr > 400:
                if h_hp_hz > 20.0:
                    sos_hp = butter(2, min(h_hp_hz / (sr * 0.5), 0.45), btype="high", output="sos")
                    hy_seg = sosfiltfilt(sos_hp, hy_seg, axis=0).astype(np.float32)
                if 2000.0 < h_lp_hz < sr * 0.48:
                    sos_lp = butter(2, h_lp_hz / (sr * 0.5), btype="low", output="sos")
                    hy_seg = sosfiltfilt(sos_lp, hy_seg, axis=0).astype(np.float32)
            h_mid = 0.5 * (hy_seg[:, 0] + hy_seg[:, 1]) * h_mid_scale
            h_side = 0.5 * (hy_seg[:, 0] - hy_seg[:, 1]) * h_side_scale
            hy_wide = np.stack([h_mid + h_side, h_mid - h_side], axis=1)
            mixed = mixed + hy_wide * h_gain

        sf.write(str(raw_mix_wav), mixed.astype(np.float32), sr, subtype="FLOAT")
        print(
            f"[*] [DSP: spectral_pocket_mix] {num_bands}-band ERB M/S unmask "
            f"(Mid {lo_hz:.0f}-{hi_hz:.0f}Hz max=-{max_duck_db:.1f}dB | "
            f"Side {side_lo_hz:.0f}-{side_hi_hz:.0f}Hz max=-{side_duck_db:.1f}dB)"
        )
        return {**inputs, "pre_master_wav": raw_mix_wav, "carved_inst_wav": carved_inst_wav}
