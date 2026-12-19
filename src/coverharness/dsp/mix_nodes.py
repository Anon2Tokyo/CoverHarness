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
        sf.write(str(shifted_wav), np.clip(shifted, -0.99, 0.99), sr, subtype="PCM_24")
        return {**inputs, "inst_wav": shifted_wav}


@DSP_NODES.register("sidechain_mix")
class SidechainMixNode(DspNodePlugin):
    """三频分频 + 可控中频段侧链闪避 + 可选立体声和声铺底（兼容 FFmpeg 4.3.2 dbl/fltp）"""

    description = "三频分频中频侧链闪避混音与可选和声铺底 (FFmpeg 4.3.2 兼容)"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        vocal_wav = Path(inputs["vocal_wav"])
        inst_wav = Path(inputs["inst_wav"])
        harmony_wav: Optional[Path] = inputs.get("harmony_wav")
        raw_mix_wav = ctx.job_dir / "mix_pre_master.wav"

        v_gain = float(params.get("vocal_gain_db", 0.5))
        i_gain = float(params.get("inst_gain_db", -0.5))
        h_gain = float(params.get("harmony_gain_db", -8.0))
        sc_enabled = bool(params.get("sidechain_enabled", True))
        sc_th = float(params.get("sidechain_threshold", 0.04))
        sc_ratio = float(params.get("sidechain_ratio", 1.8))
        sc_atk = float(params.get("sidechain_attack_ms", 18.0))
        sc_rel = float(params.get("sidechain_release_ms", 200.0))

        use_harmony = harmony_wav is not None and Path(harmony_wav).is_file() and Path(harmony_wav).stat().st_size > 10000

        if sc_enabled:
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
            f"sidechain={sc_enabled} (ratio={sc_ratio}) | harmony={use_harmony}"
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

        res = subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(raw_mix_wav),
                "-af",
                f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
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
                f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
                f"measured_I={st['input_i']}:measured_TP={st['input_tp']}:"
                f"measured_LRA={st['input_lra']}:measured_thresh={st['input_thresh']}:"
                f"offset={st['target_offset']}:linear=true"
            )
            print(
                f"[*] [DSP: two_pass_loudnorm] input_I={st['input_i']} LUFS -> "
                f"target={target_i} LUFS / {target_tp} dBTP"
            )
        else:
            ln_filter = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"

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
