#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/separators/roformer_4stem.py - 音源获取 + BS-RoFormer/Mel-Band 四轨分离插件
"""

import os
import sys
import time
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Tuple

from ..env import (
    CACHE_DIR,
    SEPARATOR_MODEL_DIR,
    free_cuda_cache,
    get_audio_duration,
    is_url,
    log_banner,
    sanitize_filename,
)
from ..interfaces import JobContext, SeparatorPlugin
from ..registry import SEPARATORS

BS_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"


def acquire_source_audio(
    source: str,
    ctx: JobContext,
    preview: bool = False,
) -> Tuple[Path, str]:
    """支持抖音分享口令（可选 douyin_extractor）、B站/YouTube URL (yt-dlp UTF-8) 与本地音频文件统一转为 44.1kHz WAV。"""
    try:
        from douyin_extractor import download_douyin_audio, is_douyin_input
    except ImportError:
        download_douyin_audio = None  # type: ignore[assignment]
        is_douyin_input = lambda _s: False  # type: ignore[assignment]

    t0 = time.perf_counter()
    log_banner("Stage 1a [音源获取与预处理]")
    raw_wav = ctx.job_dir / "01_raw_source.wav"

    if is_douyin_input(source):
        wav_out, song_title, raw_mp3 = download_douyin_audio(
            source_text_or_url=source,
            output_dir=ctx.job_dir,
            output_format="wav",
            keep_mp3_in_output=True,
        )
        if wav_out.resolve() != raw_wav.resolve():
            shutil.move(str(wav_out), str(raw_wav))
        if raw_mp3:
            print(f"[+] 抖音原曲 MP3 已归档: {raw_mp3}")
    elif is_url(source):
        title_env = os.environ.copy()
        title_env["PYTHONIOENCODING"] = "utf-8"
        title_res = subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--cache-dir",
                str(CACHE_DIR / "yt-dlp"),
                "--print",
                "%(title)s",
                source,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=title_env,
        )
        if title_res.returncode == 0 and (title_res.stdout or "").strip():
            song_title = sanitize_filename(title_res.stdout.strip().splitlines()[0])
        else:
            song_title = f"web_audio_{int(time.time())}"

        out_tmpl = str(ctx.job_dir / "yt_download.%(ext)s")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--cache-dir",
                str(CACHE_DIR / "yt-dlp"),
                "--ffmpeg-location",
                str(Path(ctx.ffmpeg_bin).parent),
                "-x",
                "--audio-format",
                "wav",
                "--audio-quality",
                "0",
                "-o",
                out_tmpl,
                source,
            ],
            check=True,
        )
        downloaded = list(ctx.job_dir.glob("yt_download.*"))
        if not downloaded:
            raise RuntimeError("yt-dlp 下载完成但未找到音频文件")
        shutil.move(str(downloaded[0]), str(raw_wav))
    else:
        src_path = Path(source).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"本地音频文件不存在: {src_path}")
        song_title = sanitize_filename(src_path.stem)
        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(raw_wav),
            ],
            check=True,
        )

    duration = get_audio_duration(raw_wav, ctx.ffprobe_bin)
    if preview:
        start_sec = 45.0
        clip_len = 30.0
        if duration is not None and duration <= start_sec + 1.0:
            start_sec = max(0.0, (duration - clip_len) / 2.0) if duration > clip_len else 0.0
        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_sec:.3f}",
                "-t",
                f"{clip_len:.3f}",
                "-i",
                str(raw_wav),
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(ctx.input_wav),
            ],
            check=True,
        )
    else:
        shutil.copy2(raw_wav, ctx.input_wav)

    ctx.song_title = song_title
    clip_dur = get_audio_duration(ctx.input_wav, ctx.ffprobe_bin) or 0.0
    try:
        from ..auditors.separation_auditor import inspect_audio_source_quality

        sq = inspect_audio_source_quality(ctx.input_wav)
        ctx.metadata["source_quality"] = sq
        if sq.get("is_low_bitrate_suspect"):
            print(f"[!] 输入音源有效高频截止约 {sq['effective_cutoff_hz']:.0f}Hz（疑似低码率压缩音频）")
    except Exception:
        pass
    print(f"[✓] 音源就绪: {song_title} ({clip_dur:.2f}s) | 耗时: {time.perf_counter() - t0:.2f}s")
    return ctx.input_wav, song_title


def build_blended_clean_vocals(
    ctx: JobContext,
    dereverb_blend: float,
    out_wav: Path,
    pre_gate_enabled: bool = False,
    pre_gate_threshold: float = 0.015,
) -> Path:
    """
    根据 recipe 指定的 dereverb_blend 与可选前级门限，将去混响干声 (dereverb_raw.wav / clean_vocals.wav) 与
    原始单人主唱 (vocals.wav) 按比例融合，并施加防过载安全限幅。
    默认关闭前级硬门限 (pre_gate_enabled=False)，以完整保留抒情慢歌的气声过渡与句尾衰减。
    """
    import numpy as np
    import soundfile as sf

    raw_der = ctx.job_dir / "dereverb_raw.wav"
    base_dry = raw_der if raw_der.is_file() else ctx.clean_vocals_wav
    if not base_dry.is_file():
        raise FileNotFoundError(f"缺少去混响干声文件: {base_dry}")

    gate_suffix = (
        f",agate=threshold={float(pre_gate_threshold):.4f}:ratio=6:attack=5:release=140:range=0.0001"
        if pre_gate_enabled
        else ""
    )

    if 0.0 < dereverb_blend < 0.99 and ctx.vocals_wav.is_file():
        der_w = round(float(dereverb_blend), 3)
        raw_w = round(1.0 - der_w, 3)
        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(base_dry),
                "-i",
                str(ctx.vocals_wav),
                "-filter_complex",
                f"[0:a]volume={der_w}[a0];[1:a]volume={raw_w}[a1];"
                f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=0,volume=2.0,"
                f"highpass=f=65{gate_suffix}[out]",
                "-map",
                "[out]",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(out_wav),
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(base_dry),
                "-af",
                f"highpass=f=65{gate_suffix}",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(out_wav),
            ],
            check=True,
        )

    audio_data, sr = sf.read(str(out_wav), dtype="float32")
    peak = float(np.max(np.abs(audio_data))) if audio_data.size else 0.0
    if peak > 0.794:
        audio_data = audio_data * (0.794 / peak)
        sf.write(str(out_wav), audio_data, sr, subtype="PCM_16")
    return out_wav


@SEPARATORS.register("roformer_4stem")
class Roformer4StemSeparator(SeparatorPlugin):
    """BS-RoFormer + Mel-Band RoFormer Karaoke + Dereverb Mel-Band RoFormer 四轨高精分离插件"""

    description = "BS-RoFormer + Karaoke + Dereverb 四轨分离（输出主唱/干声/混响尾/和声/纯伴奏）"

    def separate(self, ctx: JobContext, params: Dict[str, Any]) -> Dict[str, Path]:
        from audio_separator.separator import Separator

        t0 = time.perf_counter()
        log_banner("Stage 1b [四轨高精人声分离: roformer_4stem]")

        roformer_model = params.get("roformer_model", BS_ROFORMER_MODEL)
        karaoke_model = params.get("karaoke_model", KARAOKE_MODEL)
        dereverb_model = params.get("dereverb_model", DEREVERB_MODEL)
        dereverb_blend = float(params.get("dereverb_blend", 0.85))

        mdxc_params = {
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": 1,
            "overlap": None,
            "pitch_shift": 0,
        }

        # 1. BS-RoFormer 人声/伴奏分离
        sep1 = Separator(
            output_dir=str(ctx.job_dir),
            model_file_dir=str(SEPARATOR_MODEL_DIR),
            output_format="WAV",
            normalization_threshold=0.9,
            use_autocast=True,
            chunk_duration=60,
            mdxc_params=mdxc_params,
        )
        sep1.load_model(model_filename=roformer_model)
        out1 = sep1.separate(
            str(ctx.input_wav),
            custom_output_names={"Vocals": "vocals_all", "Instrumental": "instrumental_base"},
        )
        for f in out1:
            fp = Path(f) if Path(f).is_absolute() else (ctx.job_dir / f)
            nl = fp.name.lower()
            if "vocal" in nl and fp.resolve() != ctx.vocals_all_wav.resolve():
                shutil.move(str(fp), str(ctx.vocals_all_wav))
            elif ("instrument" in nl or "other" in nl) and fp.resolve() != ctx.instrumental_base_wav.resolve():
                shutil.move(str(fp), str(ctx.instrumental_base_wav))
        del sep1
        free_cuda_cache()

        # 2. 剥离副歌和声/伴唱
        sep2 = Separator(
            output_dir=str(ctx.job_dir),
            model_file_dir=str(SEPARATOR_MODEL_DIR),
            output_format="WAV",
            normalization_threshold=0.9,
            use_autocast=True,
            chunk_duration=60,
            mdxc_params=mdxc_params,
        )
        sep2.load_model(model_filename=karaoke_model)
        out2 = sep2.separate(
            str(ctx.vocals_all_wav),
            custom_output_names={
                "Vocals": "vocals",
                "vocals": "vocals",
                "Instrumental": "backing_vocals",
                "instrumental": "backing_vocals",
            },
        )
        del sep2
        free_cuda_cache()

        if not (ctx.vocals_wav.is_file() and ctx.backing_vocals_wav.is_file()):
            for f in out2:
                fp = Path(f) if Path(f).is_absolute() else (ctx.job_dir / f)
                nl = fp.name.lower()
                if "vocal" in nl and "backing" not in nl and fp.resolve() != ctx.vocals_wav.resolve():
                    shutil.move(str(fp), str(ctx.vocals_wav))
                elif ("instrument" in nl or "backing" in nl or "other" in nl) and fp.resolve() != ctx.backing_vocals_wav.resolve():
                    shutil.move(str(fp), str(ctx.backing_vocals_wav))

        if ctx.vocals_wav.is_file() and ctx.backing_vocals_wav.is_file():
            subprocess.run(
                [
                    ctx.ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(ctx.instrumental_base_wav),
                    "-i",
                    str(ctx.backing_vocals_wav),
                    "-filter_complex",
                    "[0:a]volume=1.0[inst];[1:a]volume=0.75[bg];"
                    "[inst][bg]amix=inputs=2:duration=first:dropout_transition=0,volume=2.0[out]",
                    "-map",
                    "[out]",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    str(ctx.instrumental_wav),
                ],
                check=True,
            )
        else:
            shutil.copy2(ctx.vocals_all_wav, ctx.vocals_wav)
            shutil.copy2(ctx.instrumental_base_wav, ctx.instrumental_wav)

        # 3. 去混响（保留 dereverb_raw.wav 供 convert 阶段按 recipe 动态调整 dereverb_blend）
        raw_der = ctx.job_dir / "dereverb_raw.wav"
        sep3 = Separator(
            output_dir=str(ctx.job_dir),
            model_file_dir=str(SEPARATOR_MODEL_DIR),
            output_format="WAV",
            normalization_threshold=0.9,
            use_autocast=True,
            chunk_duration=60,
            mdxc_params=mdxc_params,
        )
        sep3.load_model(model_filename=dereverb_model)
        out3 = sep3.separate(
            str(ctx.vocals_wav),
            custom_output_names={
                "No Echo": "dereverb_raw",
                "No Reverb": "dereverb_raw",
                "noreverb": "dereverb_raw",
                "Dry": "dereverb_raw",
                "dry": "dereverb_raw",
                "Vocals": "dereverb_raw",
                "Echo": "reverb_tail",
                "Reverb": "reverb_tail",
                "reverb": "reverb_tail",
                "No Dry": "reverb_tail",
                "Instrumental": "reverb_tail",
            },
        )
        del sep3
        free_cuda_cache()

        if not raw_der.is_file():
            for f in out3:
                fp = Path(f) if Path(f).is_absolute() else (ctx.job_dir / f)
                nl = fp.name.lower()
                if any(k in nl for k in ("noreverb", "no_reverb", "no_echo", "clean")) or (
                    "dry" in nl and "no_dry" not in nl
                ):
                    shutil.move(str(fp), str(raw_der))
                    break

        build_blended_clean_vocals(ctx, dereverb_blend=dereverb_blend, out_wav=ctx.clean_vocals_wav)
        print(f"[✓] 四轨分离完成 | 耗时: {time.perf_counter() - t0:.2f}s")
        return {
            "clean_vocals": ctx.clean_vocals_wav,
            "dereverb_raw": raw_der,
            "vocals": ctx.vocals_wav,
            "backing_vocals": ctx.backing_vocals_wav,
            "reverb_tail": ctx.reverb_tail_wav,
            "instrumental_base": ctx.instrumental_base_wav,
            "instrumental": ctx.instrumental_wav,
        }
