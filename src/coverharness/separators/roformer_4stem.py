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
from typing import Any, Dict, List, Optional, Tuple

from ..interfaces import JobContext, SeparatorPlugin
from ..registry import SEPARATORS
from ..schema.config import get_config
from ..utils.audio import (
    free_cuda_cache,
    get_audio_duration,
    is_url,
    log_banner,
    resample_audio,
    sanitize_filename,
)

BS_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
DEREVERB_ECHO_MODEL = "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt"
DEBLEED_MODEL = "mel_band_roformer_denoise_debleed_gabox.ckpt"
ASPIRATION_MODEL = "aspiration_mel_band_roformer_sdr_18.9845.ckpt"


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
        cfg = ctx.config if ctx.config is not None else get_config()
        yt_cache_dir = cfg._resolve_path(cfg.paths.cache_dir) / "yt-dlp"
        title_env = os.environ.copy()
        title_env["PYTHONIOENCODING"] = "utf-8"
        title_res = subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--cache-dir",
                str(yt_cache_dir),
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
                str(yt_cache_dir),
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
                "pcm_f32le",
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
                "pcm_f32le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(ctx.input_wav),
            ],
            check=True,
        )
    else:
        # 无论来自 URL、抖音还是本地文件，统一标准化为 44.1kHz 立体声 32-bit float
        subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_wav),
                "-vn",
                "-acodec",
                "pcm_f32le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(ctx.input_wav),
            ],
            check=True,
        )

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
                "pcm_f32le",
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
                "pcm_f32le",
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
        sf.write(str(out_wav), audio_data, sr, subtype="FLOAT")
    return out_wav


def rescue_solo_backing_spans(
    vocals_wav: Path,
    backing_wav: Path,
    min_duration_sec: float = 1.2,
    fade_ms: float = 40.0,
) -> list:
    """
    将 Karaoke 模型误分进 backing_vocals.wav 的独唱/说唱/戏腔区间以能量守恒的平滑交叉淡变迁回 vocals.wav，
    并从 backing_vocals.wav 中等量扣除，避免后续压低和声时导致主唱段落消失。
    """
    import numpy as np
    import soundfile as sf
    from ..auditors.separation_auditor import detect_solo_backing_spans

    spans = detect_solo_backing_spans(vocals_wav, backing_wav, min_duration_sec=min_duration_sec)
    if not spans:
        return []

    vy, vsr = sf.read(str(vocals_wav), dtype="float32")
    by, bsr = sf.read(str(backing_wav), dtype="float32")
    if vsr != bsr:
        return []
    if vy.ndim == 1:
        vy = np.stack([vy, vy], axis=1)
    if by.ndim == 1:
        by = np.stack([by, by], axis=1)

    n = min(len(vy), len(by))
    mask = np.zeros(n, dtype=np.float32)
    fade_n = max(1, int(round(vsr * (fade_ms / 1000.0))))

    for sp in spans:
        s0 = max(0, int(round(float(sp["start_sec"]) * vsr)))
        s1 = min(n, int(round(float(sp["end_sec"]) * vsr)))
        if s1 <= s0:
            continue
        seg_mask = np.ones(s1 - s0, dtype=np.float32)
        f = min(fade_n, (s1 - s0) // 2)
        if f > 0:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
            seg_mask[:f] = ramp
            seg_mask[-f:] = ramp[::-1]
        mask[s0:s1] = np.maximum(mask[s0:s1], seg_mask)

    transfer = by[:n] * mask[:, None]
    vy_new = vy.copy()
    by_new = by.copy()
    vy_new[:n] = vy[:n] + transfer
    by_new[:n] = by[:n] - transfer

    sf.write(str(vocals_wav), vy_new.astype(np.float32), vsr, subtype="FLOAT")
    sf.write(str(backing_wav), by_new.astype(np.float32), bsr, subtype="FLOAT")

    total_sec = sum(float(sp["duration_sec"]) for sp in spans)
    preview = ", ".join(f"{sp['start_sec']:.1f}~{sp['end_sec']:.1f}s" for sp in spans[:5])
    if len(spans) > 5:
        preview += f" (+{len(spans) - 5} 处)"
    print(f"[*] [Solo-Backing Rescue] 检测到 {len(spans)} 处误分独唱/说唱段落 (总计 {total_sec:.1f}s)，已平滑回迁主唱轨: {preview}")
    return spans


def rescue_dereverb_dropouts(
    vocals_wav: Path,
    dereverb_wav: Path,
    min_duration_sec: float = 0.8,
    fade_ms: float = 40.0,
) -> list:
    """
    防止 Dereverb 模型将带重混响/电话音/合唱效果的主唱段落（如戏腔/说唱尾段）整段误判为纯混响而抹零：
    当 vocals.wav 活跃响亮而 dereverb_raw.wav 同步暴跌 >= 16.5dB 且持续 >= min_duration_sec 时，
    平滑回退混入原 vocals.wav 波形以保住完整人声。
    """
    import numpy as np
    import soundfile as sf

    if not (vocals_wav.is_file() and dereverb_wav.is_file()):
        return []
    vy, vsr = sf.read(str(vocals_wav), dtype="float32")
    dy, dsr = sf.read(str(dereverb_wav), dtype="float32")
    if vsr != dsr or vy.size == 0 or dy.size == 0:
        return []
    if vy.ndim == 1:
        vy = np.stack([vy, vy], axis=1)
    if dy.ndim == 1:
        dy = np.stack([dy, dy], axis=1)

    n = min(len(vy), len(dy))
    vm = vy[:n].mean(axis=1)
    dm = dy[:n].mean(axis=1)
    hop = max(1, int(round(vsr * 0.05)))
    nf = n // hop
    if nf < 4:
        return []

    v_rms = np.sqrt(np.mean(vm[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    d_rms = np.sqrt(np.mean(dm[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    lead_act = v_rms >= max(float(np.percentile(v_rms, 85)) * 0.20, 0.01)
    if int(lead_act.sum()) < 5:
        return []
    lead_ref = float(np.median(v_rms[lead_act]))

    # 主唱响亮但去混响轨暴跌 >= 16.5dB (ratio <= 0.15)
    raw_mask = (v_rms >= max(lead_ref * 0.22, 0.015)) & (d_rms <= v_rms * 0.15)
    if not np.any(raw_mask):
        return []

    frame_sec = hop / float(vsr)
    max_gap_frames = max(1, int(round(0.65 / frame_sec)))
    mask_f = raw_mask.copy()
    idx = np.where(mask_f)[0]
    for k in range(len(idx) - 1):
        gap = idx[k + 1] - idx[k] - 1
        if 0 < gap <= max_gap_frames and np.all(d_rms[idx[k] + 1 : idx[k + 1]] <= lead_ref * 0.12):
            mask_f[idx[k] + 1 : idx[k + 1]] = True

    min_frames = max(2, int(round(min_duration_sec / frame_sec)))
    spans = []
    start = None
    for i, flag in enumerate(mask_f):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_frames:
                spans.append({"start_sec": round(start * frame_sec, 2), "end_sec": round(i * frame_sec, 2), "duration_sec": round((i - start) * frame_sec, 2)})
            start = None
    if start is not None and (nf - start) >= min_frames:
        spans.append({"start_sec": round(start * frame_sec, 2), "end_sec": round(nf * frame_sec, 2), "duration_sec": round((nf - start) * frame_sec, 2)})

    if not spans:
        return []

    mask = np.zeros(n, dtype=np.float32)
    fade_n = max(1, int(round(vsr * (fade_ms / 1000.0))))
    for sp in spans:
        s0 = max(0, int(round(sp["start_sec"] * vsr)))
        s1 = min(n, int(round(sp["end_sec"] * vsr)))
        if s1 <= s0:
            continue
        seg = np.ones(s1 - s0, dtype=np.float32)
        f = min(fade_n, (s1 - s0) // 2)
        if f > 0:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, f, dtype=np.float32)))
            seg[:f] = ramp
            seg[-f:] = ramp[::-1]
        mask[s0:s1] = np.maximum(mask[s0:s1], seg)

    dy_new = dy.copy()
    dy_new[:n] = dy[:n] * (1.0 - mask[:, None]) + vy[:n] * mask[:, None]
    sf.write(str(dereverb_wav), dy_new.astype(np.float32), dsr, subtype="FLOAT")

    total_sec = sum(sp["duration_sec"] for sp in spans)
    preview = ", ".join(f"{sp['start_sec']:.1f}~{sp['end_sec']:.1f}s" for sp in spans[:5])
    print(f"[*] [Dereverb Dropout Rescue] 检测到 {len(spans)} 处去混响误抹段落 (总计 {total_sec:.1f}s)，已平滑回退保留主唱: {preview}")
    return spans


def ensemble_blend_stems(
    stem_paths: List[Path],
    weights: Optional[List[float]] = None,
    out_wav: Optional[Path] = None,
) -> Path:
    """
    纯 numpy 多模型分离干声线性加权融合函数。
    - 校验采样率一致（不一致时使用 utils.audio.resample_audio 自动对齐至首个文件采样率）；
    - 支持 1D/2D 音频及不同长度对齐（截断至最短公共长度）；
    - 按归一化权重在 float64 累加后写出 32-bit FLOAT WAV。
    """
    import numpy as np
    import soundfile as sf

    if not stem_paths:
        raise ValueError("stem_paths 不能为空")

    resolved_paths = [Path(p) for p in stem_paths]
    for p in resolved_paths:
        if not p.is_file():
            raise FileNotFoundError(f"待融合干声文件不存在: {p}")

    n_stems = len(resolved_paths)
    if weights is None:
        raw_weights = np.full(n_stems, 1.0 / float(n_stems), dtype=np.float64)
    else:
        if len(weights) != n_stems:
            raise ValueError(f"weights 长度 ({len(weights)}) 必须与 stem_paths 长度 ({n_stems}) 一致")
        raw_weights = np.asarray(weights, dtype=np.float64)
        if np.any(raw_weights < 0.0) or not np.all(np.isfinite(raw_weights)):
            raise ValueError("weights 必须为有限非负数")
        w_sum = float(np.sum(raw_weights))
        if w_sum <= 0.0:
            raise ValueError("weights 总和必须大于 0")
        raw_weights = raw_weights / w_sum

    arrays: List[np.ndarray] = []
    target_sr: Optional[int] = None
    any_2d = False
    max_channels = 1

    for p in resolved_paths:
        y, sr = sf.read(str(p), dtype="float32")
        if y.size == 0:
            raise ValueError(f"干声文件为空: {p}")
        if target_sr is None:
            target_sr = int(sr)
        elif int(sr) != target_sr:
            y = resample_audio(y, orig_sr=int(sr), target_sr=target_sr)
        if y.ndim == 2:
            any_2d = True
            max_channels = max(max_channels, int(y.shape[1]))
        elif y.ndim != 1:
            raise ValueError(f"仅支持 1D 或 2D 音频数组: {p} (ndim={y.ndim})")
        arrays.append(np.asarray(y, dtype=np.float32))

    assert target_sr is not None

    min_len = min(int(a.shape[0]) for a in arrays)
    if min_len <= 0:
        raise ValueError("对齐后的干声长度为 0")

    if any_2d:
        aligned: List[np.ndarray] = []
        for a in arrays:
            seg = a[:min_len]
            if seg.ndim == 1:
                seg = np.repeat(seg[:, None], max_channels, axis=1)
            elif seg.shape[1] == 1 and max_channels > 1:
                seg = np.repeat(seg, max_channels, axis=1)
            elif seg.shape[1] != max_channels:
                raise ValueError(f"声道数不兼容: 期望 {max_channels}, 实际 {seg.shape[1]}")
            aligned.append(seg)
        acc = np.zeros((min_len, max_channels), dtype=np.float64)
    else:
        aligned = [a[:min_len] for a in arrays]
        acc = np.zeros(min_len, dtype=np.float64)

    for arr, w in zip(aligned, raw_weights):
        acc += arr.astype(np.float64) * float(w)

    blended = acc.astype(np.float32)
    out_path = Path(out_wav) if out_wav is not None else (resolved_paths[0].parent / f"{resolved_paths[0].stem}_ensemble.wav")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), blended, target_sr, subtype="FLOAT")
    return out_path


@SEPARATORS.register("roformer_4stem")
class Roformer4StemSeparator(SeparatorPlugin):
    """BS-RoFormer + Mel-Band RoFormer Karaoke + Dereverb Mel-Band RoFormer 四轨高精分离插件"""

    description = "BS-RoFormer + Karaoke + Dereverb 四轨分离（输出主唱/干声/混响尾/和声/纯伴奏）"

    def separate(self, ctx: JobContext, params: Dict[str, Any]) -> Dict[str, Path]:
        from audio_separator.separator import Separator

        cfg = ctx.config if ctx.config is not None else get_config()
        separator_model_dir = cfg.separator_model_dir
        separator_model_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        log_banner("Stage 1b [四轨高精人声分离: roformer_4stem]")

        roformer_model = params.get("roformer_model", BS_ROFORMER_MODEL)
        karaoke_model = params.get("karaoke_model", KARAOKE_MODEL)
        default_der = DEREVERB_ECHO_MODEL if bool(params.get("dereverb_echo", False)) else DEREVERB_MODEL
        dereverb_model = params.get("dereverb_model", default_der)
        dereverb_blend = float(params.get("dereverb_blend", 0.85))
        debleed_inst = bool(params.get("debleed_inst", False))
        extract_aspiration = bool(params.get("extract_aspiration", False))

        mdxc_params = {
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": 1,
            "overlap": None,
            "pitch_shift": 0,
        }

        # 1. BS-RoFormer 人声/伴奏分离
        # 注意: 必须使用 use_soundfile=True 且不启用 chunk_duration，因为 audio-separator 的
        # AudioChunker/write_audio_pydub 会用 pydub.AudioSegment 读取/写出 WAV，而 pydub 会将
        # IEEE 32-bit float (pcm_f32le) 误解析为 int32 导致波形严重畸变，并将输出偷偷截断为 int16。
        sep1 = Separator(
            output_dir=str(ctx.job_dir),
            model_file_dir=str(separator_model_dir),
            output_format="WAV",
            normalization_threshold=1.0,
            use_soundfile=True,
            use_autocast=True,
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
            model_file_dir=str(separator_model_dir),
            output_format="WAV",
            normalization_threshold=1.0,
            use_soundfile=True,
            use_autocast=True,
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
            if bool(params.get("rescue_solo_backing", True)):
                rescued = rescue_solo_backing_spans(ctx.vocals_wav, ctx.backing_vocals_wav)
                if rescued:
                    ctx.metadata["rescued_solo_backing_spans"] = rescued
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
                    "pcm_f32le",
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
            model_file_dir=str(separator_model_dir),
            output_format="WAV",
            normalization_threshold=1.0,
            use_soundfile=True,
            use_autocast=True,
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

        if bool(params.get("rescue_dereverb_dropouts", True)) and raw_der.is_file() and ctx.vocals_wav.is_file():
            rescued_der = rescue_dereverb_dropouts(ctx.vocals_wav, raw_der)
            if rescued_der:
                ctx.metadata["rescued_dereverb_dropout_spans"] = rescued_der

        # 3b. 可选伴奏二次去人声渗漏 (debleed_inst)
        if debleed_inst and ctx.instrumental_base_wav.is_file():
            debleed_model = params.get("debleed_model", DEBLEED_MODEL)
            print(f"[*] [Debleed] 对纯伴奏执行二次去渗漏: {debleed_model}")
            sep_db = Separator(
                output_dir=str(ctx.job_dir),
                model_file_dir=str(separator_model_dir),
                output_format="WAV",
                normalization_threshold=1.0,
                use_soundfile=True,
                use_autocast=True,
                mdxc_params=mdxc_params,
            )
            sep_db.load_model(model_filename=debleed_model)
            out_db = sep_db.separate(str(ctx.instrumental_base_wav))
            del sep_db
            free_cuda_cache()
            for f in out_db:
                fp = Path(f) if Path(f).is_absolute() else (ctx.job_dir / f)
                nl = fp.name.lower()
                if any(k in nl for k in ("clean", "no_bleed", "debleed", "instrumental", "dry")):
                    shutil.move(str(fp), str(ctx.instrumental_base_wav))
                    break

        # 3c. 可选气口/呼吸轨剥离 (aspiration.wav)，供混音期独立控制呼吸感
        aspiration_wav = ctx.job_dir / "aspiration.wav"
        if extract_aspiration and raw_der.is_file():
            asp_model = params.get("aspiration_model", ASPIRATION_MODEL)
            print(f"[*] [Aspiration] 剥离人声气口轨: {asp_model}")
            sep_asp = Separator(
                output_dir=str(ctx.job_dir),
                model_file_dir=str(separator_model_dir),
                output_format="WAV",
                normalization_threshold=1.0,
                use_soundfile=True,
                use_autocast=True,
                mdxc_params=mdxc_params,
            )
            sep_asp.load_model(model_filename=asp_model)
            out_asp = sep_asp.separate(str(raw_der))
            del sep_asp
            free_cuda_cache()
            for f in out_asp:
                fp = Path(f) if Path(f).is_absolute() else (ctx.job_dir / f)
                nl = fp.name.lower()
                if "aspiration" in nl or "breath" in nl:
                    shutil.move(str(fp), str(aspiration_wav))
                elif "other" in nl or "vocal" in nl:
                    shutil.move(str(fp), str(raw_der))

        build_blended_clean_vocals(ctx, dereverb_blend=dereverb_blend, out_wav=ctx.clean_vocals_wav)
        print(f"[✓] 四轨分离完成 | 耗时: {time.perf_counter() - t0:.2f}s")
        stems = {
            "clean_vocals": ctx.clean_vocals_wav,
            "dereverb_raw": raw_der,
            "vocals": ctx.vocals_wav,
            "backing_vocals": ctx.backing_vocals_wav,
            "reverb_tail": ctx.reverb_tail_wav,
            "instrumental_base": ctx.instrumental_base_wav,
            "instrumental": ctx.instrumental_wav,
        }
        if aspiration_wav.is_file():
            stems["aspiration"] = aspiration_wav
        return stems
