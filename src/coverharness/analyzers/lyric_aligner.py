#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/analyzers/lyric_aligner.py - Qwen3 歌词粗对齐 + VAD 换气谷值过零点防呆切句插件
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from ..interfaces import AnalyzerPlugin, JobContext
from ..registry import ANALYZERS
from ..schema.manifest import LanguageCode, PhraseSegment
from ..utils.audio import (
    audio_artifact_from_file,
    find_nearest_zero_crossing,
    resample_audio,
)
from ..utils.f0 import extract_f0_contour

if TYPE_CHECKING:
    import numpy as np

_TARGET_SLICE_SR = 44100
_VALID_SECTION_ROLES = {"sparse_verse", "pre_chorus", "dense_chorus", "bridge"}
_SECTION_TYPE_MAP = {
    "sparse": "sparse_verse",
    "sparse_verse": "sparse_verse",
    "verse": "sparse_verse",
    "intro": "sparse_verse",
    "outro": "sparse_verse",
    "pre_chorus": "pre_chorus",
    "prechorus": "pre_chorus",
    "dense": "dense_chorus",
    "dense_chorus": "dense_chorus",
    "chorus": "dense_chorus",
    "bridge": "bridge",
}


def _to_mono_f32(y: np.ndarray) -> np.ndarray:
    import numpy as np

    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim == 2:
        return arr.mean(axis=1).astype(np.float32)
    if arr.ndim == 1:
        return arr
    raise ValueError(f"仅支持 1D 或 2D 音频数组，收到 ndim={arr.ndim}")


def _normalize_segments(raw_items: Any) -> Optional[List[Tuple[int, int, str]]]:
    if not raw_items:
        return None
    normalized: List[Tuple[int, int, str]] = []
    for item in raw_items:
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            normalized.append((int(round(float(item[0]))), int(round(float(item[1]))), str(item[2])))
        elif isinstance(item, dict) and "start_ms" in item and "end_ms" in item:
            normalized.append(
                (int(round(float(item["start_ms"]))), int(round(float(item["end_ms"]))), str(item.get("text", "")))
            )
        else:
            return None
    return normalized if normalized else None


def align_with_qwen3(
    wav_path: Path,
    lyrics: str,
    lang: str = "zh",
    _aligner_fn: Optional[Callable[..., Any]] = None,
) -> Optional[List[Tuple[int, int, str]]]:
    """
    使用 Qwen3-ForcedAligner-0.6B 执行歌词时间轴粗对齐。
    - 若提供 `_aligner_fn`，直接调用并标准化返回值为 `List[(start_ms, end_ms, text)]`；
    - 否则尝试 lazy import 可选的 Qwen3 对齐包，未安装或出错时安全返回 `None`。
    """
    if _aligner_fn is not None:
        try:
            raw = _aligner_fn(wav_path, lyrics, lang)
            return _normalize_segments(raw)
        except Exception:
            return None

    if not lyrics or not lyrics.strip():
        return None
    target_path = Path(wav_path)
    if not target_path.is_file():
        return None

    try:
        from qwen_asr import Qwen3ForcedAligner  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        from ..schema.config import get_config

        cfg = get_config()
        model_ref = "Qwen/Qwen3-ForcedAligner-0.6B"
        if cfg.backends.qwen_aligner_dir is not None:
            local_dir = cfg._resolve_path(cfg.backends.qwen_aligner_dir)
            if local_dir.is_dir():
                model_ref = str(local_dir)
        lang_map = {"zh": "Chinese", "yue": "Cantonese", "en": "English", "ja": "Japanese"}
        model = Qwen3ForcedAligner.from_pretrained(model_ref)
        results = model.align(
            audio=str(target_path),
            text=lyrics,
            language=lang_map.get(str(lang).lower(), "Chinese"),
        )
        items: List[Tuple[int, int, str]] = []
        seq = results[0] if isinstance(results, (list, tuple)) and results else results
        for tok in seq:
            start_s = float(getattr(tok, "start_time", 0.0))
            end_s = float(getattr(tok, "end_time", 0.0))
            text = str(getattr(tok, "text", ""))
            items.append((int(round(start_s * 1000.0)), int(round(end_s * 1000.0)), text))
        return items if items else None
    except Exception:
        return None


def validate_alignment_boundaries(
    y: np.ndarray,
    sr: int,
    segments: List[Tuple[int, int, str]],
    vowel_energy_ratio_th: float = 0.45,
) -> bool:
    """
    校验歌词对齐切点是否合法且未切在高音量元音中间：
    - 拒绝空列表、倒挂时间戳 (end <= start)、重叠/乱序、超过音频总长；
    - 拒绝任一内部切点处的短时 RMS (±30ms) 达到整曲活跃 P85 RMS * vowel_energy_ratio_th 以上。
    """
    import numpy as np

    if sr <= 0 or not segments:
        return False

    mono = _to_mono_f32(y)
    n_samples = int(mono.shape[0])
    if n_samples == 0:
        return False

    total_ms = int(round((n_samples / float(sr)) * 1000.0))

    prev_end = -1
    parsed: List[Tuple[int, int]] = []
    for seg in segments:
        if not isinstance(seg, (tuple, list)) or len(seg) < 2:
            return False
        s_ms = int(round(float(seg[0])))
        e_ms = int(round(float(seg[1])))
        if s_ms < 0 or e_ms <= s_ms or e_ms > total_ms:
            return False
        if s_ms < prev_end:
            return False
        prev_end = e_ms
        parsed.append((s_ms, e_ms))

    # 计算 10ms 帧短时 RMS 的整曲活跃 P85 基准
    frame_len = max(1, int(round(sr * 0.010)))
    n_frames = n_samples // frame_len
    if n_frames == 0:
        return True
    framed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed.astype(np.float64) ** 2, axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms <= 1e-5:
        return True

    active_mask = rms >= max(peak_rms * 0.05, 1e-4)
    if not np.any(active_mask):
        return True
    active_p85 = float(np.percentile(rms[active_mask], 85))
    energy_th = active_p85 * float(vowel_energy_ratio_th)

    # 检查所有内部切点处的 ±30ms 短时 RMS
    half_win = max(1, int(round(sr * 0.030)))
    cut_points_ms: List[int] = []
    for i in range(len(parsed) - 1):
        end_i = parsed[i][1]
        start_next = parsed[i + 1][0]
        cut_points_ms.append(end_i)
        if start_next != end_i:
            cut_points_ms.append(start_next)

    for t_ms in cut_points_ms:
        center = max(0, min(n_samples - 1, int(round((t_ms / 1000.0) * sr))))
        lo = max(0, center - half_win)
        hi = min(n_samples, center + half_win)
        if hi <= lo:
            continue
        local_rms = float(np.sqrt(np.mean(mono[lo:hi].astype(np.float64) ** 2)))
        if local_rms >= energy_th:
            return False

    return True


def _normalize_vad_regions(raw_regions: Any, sr: int, total_ms: int) -> Optional[List[Tuple[int, int]]]:
    if not raw_regions:
        return None
    out: List[Tuple[int, int]] = []
    for item in raw_regions:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            s_ms = int(round(float(item[0])))
            e_ms = int(round(float(item[1])))
        elif isinstance(item, dict):
            if "start_ms" in item and "end_ms" in item:
                s_ms = int(round(float(item["start_ms"])))
                e_ms = int(round(float(item["end_ms"])))
            elif "start" in item and "end" in item:
                # Silero get_speech_timestamps 默认返回样本下标
                s_ms = int(round((float(item["start"]) / float(sr)) * 1000.0))
                e_ms = int(round((float(item["end"]) / float(sr)) * 1000.0))
            else:
                return None
        else:
            return None
        s_ms = max(0, min(total_ms, s_ms))
        e_ms = max(0, min(total_ms, e_ms))
        if e_ms > s_ms:
            out.append((s_ms, e_ms))
    if not out:
        return None
    out.sort(key=lambda x: x[0])
    return out


def _try_silero_vad(mono: np.ndarray, sr: int, total_ms: int) -> Optional[List[Tuple[int, int]]]:
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        vad_sr = 16000
        y_16k = resample_audio(mono, orig_sr=sr, target_sr=vad_sr) if sr != vad_sr else mono
        wav_tensor = torch.from_numpy(y_16k)
        model = load_silero_vad()
        raw = get_speech_timestamps(wav_tensor, model, sampling_rate=vad_sr, return_seconds=False)
        return _normalize_vad_regions(raw, sr=vad_sr, total_ms=total_ms)
    except Exception:
        return None


def _rms_regions(rms: np.ndarray, frame_ms: float, valley_th: float, total_ms: int) -> List[Tuple[int, int]]:
    active = rms >= valley_th
    regions: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, flag in enumerate(active):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            s_ms = max(0, int(round(start * frame_ms)))
            e_ms = min(total_ms, int(round(idx * frame_ms)))
            if e_ms > s_ms:
                regions.append((s_ms, e_ms))
            start = None
    if start is not None:
        s_ms = max(0, int(round(start * frame_ms)))
        if total_ms > s_ms:
            regions.append((s_ms, total_ms))
    return regions


def _merge_close_regions(
    regions: List[Tuple[int, int]],
    min_gap_ms: int = 200,
) -> List[Tuple[int, int]]:
    if not regions:
        return []
    ordered = sorted(regions, key=lambda x: x[0])
    merged: List[Tuple[int, int]] = [ordered[0]]
    for s_ms, e_ms in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s_ms - prev_e < min_gap_ms:
            merged[-1] = (prev_s, max(prev_e, e_ms))
        else:
            merged.append((s_ms, e_ms))
    return merged


def _split_oversized_region(
    s_ms: int,
    e_ms: int,
    rms_smooth: np.ndarray,
    frame_ms: float,
    min_phrase_ms: int,
    max_phrase_ms: int,
    target_phrase_ms: int,
) -> List[Tuple[int, int]]:
    """
    仅在连续区间总长严格超过 max_phrase_ms 时，在局部相对最低能量谷处温和拆分。
    总长 <= max_phrase_ms 的连续高能长乐句（如 18s 快嘴/连唱）严禁强切！
    """
    import numpy as np

    spans: List[Tuple[int, int]] = []
    cur_s = s_ms
    n_frames = len(rms_smooth)

    while (e_ms - cur_s) > max_phrase_ms:
        win_lo_ms = cur_s + min_phrase_ms
        win_hi_ms = min(e_ms - min_phrase_ms, cur_s + max_phrase_ms)
        if win_hi_ms <= win_lo_ms:
            break

        f_lo = max(0, min(n_frames - 1, int(round(win_lo_ms / frame_ms))))
        f_hi = max(f_lo + 1, min(n_frames, int(round(win_hi_ms / frame_ms))))
        sub = rms_smooth[f_lo:f_hi]
        min_val = float(np.min(sub))
        # 若存在并列最低能量谷，优先选择最接近 target_phrase_ms 的切点
        target_f = int(round((cur_s + target_phrase_ms) / frame_ms)) - f_lo
        cand_idx = np.where(sub <= min_val * 1.05 + 1e-6)[0]
        if cand_idx.size > 0:
            best_rel = int(cand_idx[int(np.argmin(np.abs(cand_idx - target_f)))])
        else:
            best_rel = int(np.argmin(sub))

        cut_ms = int(round((f_lo + best_rel) * frame_ms))
        if cut_ms <= cur_s or cut_ms >= e_ms:
            break
        spans.append((cur_s, cut_ms))
        cur_s = cut_ms

    if e_ms > cur_s:
        spans.append((cur_s, e_ms))
    return spans


def detect_vad_energy_valleys(
    y: np.ndarray,
    sr: int,
    min_phrase_sec: float = 2.0,
    max_phrase_sec: float = 25.0,
    target_phrase_sec: float = 12.0,
    _vad_fn: Optional[Callable[..., Any]] = None,
) -> List[Tuple[int, int]]:
    """
    结合可选 Silero VAD v6（或 `_vad_fn`）与 10ms 短时 RMS 能量包络搜索安静换气谷值切句。
    - 防硬切铁律：总长 <= max_phrase_sec (默认 25s) 且无明显安静换气低谷的连续连唱必须保留为完整长乐句；
    - 仅在总长超过 max_phrase_sec 时，才在局部相对最低能量谷处温和拆分。
    """
    import numpy as np

    if sr <= 0:
        return []
    mono = _to_mono_f32(y)
    n_samples = int(mono.shape[0])
    if n_samples == 0:
        return []

    total_ms = int(round((n_samples / float(sr)) * 1000.0))
    frame_len = max(1, int(round(sr * 0.010)))
    frame_ms = (frame_len / float(sr)) * 1000.0
    n_frames = n_samples // frame_len
    if n_frames == 0:
        return [(0, total_ms)] if total_ms > 0 else []

    framed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed.astype(np.float64) ** 2, axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms <= 1e-5:
        return []

    active_mask = rms >= max(peak_rms * 0.05, 1e-4)
    active_p85 = float(np.percentile(rms[active_mask], 85)) if np.any(active_mask) else peak_rms
    valley_th = max(active_p85 * 0.12, 1e-4)

    # 3 帧平滑用于稳健寻找局部能量最低谷
    if n_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        rms_smooth = np.convolve(rms, kernel, mode="same")
    else:
        rms_smooth = rms.copy()

    # 1. 获取语音粗区间：优先 _vad_fn -> 可选 Silero VAD -> RMS 包络
    regions: Optional[List[Tuple[int, int]]] = None
    if _vad_fn is not None:
        try:
            regions = _normalize_vad_regions(_vad_fn(mono, sr), sr=sr, total_ms=total_ms)
        except Exception:
            regions = None
    if regions is None:
        regions = _try_silero_vad(mono, sr, total_ms)
    if not regions:
        regions = _rms_regions(rms, frame_ms=frame_ms, valley_th=valley_th, total_ms=total_ms)
    if not regions:
        return [(0, total_ms)]

    # 2. 合并微短停顿 (< 200ms)，但绝不合并 >= 0.25s 的真实换气谷
    merged = _merge_close_regions(regions, min_gap_ms=200)

    # 3. 进一步在长连续区间内部寻找真实安静换气谷（低于 valley_th 且持续 >= 180ms）
    min_valley_frames = max(2, int(round(180.0 / frame_ms)))
    refined_regions: List[Tuple[int, int]] = []
    for s_ms, e_ms in merged:
        f0 = max(0, min(n_frames - 1, int(round(s_ms / frame_ms))))
        f1 = max(f0 + 1, min(n_frames, int(round(e_ms / frame_ms))))
        sub_quiet = rms[f0:f1] < valley_th
        if not np.any(sub_quiet):
            refined_regions.append((s_ms, e_ms))
            continue

        cuts: List[Tuple[int, int]] = []
        run_s: Optional[int] = None
        for rel_i, q in enumerate(sub_quiet):
            if q and run_s is None:
                run_s = rel_i
            elif not q and run_s is not None:
                if rel_i - run_s >= min_valley_frames:
                    cuts.append((f0 + run_s, f0 + rel_i))
                run_s = None
        if run_s is not None and (len(sub_quiet) - run_s) >= min_valley_frames:
            cuts.append((f0 + run_s, f1))

        if not cuts:
            refined_regions.append((s_ms, e_ms))
            continue

        cur_s = s_ms
        for q_start_f, q_end_f in cuts:
            q_s_ms = int(round(q_start_f * frame_ms))
            q_e_ms = int(round(q_end_f * frame_ms))
            if q_s_ms > cur_s:
                refined_regions.append((cur_s, q_s_ms))
            cur_s = q_e_ms
        if e_ms > cur_s:
            refined_regions.append((cur_s, e_ms))

    # 4. 在相邻区间之间的安静谷处确定无冲突边界（取最低能量谷中点）
    min_phrase_ms = max(200, int(round(min_phrase_sec * 1000.0)))
    max_phrase_ms = max(min_phrase_ms + 500, int(round(max_phrase_sec * 1000.0)))
    target_phrase_ms = max(min_phrase_ms, min(max_phrase_ms, int(round(target_phrase_sec * 1000.0))))

    if not refined_regions:
        return []

    outer_pad_ms = 120
    boundaries: List[int] = [max(0, refined_regions[0][0] - outer_pad_ms)]
    for i in range(len(refined_regions) - 1):
        gap_s = refined_regions[i][1]
        gap_e = refined_regions[i + 1][0]
        if gap_e <= gap_s:
            boundaries.append(gap_s)
            continue
        gf0 = max(0, min(n_frames - 1, int(round(gap_s / frame_ms))))
        gf1 = max(gf0 + 1, min(n_frames, int(round(gap_e / frame_ms))))
        sub = rms_smooth[gf0:gf1]
        min_v = float(np.min(sub))
        low_idx = np.where(sub <= min_v * 1.05 + 1e-6)[0]
        mid_target = len(sub) // 2
        if low_idx.size > 0:
            best_rel = int(low_idx[int(np.argmin(np.abs(low_idx - mid_target)))])
        else:
            best_rel = mid_target
        valley_ms = int(round((gf0 + best_rel) * frame_ms))
        boundaries.append(max(gap_s, min(gap_e, valley_ms)))
    boundaries.append(min(total_ms, refined_regions[-1][1] + outer_pad_ms))

    # 5. 构建基础乐句并对严格超过 max_phrase_sec 的超长连续区间做温和拆分
    spans: List[Tuple[int, int]] = []
    for i in range(len(boundaries) - 1):
        s_ms, e_ms = boundaries[i], boundaries[i + 1]
        if e_ms <= s_ms:
            continue
        if (e_ms - s_ms) > max_phrase_ms:
            spans.extend(
                _split_oversized_region(
                    s_ms=s_ms,
                    e_ms=e_ms,
                    rms_smooth=rms_smooth,
                    frame_ms=frame_ms,
                    min_phrase_ms=min_phrase_ms,
                    max_phrase_ms=max_phrase_ms,
                    target_phrase_ms=target_phrase_ms,
                )
            )
        else:
            spans.append((s_ms, e_ms))

    # 6. 合并过短碎句 (< min_phrase_sec)，前提是不超过 max_phrase_sec
    while len(spans) >= 2:
        short_idx: Optional[int] = None
        for idx, (s_ms, e_ms) in enumerate(spans):
            if (e_ms - s_ms) < min_phrase_ms:
                short_idx = idx
                break
        if short_idx is None:
            break

        cur_s, cur_e = spans[short_idx]
        can_left = short_idx > 0 and (cur_e - spans[short_idx - 1][0]) <= max_phrase_ms
        can_right = short_idx < len(spans) - 1 and (spans[short_idx + 1][1] - cur_s) <= max_phrase_ms
        if not can_left and not can_right:
            break
        if can_left and can_right:
            left_dur = spans[short_idx - 1][1] - spans[short_idx - 1][0]
            right_dur = spans[short_idx + 1][1] - spans[short_idx + 1][0]
            merge_left = left_dur <= right_dur
        else:
            merge_left = can_left

        if merge_left:
            spans[short_idx - 1] = (spans[short_idx - 1][0], cur_e)
        else:
            spans[short_idx + 1] = (cur_s, spans[short_idx + 1][1])
        spans.pop(short_idx)

    return [(max(0, s), min(total_ms, e)) for s, e in spans if e > s]


def _match_section_role(
    start_sec: float,
    end_sec: float,
    sections: Optional[List[Dict[str, Any]]],
) -> str:
    if not sections:
        return "sparse_verse"
    best_overlap = 0.0
    best_role = "sparse_verse"
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        sec_s = float(sec.get("start_sec", 0.0))
        sec_e = float(sec.get("end_sec", 0.0))
        overlap = max(0.0, min(end_sec, sec_e) - max(start_sec, sec_s))
        if overlap > best_overlap:
            best_overlap = overlap
            raw_type = str(sec.get("role") or sec.get("type") or "sparse_verse").strip().lower()
            mapped = _SECTION_TYPE_MAP.get(raw_type, "sparse_verse")
            best_role = mapped if mapped in _VALID_SECTION_ROLES else "sparse_verse"
    return best_role


def slice_phrases_to_segments(
    wav_path: Path,
    job_dir: Path,
    raw_spans: List[Tuple[int, int, str]],
    lang: LanguageCode = LanguageCode.ZH,
    pad_left_ms: int = 2000,
    pad_right_ms: int = 2000,
    sections: Optional[List[Dict[str, Any]]] = None,
) -> List[PhraseSegment]:
    """
    将原始毫秒时间戳列表精切为带过零点微调、前后上下文 padding、44.1kHz float32 落盘切片
    与 F0/RMS 体检档案的 `List[PhraseSegment]`。
    """
    import numpy as np
    import soundfile as sf

    src_path = Path(wav_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"待切句音频文件不存在: {src_path}")

    y, sr = sf.read(str(src_path), dtype="float32")
    if y.size == 0:
        return []
    if int(sr) != _TARGET_SLICE_SR:
        y = resample_audio(y, orig_sr=int(sr), target_sr=_TARGET_SLICE_SR)
        sr = _TARGET_SLICE_SR

    arr = np.asarray(y, dtype=np.float32)
    mono = _to_mono_f32(arr)
    total_samples = int(mono.shape[0])
    if total_samples == 0:
        return []

    phrases_dir = Path(job_dir) / "phrases"
    phrases_dir.mkdir(parents=True, exist_ok=True)

    pad_l_samples = max(0, int(round((float(pad_left_ms) / 1000.0) * sr)))
    pad_r_samples = max(0, int(round((float(pad_right_ms) / 1000.0) * sr)))
    lang_code = lang if isinstance(lang, LanguageCode) else LanguageCode(str(lang).lower())

    segments: List[PhraseSegment] = []
    for idx, span in enumerate(raw_spans, start=1):
        s_ms = int(round(float(span[0])))
        e_ms = int(round(float(span[1])))
        text = str(span[2]) if len(span) >= 3 else ""

        raw_start_idx = max(0, min(total_samples - 1, int(round((s_ms / 1000.0) * sr))))
        raw_end_idx = max(raw_start_idx + 1, min(total_samples - 1, int(round((e_ms / 1000.0) * sr))))

        start_idx = find_nearest_zero_crossing(mono, raw_start_idx, window_samples=256)
        end_idx = find_nearest_zero_crossing(mono, raw_end_idx, window_samples=256)
        if end_idx <= start_idx:
            end_idx = min(total_samples - 1, start_idx + 1)

        core_start_ms = int(round((start_idx / float(sr)) * 1000.0))
        core_end_ms = int(round((end_idx / float(sr)) * 1000.0))
        if core_end_ms <= core_start_ms:
            core_end_ms = core_start_ms + 1

        slice_start = max(0, start_idx - pad_l_samples)
        slice_end = min(total_samples, end_idx + pad_r_samples)
        actual_pad_left_ms = int(round(((start_idx - slice_start) / float(sr)) * 1000.0))
        actual_pad_right_ms = int(round(((slice_end - end_idx) / float(sr)) * 1000.0))

        phrase_id = f"p_{idx:03d}"
        out_slice_path = phrases_dir / f"{phrase_id}_src.wav"
        slice_audio = arr[slice_start:slice_end]
        sf.write(str(out_slice_path), slice_audio, sr, subtype="FLOAT")

        # 在 core 区域计算 F0 分位数与 RMS 能量，避免邻居乐句污染体检档案
        core_mono = mono[start_idx : max(start_idx + 1, end_idx)]
        rms = float(np.sqrt(np.mean(core_mono.astype(np.float64) ** 2)))
        energy_rms_db = round(20.0 * math.log10(max(rms, 1e-9)), 2)

        f0_p50_hz = 0.0
        f0_p95_hz = 0.0
        if core_mono.shape[0] >= 512:
            f0, conf, _backend = extract_f0_contour(
                core_mono,
                sr=sr,
                fmin=70.0,
                fmax=1150.0,
                hop_length=512,
                target_sr=22050,
            )
            voiced = (conf > 0.5) & np.isfinite(f0) & (f0 >= 70.0) & (f0 <= 1150.0)
            if int(np.sum(voiced)) >= 3:
                vf0 = f0[voiced]
                f0_p50_hz = round(float(np.percentile(vf0, 50)), 2)
                f0_p95_hz = round(float(np.percentile(vf0, 95)), 2)

        section_role = _match_section_role(core_start_ms / 1000.0, core_end_ms / 1000.0, sections)
        artifact = audio_artifact_from_file(out_slice_path)

        segments.append(
            PhraseSegment(
                phrase_id=phrase_id,
                core_start_ms=core_start_ms,
                core_end_ms=core_end_ms,
                pad_left_ms=actual_pad_left_ms,
                pad_right_ms=actual_pad_right_ms,
                lang=lang_code,
                lyrics=text,
                section_role=section_role,  # type: ignore[arg-type]
                f0_p50_hz=f0_p50_hz,
                f0_p95_hz=f0_p95_hz,
                energy_rms_db=energy_rms_db,
                source_slice=artifact,
            )
        )

    return segments


@ANALYZERS.register("lyric_aligner")
class LyricAlignerAnalyzer(AnalyzerPlugin):
    """歌词粗对齐 + 元音防硬切校验 + Silero VAD/RMS 换气谷值过零点切句插件"""

    description = "Qwen3 歌词粗对齐 + 防呆回退 Silero VAD/RMS 换气谷值与过零点精切"

    def analyze(
        self,
        ctx: JobContext,
        character_profile: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import soundfile as sf

        cfg = dict(params or {})
        wav_path = Path(cfg.get("wav_path") or ctx.clean_vocals_wav)
        if not wav_path.is_file():
            raise FileNotFoundError(f"缺少待切句音频文件: {wav_path}")

        lyrics = str(cfg.get("lyrics") if cfg.get("lyrics") is not None else (ctx.metadata.get("lyrics") or ""))
        lang_raw = str(cfg.get("lang") or ctx.metadata.get("lang") or "zh").strip().lower()
        try:
            lang = LanguageCode(lang_raw)
        except ValueError:
            lang = LanguageCode.ZH

        pad_left_ms = int(cfg.get("pad_left_ms", 2000))
        pad_right_ms = int(cfg.get("pad_right_ms", 2000))
        min_phrase_sec = float(cfg.get("min_phrase_sec", 2.0))
        max_phrase_sec = float(cfg.get("max_phrase_sec", 25.0))
        target_phrase_sec = float(cfg.get("target_phrase_sec", 12.0))
        vowel_energy_ratio_th = float(cfg.get("vowel_energy_ratio_th", 0.45))
        aligner_fn = cfg.get("_aligner_fn")
        vad_fn = cfg.get("_vad_fn")

        sections = cfg.get("sections")
        if sections is None and ctx.song_profile_path.is_file():
            try:
                sp_data = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
                sections = (sp_data.get("structure") or {}).get("sections")
            except Exception:
                sections = None

        y, sr = sf.read(str(wav_path), dtype="float32")
        fallback_used = False
        alignment_source = "vad_energy_valley"
        raw_spans: Optional[List[Tuple[int, int, str]]] = None

        if lyrics.strip() or aligner_fn is not None:
            candidate_spans = align_with_qwen3(
                wav_path=wav_path,
                lyrics=lyrics,
                lang=lang.value,
                _aligner_fn=aligner_fn,
            )
            if candidate_spans is not None and validate_alignment_boundaries(
                y,
                int(sr),
                candidate_spans,
                vowel_energy_ratio_th=vowel_energy_ratio_th,
            ):
                raw_spans = candidate_spans
                alignment_source = "qwen3_forced_aligner"
                fallback_used = False
            else:
                fallback_used = True
                alignment_source = "vad_energy_valley"

        if raw_spans is None:
            valleys = detect_vad_energy_valleys(
                y,
                int(sr),
                min_phrase_sec=min_phrase_sec,
                max_phrase_sec=max_phrase_sec,
                target_phrase_sec=target_phrase_sec,
                _vad_fn=vad_fn,
            )
            lyric_lines = [ln.strip() for ln in lyrics.splitlines() if ln.strip()]
            if lyric_lines and len(lyric_lines) == len(valleys):
                raw_spans = [(s, e, ln) for (s, e), ln in zip(valleys, lyric_lines)]
            else:
                raw_spans = [(s, e, "") for s, e in valleys]

        phrases = slice_phrases_to_segments(
            wav_path=wav_path,
            job_dir=ctx.job_dir,
            raw_spans=raw_spans,
            lang=lang,
            pad_left_ms=pad_left_ms,
            pad_right_ms=pad_right_ms,
            sections=sections,
        )

        return {
            "lyric_alignment": {
                "fallback_used": fallback_used,
                "alignment_source": alignment_source,
                "phrase_count": len(phrases),
                "phrases": [p.model_dump(mode="json") for p in phrases],
            }
        }
