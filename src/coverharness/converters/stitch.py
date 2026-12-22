#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/stitch.py - 分段与局部区间重叠余弦交叉淡化拼接工具
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def pad_and_merge_ranges(
    ranges: List[Tuple[float, float]],
    pad_sec: float,
    max_sec: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """对区间列表两端外扩 pad_sec 并合并重叠区间，确保交叉淡化重叠区内均有有效转换波形。"""
    if not ranges:
        return []
    expanded: List[Tuple[float, float]] = []
    for s, e in ranges:
        s0 = max(0.0, float(s) - pad_sec)
        e0 = float(e) + pad_sec
        if max_sec is not None:
            e0 = min(float(max_sec), e0)
        if e0 > s0:
            expanded.append((s0, e0))
    if not expanded:
        return []
    expanded.sort(key=lambda x: x[0])
    merged: List[Tuple[float, float]] = [expanded[0]]
    for s, e in expanded[1:]:
        if s <= merged[-1][1] + 1e-4:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def blend_section_tracks(
    tracks_by_type: Dict[str, Any],
    sections: List[Dict[str, Any]],
    sample_rate: int,
    crossfade_sec: float = 0.08,
    total_samples: Optional[int] = None,
) -> Any:
    """
    将不同段落类型对应的转换音轨按 sections 时间区间做真正的【重叠余弦交叉淡化】拼接。

    与旧版非重叠首尾淡出/淡入不同，本函数将每个非首/尾边界向外各扩展 crossfade/2 形成重叠窗，
    并通过权重累加归一化保证相邻段落交界处严格满足 w_out + w_in == 1.0，彻底消除 V 型音量凹坑。
    """
    import numpy as np

    if not tracks_by_type:
        raise ValueError("tracks_by_type 不能为空")

    first_arr = next(iter(tracks_by_type.values()))
    is_2d = first_arr.ndim == 2
    n_ch = first_arr.shape[1] if is_2d else 1

    max_len = int(total_samples) if total_samples else 0
    for arr in tracks_by_type.values():
        max_len = max(max_len, int(arr.shape[0]))
    if max_len <= 0:
        return np.zeros((0, n_ch), dtype=np.float32) if is_2d else np.zeros(0, dtype=np.float32)

    canvas = np.zeros((max_len, n_ch), dtype=np.float32) if is_2d else np.zeros(max_len, dtype=np.float32)
    weights = np.zeros(max_len, dtype=np.float32)
    half = max(1, int(round(float(crossfade_sec) * sample_rate * 0.5)))
    cf = 2 * half

    for sec in sections:
        st = str(sec.get("type", "dense"))
        if st not in tracks_by_type:
            continue
        y = tracks_by_type[st]
        y_len = int(y.shape[0])
        s0 = max(0, int(round(float(sec["start_sec"]) * sample_rate)))
        s1 = min(max_len, int(round(float(sec["end_sec"]) * sample_rate)))
        if s1 <= s0 or s0 >= y_len:
            continue

        has_left = s0 > 0
        has_right = s1 < max_len
        ext_s0 = max(0, s0 - half) if has_left else s0
        ext_s1 = min(y_len, s1 + half) if has_right else min(y_len, s1)
        if ext_s1 <= ext_s0:
            continue

        seg = y[ext_s0:ext_s1].astype(np.float32, copy=False)
        seg_len = int(seg.shape[0])
        w = np.ones(seg_len, dtype=np.float32)

        if has_left:
            f_in = min(cf, seg_len)
            if f_in > 0:
                idx = np.arange(f_in, dtype=np.float32) + 0.5
                w[:f_in] *= 0.5 * (1.0 - np.cos(np.pi * idx / float(f_in)))
        if has_right:
            f_out = min(cf, seg_len)
            if f_out > 0:
                idx = np.arange(f_out, dtype=np.float32) + 0.5
                w[-f_out:] *= 0.5 * (1.0 + np.cos(np.pi * idx / float(f_out)))

        if is_2d:
            canvas[ext_s0:ext_s1] += seg * w[:, None]
        else:
            canvas[ext_s0:ext_s1] += seg * w
        weights[ext_s0:ext_s1] += w

    nonzero = weights > 1e-6
    if is_2d:
        canvas[nonzero] /= weights[nonzero, None]
    else:
        canvas[nonzero] /= weights[nonzero]
    return canvas


def patch_audio_span(
    base_y,
    patch_y,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    crossfade_sec: float = 0.08,
    patch_is_full_track: bool = False,
):
    """
    将局部修补波形 patch_y 以严格单位增益余弦交叉淡化无缝拼接回 base_y 的 [start_sec, end_sec] 区间。
    - 若 patch_is_full_track=True，从 patch_y[s0:s1] 取对应片段；
    - 若 patch_is_full_track=False，假定 patch_y 已精确裁剪为 [s0, s1] 区间波形。
    """
    import numpy as np

    res = base_y.astype(np.float32, copy=True)
    is_2d = res.ndim == 2
    n_total = int(res.shape[0])
    s0 = max(0, int(round(float(start_sec) * sample_rate)))
    s1 = min(n_total, int(round(float(end_sec) * sample_rate)))
    seg_len = s1 - s0
    if seg_len <= 0:
        return res

    py = patch_y.astype(np.float32, copy=False)
    if is_2d and py.ndim == 1:
        py = np.stack([py] * res.shape[1], axis=1)
    elif not is_2d and py.ndim == 2:
        py = py.mean(axis=1)

    if patch_is_full_track:
        if py.shape[0] < s1:
            pad_n = s1 - py.shape[0]
            pad_shape = (pad_n, py.shape[1]) if is_2d else (pad_n,)
            py = np.concatenate([py, np.zeros(pad_shape, dtype=np.float32)], axis=0)
        seg = py[s0:s1]
    else:
        seg = py[:seg_len]
        if seg.shape[0] < seg_len:
            pad_n = seg_len - seg.shape[0]
            pad_shape = (pad_n, seg.shape[1]) if is_2d else (pad_n,)
            seg = np.concatenate([seg, np.zeros(pad_shape, dtype=np.float32)], axis=0)

    if is_2d:
        seg = seg[:, : res.shape[1]]

    mask = np.ones(seg_len, dtype=np.float32)
    cf = max(1, int(round(float(crossfade_sec) * sample_rate)))
    f_len = min(cf, seg_len // 3)
    if f_len > 1:
        idx = np.arange(f_len, dtype=np.float32) + 0.5
        ramp = 0.5 * (1.0 - np.cos(np.pi * idx / float(f_len)))
        if s0 > 0:
            mask[:f_len] = ramp
        if s1 < n_total:
            mask[-f_len:] = ramp[::-1]

    if is_2d:
        m = mask[:, None]
        res[s0:s1] = res[s0:s1] * (1.0 - m) + seg * m
    else:
        res[s0:s1] = res[s0:s1] * (1.0 - mask) + seg * mask
    return res


def build_pitch_schedule(
    convert_cfg: Dict[str, Any],
    sections: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    汇总全局 pitch、section_overrides / hybrid_router 分段 pitch 以及 span_overrides 局部 pitch，
    生成有序时间区间音高覆盖表，供 pitch_f0_auditor 做逐帧精确校验。
    """
    schedule: List[Dict[str, Any]] = []
    base_pitch = int(convert_cfg.get("pitch", 0))
    engine = str(convert_cfg.get("engine", ""))
    params = convert_cfg.get("params") or {}
    sec_overrides = convert_cfg.get("section_overrides") or {}
    sec_engines = params.get("section_engines") or {} if engine == "hybrid_router" else {}

    if sections:
        for sec in sections:
            st = str(sec.get("type", "dense"))
            p_val = base_pitch
            if isinstance(sec_engines.get(st), dict) and "pitch" in sec_engines[st]:
                p_val = int(sec_engines[st]["pitch"])
            if isinstance(sec_overrides.get(st), dict) and "pitch" in sec_overrides[st]:
                p_val = int(sec_overrides[st]["pitch"])
            if p_val != base_pitch:
                schedule.append(
                    {
                        "start_sec": float(sec["start_sec"]),
                        "end_sec": float(sec["end_sec"]),
                        "pitch": p_val,
                    }
                )

    for sp in convert_cfg.get("span_overrides") or []:
        if isinstance(sp, dict) and "start_sec" in sp and "end_sec" in sp:
            p_val = int(sp.get("pitch", base_pitch))
            schedule.append(
                {
                    "start_sec": float(sp["start_sec"]),
                    "end_sec": float(sp["end_sec"]),
                    "pitch": p_val,
                }
            )
    return schedule


def apply_convert_span_overrides(
    ctx,
    source_wav,
    base_converted_wav,
    character_profile: Dict[str, Any],
    convert_cfg: Dict[str, Any],
):
    """
    执行 convert.span_overrides 时间戳外科手术局部修补（适用于全部已注册转换引擎，支持跨引擎补救）：
      每条 span 配置: {start_sec, end_sec, engine?, pitch?, params?, crossfade_ms?, pad_sec?}
    """
    import librosa
    import numpy as np
    import soundfile as sf

    from ..registry import CONVERTERS

    spans = convert_cfg.get("span_overrides") or []
    if not spans:
        return base_converted_wav

    src_y, src_sr = sf.read(str(source_wav), dtype="float32")
    base_y, out_sr = sf.read(str(base_converted_wav), dtype="float32")
    total_src_sec = len(src_y) / float(src_sr) if src_sr > 0 else 0.0
    if total_src_sec <= 0:
        return base_converted_wav

    base_engine = str(convert_cfg["engine"])
    base_params = dict(convert_cfg.get("params") or {})
    if base_engine == "hybrid_router":
        default_engine = str(base_params.get("default_engine", "rvc_v2"))
        default_params = dict(base_params.get("default_params") or {})
    else:
        default_engine = base_engine
        default_params = base_params
    base_pitch = int(convert_cfg["pitch"])

    work_dir = ctx.job_dir / f"span_patches_{base_converted_wav.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)
    result = base_y.astype(np.float32, copy=True)

    for idx, sp in enumerate(spans):
        if not isinstance(sp, dict):
            continue
        s_sec = max(0.0, float(sp["start_sec"]))
        e_sec = min(total_src_sec, float(sp["end_sec"]))
        if e_sec - s_sec < 0.08:
            continue
        pad_sec = float(sp.get("pad_sec", 1.5))
        cf_sec = float(sp.get("crossfade_ms", 100.0)) / 1000.0
        span_eng = str(sp.get("engine") or default_engine)
        span_pitch = int(sp.get("pitch", base_pitch))
        span_params = (
            {**default_params, **(sp.get("params") or {})}
            if span_eng == default_engine
            else dict(sp.get("params") or {})
        )
        if span_eng == "seed_vc" and "auto_ref_routing" not in (sp.get("params") or {}):
            span_params["auto_ref_routing"] = False

        p0_sec = max(0.0, s_sec - pad_sec)
        p1_sec = min(total_src_sec, e_sec + pad_sec)
        slice_in = work_dir / f"span_{idx}_{span_eng}_in.wav"
        slice_out = work_dir / f"span_{idx}_{span_eng}_out.wav"
        sf.write(
            str(slice_in),
            src_y[int(round(p0_sec * src_sr)) : int(round(p1_sec * src_sr))],
            src_sr,
            subtype="FLOAT",
        )
        print(
            f"[*] [span_override #{idx + 1}] {s_sec:.2f}s~{e_sec:.2f}s -> 引擎 '{span_eng}' "
            f"(pitch={span_pitch:+d}, pad=±{pad_sec:.1f}s, cf={cf_sec * 1000:.0f}ms)"
        )
        sub_cfg = {
            **convert_cfg,
            "engine": span_eng,
            "pitch": span_pitch,
            "params": span_params,
            "section_overrides": {},
            "span_overrides": [],
        }
        sub_cfg.pop("_allowed_ranges", None)
        CONVERTERS.create(span_eng).convert(
            ctx=ctx,
            source_wav=slice_in,
            output_wav=slice_out,
            character_profile=character_profile,
            convert_cfg=sub_cfg,
            sections=None,
        )

        ov_y, ov_sr = sf.read(str(slice_out), dtype="float32")
        if ov_sr != out_sr:
            if ov_y.ndim == 1:
                ov_y = librosa.resample(ov_y, orig_sr=ov_sr, target_sr=out_sr)
            else:
                ov_y = np.stack(
                    [librosa.resample(ov_y[:, c], orig_sr=ov_sr, target_sr=out_sr) for c in range(ov_y.shape[1])],
                    axis=1,
                )

        trim_head = max(0, int(round((s_sec - p0_sec) * out_sr)))
        seg_len = max(1, int(round((e_sec - s_sec) * out_sr)))
        patch_seg = ov_y[trim_head : trim_head + seg_len]
        result = patch_audio_span(
            result,
            patch_seg,
            sample_rate=out_sr,
            start_sec=s_sec,
            end_sec=e_sec,
            crossfade_sec=cf_sec,
            patch_is_full_track=False,
        )

    sf.write(str(base_converted_wav), result.astype(np.float32), out_sr, subtype="FLOAT")
    print(f"[✓] 已完成 {len(spans)} 处时间戳局部转换修补 -> {base_converted_wav.name}")
    return base_converted_wav


def crop_padded_phrase(
    y: Any,
    sr: int,
    pad_left_ms: int,
    pad_right_ms: int,
    core_duration_ms: Optional[int] = None,
) -> Any:
    """精准裁除乐句前后上下文缓冲，返回核心乐句波形（1D/2D 边界安全）。"""
    import numpy as np

    if sr <= 0:
        raise ValueError(f"采样率必须为正整数: sr={sr}")

    arr = np.asarray(y, dtype=np.float32)
    n = int(arr.shape[0])
    if n == 0:
        return arr.copy()

    left = max(0, int(round((float(pad_left_ms) / 1000.0) * float(sr))))
    right = max(0, int(round((float(pad_right_ms) / 1000.0) * float(sr))))
    left = min(left, n)

    if core_duration_ms is not None:
        core_len = max(0, int(round((float(core_duration_ms) / 1000.0) * float(sr))))
        end = min(n, left + core_len)
    else:
        end = max(left, n - right)
    return arr[left:end].copy()


def stitch_phrases_with_crossfade(
    phrase_wavs: List[Path],
    phrases: List[Any],
    out_wav: Path,
    sr: int = 44100,
    crossfade_ms: float = 60.0,
    engines: Optional[List[str]] = None,
    apply_ltas_between_engines: bool = True,
) -> Path:
    """
    将带前后上下文的 PhraseSegment 音频统一对齐采样率至 sr (44100Hz)，
    跨引擎相邻乐句自动执行 LTAS 频谱底色对齐，并在交界处施加单位增益余弦交叉淡化写入 FLOAT WAV。
    """
    import numpy as np
    import soundfile as sf

    from ..utils.audio import apply_ltas_match, resample_audio

    if not phrase_wavs or len(phrase_wavs) != len(phrases):
        raise ValueError(
            f"phrase_wavs ({len(phrase_wavs)}) 与 phrases ({len(phrases)}) 数量必须一致且非空"
        )
    if engines is not None and len(engines) != len(phrases):
        raise ValueError(f"engines ({len(engines)}) 与 phrases ({len(phrases)}) 数量必须一致")
    if sr <= 0:
        raise ValueError(f"采样率必须为正整数: sr={sr}")

    target_sr = int(sr)
    loaded: List[Any] = []
    cropped: List[Any] = []
    any_stereo = False

    for wav_path, phrase in zip(phrase_wavs, phrases):
        y, file_sr = sf.read(str(wav_path), dtype="float32")
        if int(file_sr) != target_sr:
            y = resample_audio(y, orig_sr=int(file_sr), target_sr=target_sr)
        arr = np.asarray(y, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            any_stereo = True
            arr = arr[:, :2]
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        core_dur_ms = max(0, int(phrase.core_end_ms) - int(phrase.core_start_ms))
        core_y = crop_padded_phrase(
            arr,
            sr=target_sr,
            pad_left_ms=int(phrase.pad_left_ms),
            pad_right_ms=int(phrase.pad_right_ms),
            core_duration_ms=core_dur_ms,
        )
        loaded.append(arr)
        cropped.append(core_y)

    if any_stereo:
        loaded = [np.stack([a, a], axis=1) if a.ndim == 1 else a for a in loaded]
        cropped = [np.stack([c, c], axis=1) if c.ndim == 1 else c for c in cropped]

    # 若相邻两句切换了换声引擎，自动对齐至参考引擎的 LTAS 频谱底色
    ltas_matched_indices: set[int] = set()
    ref_core = cropped[0]
    if engines is not None and apply_ltas_between_engines:
        for i in range(1, len(cropped)):
            if str(engines[i]) != str(engines[i - 1]):
                cropped[i] = apply_ltas_match(cropped[i], ref_core, sr=target_sr)
                loaded[i] = apply_ltas_match(loaded[i], ref_core, sr=target_sr)
                ltas_matched_indices.add(i)

    min_start_ms = min(int(p.core_start_ms) for p in phrases)
    max_end_ms = max(int(p.core_end_ms) for p in phrases)
    total_len = max(1, int(round(((max_end_ms - min_start_ms) / 1000.0) * float(target_sr))))
    half = max(1, int(round((float(crossfade_ms) / 1000.0) * float(target_sr) * 0.5)))

    if any_stereo:
        canvas = np.zeros((total_len, 2), dtype=np.float32)
    else:
        canvas = np.zeros(total_len, dtype=np.float32)
    weights = np.zeros(total_len, dtype=np.float32)

    for i, phrase in enumerate(phrases):
        arr = loaded[i]
        core_y = cropped[i]
        pad_l_req = max(0, int(round((float(phrase.pad_left_ms) / 1000.0) * float(target_sr))))
        pad_l_actual = min(pad_l_req, int(arr.shape[0]))
        core_start_in_arr = pad_l_actual
        core_end_in_arr = min(int(arr.shape[0]), core_start_in_arr + int(core_y.shape[0]))

        s0 = max(0, int(round(((int(phrase.core_start_ms) - min_start_ms) / 1000.0) * float(target_sr))))
        s1 = min(total_len, s0 + int(core_y.shape[0]))
        if s1 <= s0:
            continue

        # 利用原始上下文 padding 做真实重叠余弦交叉淡化（保持单位增益无 V-dip）
        left_avail = min(half, core_start_in_arr, s0) if s0 > 0 else 0
        right_avail = min(half, int(arr.shape[0]) - core_end_in_arr, total_len - s1) if s1 < total_len else 0

        ext_s0 = s0 - left_avail
        ext_s1 = s1 + right_avail
        seg = arr[core_start_in_arr - left_avail : core_end_in_arr + right_avail].astype(np.float32, copy=False)
        seg_len = int(seg.shape[0])
        target_len = ext_s1 - ext_s0
        if seg_len > target_len:
            seg = seg[:target_len]
            seg_len = target_len
        elif seg_len < target_len:
            ext_s1 = ext_s0 + seg_len

        w = np.ones(seg_len, dtype=np.float32)
        if left_avail > 0:
            f_in = min(2 * left_avail, seg_len)
            if f_in > 0:
                idx = np.arange(f_in, dtype=np.float32) + 0.5
                w[:f_in] *= 0.5 * (1.0 - np.cos(np.pi * idx / float(f_in)))
        if right_avail > 0:
            f_out = min(2 * right_avail, seg_len)
            if f_out > 0:
                idx = np.arange(f_out, dtype=np.float32) + 0.5
                w[-f_out:] *= 0.5 * (1.0 + np.cos(np.pi * idx / float(f_out)))

        if any_stereo:
            canvas[ext_s0:ext_s1] += seg * w[:, None]
        else:
            canvas[ext_s0:ext_s1] += seg * w
        weights[ext_s0:ext_s1] += w

    nonzero = weights > 1e-6
    if any_stereo:
        canvas[nonzero] /= weights[nonzero, None]
    else:
        canvas[nonzero] /= weights[nonzero]

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), canvas.astype(np.float32), target_sr, subtype="FLOAT")
    return out_path

