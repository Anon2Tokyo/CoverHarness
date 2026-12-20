#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/stitch.py - 分段与局部区间重叠余弦交叉淡化拼接工具
"""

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
