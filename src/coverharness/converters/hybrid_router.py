#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/hybrid_router.py - 多引擎分段混合路由转换插件 (如 sparse->rvc_v2, dense->seed_vc)
"""

import time
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils.audio import log_banner
from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS
from .stitch import blend_section_tracks, pad_and_merge_ranges


@CONVERTERS.register("hybrid_router")
class HybridRouterConverter(ConverterPlugin):
    """按歌曲段落自动路由到不同转换引擎（例如稀疏主歌用 rvc_v2、副歌高音爆发用 seed_vc）并无缝拼接"""

    description = "多引擎分段混合路由（不同段落自由组合 rvc_v2 / seed_vc 等任意已注册引擎）"

    def convert(
        self,
        ctx: JobContext,
        source_wav: Path,
        output_wav: Path,
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        import librosa
        import numpy as np
        import soundfile as sf

        t0 = time.perf_counter()
        log_banner("Stage 2 [音色转换引擎: hybrid_router (多引擎分段路由)]")

        params = convert_cfg.get("params") or {}
        default_engine = str(params.get("default_engine", "rvc_v2"))
        default_params = dict(params.get("default_params") or {})
        section_engines = params.get("section_engines") or {}
        pitch = int(convert_cfg["pitch"])

        work_dir = ctx.job_dir / f"hybrid_{output_wav.stem}"
        work_dir.mkdir(parents=True, exist_ok=True)

        if not sections or not section_engines:
            conv = CONVERTERS.create(default_engine)
            sub_cfg = {**convert_cfg, "engine": default_engine, "params": default_params, "section_overrides": {}}
            return conv.convert(ctx, source_wav, output_wav, character_profile, sub_cfg, sections=None)

        # 为涉及到的每种段落类型运行其指定引擎
        active_types = sorted({str(s.get("type", "dense")) for s in sections})
        # 按路由键聚合并为各引擎计算所需时间区间（外扩 0.25s 供 120ms 重叠交叉淡化），避免全曲冗余推理
        src_info = sf.info(str(source_wav))
        src_dur = src_info.frames / float(src_info.samplerate) if src_info.samplerate > 0 else None
        route_info: Dict[str, Dict[str, Any]] = {}
        key_ranges: Dict[str, List[tuple]] = {}
        type_to_key: Dict[str, str] = {}

        for st in active_types:
            route = section_engines.get(st)
            if isinstance(route, dict) and route.get("engine"):
                eng_name = str(route["engine"])
                eng_params = dict(route.get("params") or {})
                eng_pitch = int(route.get("pitch", pitch))
            else:
                eng_name = default_engine
                eng_params = dict(default_params)
                eng_pitch = pitch

            cache_key = f"{eng_name}_{eng_pitch}_{hash(str(sorted(eng_params.items()))) & 0xffff:x}"
            type_to_key[st] = cache_key
            route_info[cache_key] = {"engine": eng_name, "params": eng_params, "pitch": eng_pitch, "st": st}

        for sec in sections:
            st = str(sec.get("type", "dense"))
            ck = type_to_key[st]
            key_ranges.setdefault(ck, []).append((float(sec["start_sec"]), float(sec["end_sec"])))

        rendered: Dict[str, Path] = {}
        for ck, info in route_info.items():
            eng_name = info["engine"]
            eng_params = info["params"]
            eng_pitch = info["pitch"]
            st_label = info["st"]
            out_p = work_dir / f"track_{st_label}_{eng_name}.wav"
            padded = pad_and_merge_ranges(key_ranges.get(ck, []), pad_sec=0.25, max_sec=src_dur)
            print(f"[*] [hybrid_router] 路由组 '{st_label}' -> 引擎 '{eng_name}' (pitch={eng_pitch:+d}, {len(padded)} 段)")
            conv = CONVERTERS.create(eng_name)
            sub_cfg = {
                **convert_cfg,
                "engine": eng_name,
                "pitch": eng_pitch,
                "params": eng_params,
                "section_overrides": {},
                "_allowed_ranges": padded,
            }
            conv.convert(ctx, source_wav, out_p, character_profile, sub_cfg, sections=None)
            rendered[ck] = out_p

        # 统一采样率 44100Hz 并做真正的 120ms 重叠余弦交叉淡化拼接（消除边界 V 型音量凹坑）
        target_sr = 44100
        tracks: Dict[str, Any] = {}
        loaded_by_key: Dict[str, Any] = {}
        for ck, path in rendered.items():
            y, sr = sf.read(str(path), dtype="float32")
            ym = y.mean(axis=1) if y.ndim > 1 else y
            if sr != target_sr:
                ym = librosa.resample(ym, orig_sr=sr, target_sr=target_sr)
            loaded_by_key[ck] = ym
        for st in active_types:
            tracks[st] = loaded_by_key[type_to_key[st]]

        canvas = blend_section_tracks(tracks, sections, target_sr, crossfade_sec=0.12)
        sf.write(str(output_wav), canvas.astype(np.float32), target_sr, subtype="FLOAT")
        print(f"[✓] hybrid_router 混合拼接完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
        return output_wav
