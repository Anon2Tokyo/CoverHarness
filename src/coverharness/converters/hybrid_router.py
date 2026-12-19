#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/hybrid_router.py - 多引擎分段混合路由转换插件 (如 sparse->rvc_v2, dense->seed_vc)
"""

import time
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..env import log_banner
from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS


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
        rendered: Dict[str, Path] = {}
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
            if cache_key not in rendered:
                out_p = work_dir / f"track_{st}_{eng_name}.wav"
                print(f"[*] [hybrid_router] 段落 '{st}' -> 引擎 '{eng_name}' (pitch={eng_pitch:+d})")
                conv = CONVERTERS.create(eng_name)
                sub_cfg = {
                    **convert_cfg,
                    "engine": eng_name,
                    "pitch": eng_pitch,
                    "params": eng_params,
                    "section_overrides": {},
                }
                conv.convert(ctx, source_wav, out_p, character_profile, sub_cfg, sections=None)
                rendered[cache_key] = out_p
            rendered[st] = rendered[cache_key]

        # 统一采样率 44100Hz 并在段落边界做 120ms 余弦交叉淡化拼接
        target_sr = 44100
        tracks: Dict[str, Any] = {}
        max_len = 0
        for st in active_types:
            y, sr = sf.read(str(rendered[st]), dtype="float32")
            ym = y.mean(axis=1) if y.ndim > 1 else y
            if sr != target_sr:
                ym = librosa.resample(ym, orig_sr=sr, target_sr=target_sr)
            tracks[st] = ym
            max_len = max(max_len, len(ym))

        canvas = np.zeros(max_len, dtype=np.float32)
        cf = int(round(target_sr * 0.12))
        for sec in sections:
            st = str(sec.get("type", "dense"))
            y = tracks[st]
            s0 = max(0, int(round(float(sec["start_sec"]) * target_sr)))
            s1 = min(len(y), int(round(float(sec["end_sec"]) * target_sr)))
            if s1 <= s0:
                continue
            seg = y[s0:s1].copy()
            f_len = min(cf, len(seg) // 4)
            if f_len > 1:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, f_len, dtype=np.float32)))
                if s0 > 0:
                    seg[:f_len] *= ramp
                if s1 < max_len:
                    seg[-f_len:] *= ramp[::-1]
            canvas[s0:s1] += seg

        sf.write(str(output_wav), np.clip(canvas, -0.99, 0.99), target_sr, subtype="PCM_16")
        print(f"[✓] hybrid_router 混合拼接完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
        return output_wav
