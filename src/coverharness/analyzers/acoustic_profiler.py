#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/analyzers/acoustic_profiler.py - 歌曲全维度声学体检插件 -> song_profile.json
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..interfaces import AnalyzerPlugin, JobContext
from ..registry import ANALYZERS
from ..schema.character import normalize_character_profile
from ..schema.manifest import PhraseSegment, SongManifest
from ..utils.audio import audio_artifact_from_file
from ..utils.f0 import estimate_vibrato, extract_f0_contour
from .features import (
    analyze_erb_masking,
    analyze_harmony_polyphony,
    analyze_master_fingerprint,
    analyze_phrase_routing,
    analyze_sibilance_and_breath,
    analyze_vocal_effort,
    estimate_key_scale,
    estimate_tempo_profile,
)


def _to_mono(y):
    import numpy as np

    return y.mean(axis=1).astype(np.float32) if y.ndim > 1 else y.astype(np.float32)


def _db(val: float, floor: float = 1e-9) -> float:
    import math

    return 20.0 * math.log10(max(val, floor))


def _band_energies_db(y, sr: int) -> Dict[str, float]:
    """计算人声 4 个核心频段的相对能量分布（以 350-2500Hz 基干区为 0 dB 参考）。"""
    import numpy as np

    if len(y) < 2048:
        return {}
    n_fft = 4096
    hop = 1024
    n_frames = max(1, (len(y) - n_fft) // hop)
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, n_fft),
        strides=(y.strides[0] * hop, y.strides[0]),
    )
    win = np.hanning(n_fft).astype(np.float32)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = rms >= max(float(np.percentile(rms, 85)) * 0.12, 0.01)
    if int(active.sum()) < 5:
        active = np.ones(n_frames, dtype=bool)

    spec = np.abs(np.fft.rfft(frames[active] * win[None, :], axis=1)) ** 2
    mean_psd = np.mean(spec, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    bands = {
        "warmth_150_350": (150.0, 350.0),
        "body_350_2500": (350.0, 2500.0),
        "presence_harsh_2500_6500": (2500.0, 6500.0),
        "air_6500_14000": (6500.0, 14000.0),
    }
    raw = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        raw[name] = float(np.sum(mean_psd[mask])) if np.any(mask) else 1e-12

    ref = max(raw["body_350_2500"], 1e-12)
    return {
        f"{k}_rel_db": round(10.0 * float(np.log10(max(v, 1e-12) / ref)), 2)
        for k, v in raw.items()
    }


def _segment_song_structure(voc_m, inst_m, sr: int) -> Dict[str, Any]:
    """
    以 2 秒步长 / 4 秒滑窗切分歌曲的伴奏密度与人声/伴奏电平差，
    自动识别 'sparse'（前奏/轻唱主歌）与 'dense'（副歌/满编高潮）连续段落。
    """
    import numpy as np

    min_len = min(len(voc_m), len(inst_m))
    duration = min_len / sr
    step = int(2.0 * sr)
    win = int(4.0 * sr)
    if min_len < step:
        return {"duration_sec": round(duration, 2), "sections": []}

    frames: List[Dict[str, Any]] = []
    inst_rms_all = []
    for s in range(0, min_len - step // 2, step):
        e = min(min_len, s + win)
        v_seg = voc_m[s:e]
        i_seg = inst_m[s:e]
        v_rms = float(np.sqrt(np.mean(v_seg ** 2)))
        i_rms = float(np.sqrt(np.mean(i_seg ** 2)))
        inst_rms_all.append(i_rms)
        frames.append(
            {
                "start": s / sr,
                "end": min(min_len, s + step) / sr,
                "v_rms": v_rms,
                "i_rms": i_rms,
            }
        )

    inst_arr = np.array(inst_rms_all, dtype=np.float32)
    active_inst = inst_arr[inst_arr > 0.005]
    p75_inst = float(np.percentile(active_inst, 75)) if active_inst.size else 0.1
    sparse_cutoff = p75_inst * 0.55

    # 为每个 2s 窗口打标签（仅在有人声或伴奏时区分 sparse / dense）
    labels = []
    for f in frames:
        if f["i_rms"] < sparse_cutoff:
            labels.append("sparse")
        else:
            labels.append("dense")

    # 3 帧中值平滑消除抖动
    smoothed = list(labels)
    for i in range(1, len(labels) - 1):
        if labels[i - 1] == labels[i + 1] and labels[i] != labels[i - 1]:
            smoothed[i] = labels[i - 1]

    # 合并连续同标签区间，并真正合并过短 (< min_section_sec) 的碎片段防止段落高频抖动
    raw_sections: List[Dict[str, Any]] = []
    for f, lbl in zip(frames, smoothed):
        if raw_sections and raw_sections[-1]["type"] == lbl:
            raw_sections[-1]["end_sec"] = f["end"]
            raw_sections[-1]["_v"].append(f["v_rms"])
            raw_sections[-1]["_i"].append(f["i_rms"])
        else:
            raw_sections.append(
                {
                    "type": lbl,
                    "start_sec": f["start"],
                    "end_sec": f["end"],
                    "_v": [f["v_rms"]],
                    "_i": [f["i_rms"]],
                }
            )

    def _merge_adjacent_same_type(secs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        merged_list: List[Dict[str, Any]] = []
        for s in secs:
            if merged_list and merged_list[-1]["type"] == s["type"]:
                merged_list[-1]["end_sec"] = s["end_sec"]
                merged_list[-1]["_v"].extend(s["_v"])
                merged_list[-1]["_i"].extend(s["_i"])
            else:
                merged_list.append(s)
        return merged_list

    min_section_sec = min(8.0, duration * 0.25)
    while len(raw_sections) >= 2:
        short_idx = None
        short_dur = float("inf")
        for idx, sec in enumerate(raw_sections):
            d = float(sec["end_sec"]) - float(sec["start_sec"])
            if d < min_section_sec and d < short_dur:
                short_dur = d
                short_idx = idx
        if short_idx is None:
            break

        cur = raw_sections[short_idx]
        cur_i = float(np.mean(cur["_i"])) if cur["_i"] else 0.0
        if short_idx == 0:
            target_idx = 1
        elif short_idx == len(raw_sections) - 1:
            target_idx = short_idx - 1
        else:
            left = raw_sections[short_idx - 1]
            right = raw_sections[short_idx + 1]
            if left["type"] == right["type"]:
                target_idx = short_idx - 1
            else:
                left_i = float(np.mean(left["_i"])) if left["_i"] else 0.0
                right_i = float(np.mean(right["_i"])) if right["_i"] else 0.0
                target_idx = (short_idx - 1) if abs(cur_i - left_i) <= abs(cur_i - right_i) else (short_idx + 1)

        if target_idx < short_idx:
            raw_sections[target_idx]["end_sec"] = cur["end_sec"]
            raw_sections[target_idx]["_v"].extend(cur["_v"])
            raw_sections[target_idx]["_i"].extend(cur["_i"])
        else:
            raw_sections[target_idx]["start_sec"] = cur["start_sec"]
            raw_sections[target_idx]["_v"] = cur["_v"] + raw_sections[target_idx]["_v"]
            raw_sections[target_idx]["_i"] = cur["_i"] + raw_sections[target_idx]["_i"]
        raw_sections.pop(short_idx)
        raw_sections = _merge_adjacent_same_type(raw_sections)

    sections: List[Dict[str, Any]] = []
    for sec in raw_sections:
        v_arr = np.array(sec["_v"], dtype=np.float32)
        i_arr = np.array(sec["_i"], dtype=np.float32)
        v_sing = v_arr[v_arr > 0.012]
        v_mean = float(np.mean(v_sing)) if v_sing.size else float(np.mean(v_arr))
        i_mean = float(np.mean(i_arr))
        has_vocal = bool(v_sing.size > 0)
        sections.append(
            {
                "type": sec["type"],
                "start_sec": round(sec["start_sec"], 2),
                "end_sec": round(sec["end_sec"], 2),
                "duration_sec": round(sec["end_sec"] - sec["start_sec"], 2),
                "has_vocal": has_vocal,
                "vocal_rms_db": round(_db(v_mean), 2),
                "inst_rms_db": round(_db(i_mean), 2),
                "vocal_to_inst_db": round(_db(v_mean) - _db(i_mean), 2) if has_vocal else None,
            }
        )

    # 汇总稀疏段与满编段的平均对比
    sparse_v = [s["vocal_to_inst_db"] for s in sections if s["type"] == "sparse" and s["vocal_to_inst_db"] is not None]
    dense_v = [s["vocal_to_inst_db"] for s in sections if s["type"] == "dense" and s["vocal_to_inst_db"] is not None]
    sparse_i = [s["inst_rms_db"] for s in sections if s["type"] == "sparse" and s["has_vocal"]]
    dense_i = [s["inst_rms_db"] for s in sections if s["type"] == "dense" and s["has_vocal"]]

    inst_contrast_db = (
        round(float(np.mean(dense_i) - np.mean(sparse_i)), 2) if (sparse_i and dense_i) else 0.0
    )

    return {
        "duration_sec": round(duration, 2),
        "has_sparse_intro_or_verse": bool(sparse_v),
        "inst_dynamic_contrast_db": inst_contrast_db,
        "sparse_vocal_to_inst_db": round(float(np.mean(sparse_v)), 2) if sparse_v else None,
        "dense_vocal_to_inst_db": round(float(np.mean(dense_v)), 2) if dense_v else None,
        "sections": sections,
    }


@ANALYZERS.register("acoustic_profiler")
class AcousticProfilerAnalyzer(AnalyzerPlugin):
    """全维度声学体检：音域与黄金区匹配、稀疏/满编段落切分、原曲混响比与频谱轮廓"""

    description = "提取音域 P10/P50/P90、稀疏/满编段落与电平差、原曲混响浓度与 4 频段频谱轮廓"

    def analyze(
        self,
        ctx: JobContext,
        character_profile: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import librosa
        import numpy as np
        import soundfile as sf

        clean_path = ctx.clean_vocals_wav
        inst_path = ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else ctx.instrumental_wav
        if character_profile:
            character_profile = normalize_character_profile(character_profile)
        if not clean_path.is_file():
            raise FileNotFoundError(f"缺少 clean_vocals.wav，请先运行 prep 阶段: {clean_path}")

        voc_y, sr = sf.read(str(clean_path), dtype="float32")
        voc_m = _to_mono(voc_y)

        # 1. 基频与角色黄金音域匹配（通过统一高精度 F0 层：SwiftF0 优先，回退抗八度毛刺 YIN）
        voc_22k = librosa.resample(voc_m, orig_sr=sr, target_sr=22050) if sr != 22050 else voc_m
        rms_22k = librosa.feature.rms(y=voc_22k, frame_length=2048, hop_length=512)[0]
        f0, _f0_conf, f0_backend = extract_f0_contour(
            voc_m, sr=sr, fmin=70.0, fmax=1100.0, hop_length=512, target_sr=22050
        )
        n = min(len(rms_22k), len(f0))
        rms_22k, f0 = rms_22k[:n], f0[:n]
        rms_th = max(float(np.percentile(rms_22k, 90)) * 0.12, 0.008)
        voiced = (rms_22k >= rms_th) & np.isfinite(f0) & (f0 >= 75.0) & (f0 <= 1050.0)
        f0_frame_sec = 512.0 / 22050.0
        vibrato_global = estimate_vibrato(f0, voiced, f0_frame_sec)

        vocal_range = (character_profile or {}).get("vocal_range", {})
        svc_meta = (character_profile or {}).get("seedvc", {})
        target_p50 = float(vocal_range.get("target_p50_hz", svc_meta.get("target_p50_hz", 415.0)))
        target_p90 = float(vocal_range.get("target_p90_hz", svc_meta.get("target_p90_hz", 587.3)))
        comfort_min = float(vocal_range.get("comfortable_min_hz", 240.0))
        ceiling_hz = float(vocal_range.get("ceiling_hz", round(target_p90 * 1.26, 1)))

        if int(voiced.sum()) >= 20:
            import math

            vf0 = f0[voiced]
            p10 = float(np.percentile(vf0, 10))
            p50 = float(np.percentile(vf0, 50))
            p90 = float(np.percentile(vf0, 90))
            p95 = float(np.percentile(vf0, 95))
            shift_p50 = 12.0 * float(np.log2(target_p50 / p50))
            shift_p90 = 12.0 * float(np.log2(target_p90 / p90))
            rec_vocal_pitch = int(round(min(shift_p50, shift_p90)))
            octave_k = int(round(rec_vocal_pitch / 12.0))
            rec_inst_pitch = rec_vocal_pitch - 12 * octave_k
            proj_p10 = p10 * (2.0 ** (rec_vocal_pitch / 12.0))
            proj_p50 = p50 * (2.0 ** (rec_vocal_pitch / 12.0))
            proj_p90 = p90 * (2.0 ** (rec_vocal_pitch / 12.0))
            low_register_pct = float(np.mean((vf0 * (2.0 ** (rec_vocal_pitch / 12.0))) < comfort_min) * 100.0)

            # 计算不突破角色天花板的安全升调上限（用抗 YIN 八度毛刺的 P90 对齐 ceiling_hz * 0.92，留 ~1.4 半音高音余量）
            cap_by_p90 = 12.0 * math.log2((ceiling_hz * 0.92) / max(p90, 1.0))
            max_safe_pitch = max(rec_vocal_pitch, int(math.floor(cap_by_p90)))

            # 若默认推荐下低音掉出舒适区 >15% 且高音仍有余量，计算低音减压推荐 Key
            relief_pitch = rec_vocal_pitch
            if low_register_pct > 15.0 and max_safe_pitch > rec_vocal_pitch:
                relief_pitch = max_safe_pitch
                for cand in range(rec_vocal_pitch + 1, max_safe_pitch + 1):
                    cand_low_pct = float(np.mean((vf0 * (2.0 ** (cand / 12.0))) < comfort_min) * 100.0)
                    if cand_low_pct <= 15.0:
                        relief_pitch = cand
                        break
            relief_oct = int(round(relief_pitch / 12.0))
            relief_inst_pitch = relief_pitch - 12 * relief_oct
            relief_p10 = p10 * (2.0 ** (relief_pitch / 12.0))
            relief_p90 = p90 * (2.0 ** (relief_pitch / 12.0))
            relief_low_pct = float(np.mean((vf0 * (2.0 ** (relief_pitch / 12.0))) < comfort_min) * 100.0)
            wide_range_pinched = bool(relief_low_pct > 15.0)

            # M8.1: 跨性别 / 大跨度八度解耦候选方案（让伴奏移调保持在 [-2, +2] 近无损区间，人声走 ±12 八度）
            octave_relief_options: List[Dict[str, Any]] = []
            if abs(rec_vocal_pitch) >= 5 or abs(rec_inst_pitch) >= 3 or low_register_pct > 15.0:
                oct_dirs = [12] if shift_p50 >= 2.0 else ([-12] if shift_p50 <= -2.0 else [12, -12])
                cands_scored = []
                for oct_shift in oct_dirs:
                    for inst_c in (-2, -1, 0, 1, 2):
                        voc_c = oct_shift + inst_c
                        sc = 2.0 ** (voc_c / 12.0)
                        c_p10 = p10 * sc
                        c_p50 = p50 * sc
                        c_p90 = p90 * sc
                        c_low = float(np.mean((vf0 * sc) < comfort_min) * 100.0)
                        c_high = float(np.mean((vf0 * sc) > ceiling_hz) * 100.0)
                        c_p50_err = abs(12.0 * math.log2(max(c_p50, 1.0) / max(target_p50, 1.0)))
                        rank_cost = c_high * 3.0 + c_low * 1.5 + c_p50_err * 2.0 + abs(inst_c) * 1.8
                        cands_scored.append(
                            (
                                rank_cost,
                                {
                                    "vocal_pitch": int(voc_c),
                                    "inst_pitch": int(inst_c),
                                    "projected_p10_hz": round(c_p10, 1),
                                    "projected_p50_hz": round(c_p50, 1),
                                    "projected_p90_hz": round(c_p90, 1),
                                    "below_comfort_min_pct": round(c_low, 1),
                                    "above_ceiling_pct": round(c_high, 1),
                                    "safe": bool(c_high <= 8.0 and c_low <= 20.0),
                                    "inst_distortion_risk": "none" if inst_c == 0 else "low",
                                },
                            )
                        )
                cands_scored.sort(key=lambda x: x[0])
                octave_relief_options = [item for _, item in cands_scored[:3]]
        else:
            p10 = p50 = p90 = p95 = proj_p10 = proj_p50 = proj_p90 = 0.0
            rec_vocal_pitch = rec_inst_pitch = max_safe_pitch = relief_pitch = relief_inst_pitch = 0
            low_register_pct = relief_p10 = relief_p90 = relief_low_pct = 0.0
            wide_range_pinched = False
            octave_relief_options = []

        pitch_profile = {
            "f0_backend": f0_backend,
            "src_p10_hz": round(p10, 1),
            "src_p50_hz": round(p50, 1),
            "src_p90_hz": round(p90, 1),
            "src_p95_hz": round(p95, 1),
            "target_p50_hz": target_p50,
            "target_p90_hz": target_p90,
            "comfortable_min_hz": comfort_min,
            "ceiling_hz": ceiling_hz,
            "recommended_vocal_pitch": rec_vocal_pitch,
            "recommended_inst_pitch": rec_inst_pitch,
            "projected_p10_hz": round(proj_p10, 1),
            "projected_p50_hz": round(proj_p50, 1),
            "projected_p90_hz": round(proj_p90, 1),
            "below_comfort_min_pct": round(low_register_pct, 1),
            "max_safe_vocal_pitch": max_safe_pitch,
            "low_register_relief_pitch": relief_pitch,
            "low_register_relief_inst_pitch": relief_inst_pitch,
            "relief_projected_p10_hz": round(relief_p10, 1),
            "relief_projected_p90_hz": round(relief_p90, 1),
            "relief_below_comfort_min_pct": round(relief_low_pct, 1),
            "wide_range_pinched": wide_range_pinched,
            "octave_relief_options": octave_relief_options,
            "vibrato": vibrato_global,
        }

        # 2. 段落结构、立体声宽度 (M/S)、BPM 节拍、曲调与 ERB 掩蔽热力图
        structure: Dict[str, Any] = {}
        stereo_profile: Dict[str, Any] = {"measured": False, "recommended_sidechain_mode": "stereo"}
        tempo_profile: Dict[str, Any] = {"measured": False}
        masking_profile: Dict[str, Any] = {"measured": False}
        key_profile: Dict[str, Any] = {"measured": False}
        if inst_path.is_file():
            inst_y, isr = sf.read(str(inst_path), dtype="float32")
            inst_m = _to_mono(inst_y)
            if isr != sr:
                inst_m = librosa.resample(inst_m, orig_sr=isr, target_sr=sr)
                if inst_y.ndim == 2 and inst_y.shape[1] >= 2:
                    inst_y = np.stack(
                        [librosa.resample(inst_y[:, 0], orig_sr=isr, target_sr=sr), librosa.resample(inst_y[:, 1], orig_sr=isr, target_sr=sr)],
                        axis=1,
                    )
                else:
                    inst_y = inst_m
            structure = _segment_song_structure(voc_m, inst_m, sr)

            # M/S 立体声宽度测算（决定侧链应采用 ms_mid 还是 stereo）
            if inst_y.ndim == 2 and inst_y.shape[1] >= 2:
                mid = 0.5 * (inst_y[:, 0] + inst_y[:, 1])
                side = 0.5 * (inst_y[:, 0] - inst_y[:, 1])
                mid_rms = float(np.sqrt(np.mean(mid ** 2)))
                side_rms = float(np.sqrt(np.mean(side ** 2)))
                ms_ratio_db = round(_db(side_rms) - _db(mid_rms), 2)
                stereo_profile = {
                    "measured": True,
                    "inst_mid_rms_db": round(_db(mid_rms), 2),
                    "inst_side_rms_db": round(_db(side_rms), 2),
                    "inst_ms_ratio_db": ms_ratio_db,
                    "recommended_sidechain_mode": "ms_mid" if ms_ratio_db > -12.0 else "stereo",
                }

            tempo_profile = estimate_tempo_profile(inst_m, sr)
            key_profile = estimate_key_scale(inst_m, sr)
            masking_profile = analyze_erb_masking(voc_m, inst_y, sr)
        else:
            key_profile = estimate_key_scale(voc_m, sr)

        # 2.5 分段落音域与发声强度画像（让 AI 直观对比主歌/副歌音高与发声力度）
        section_pitch_profiles: List[Dict[str, Any]] = []
        effort_by_section: Dict[str, Any] = {}
        eff_pitch = relief_pitch if (low_register_pct > 15.0 and max_safe_pitch > rec_vocal_pitch) else rec_vocal_pitch
        for idx_s, sec in enumerate(structure.get("sections", [])):
            s_sec = float(sec["start_sec"])
            e_sec = float(sec["end_sec"])
            f_i0 = max(0, int(round(s_sec / f0_frame_sec)))
            f_i1 = min(len(f0), int(round(e_sec / f0_frame_sec)))
            v_sec = voiced[f_i0:f_i1]
            f_sec = f0[f_i0:f_i1]
            sec_entry: Dict[str, Any] = {
                "index": idx_s,
                "type": sec["type"],
                "start_sec": sec["start_sec"],
                "end_sec": sec["end_sec"],
                "has_vocal": bool(sec.get("has_vocal", False)),
            }
            if int(np.sum(v_sec)) >= 8:
                vf_s = f_sec[v_sec]
                s_p10 = float(np.percentile(vf_s, 10))
                s_p50 = float(np.percentile(vf_s, 50))
                s_p90 = float(np.percentile(vf_s, 90))
                scale_p = 2.0 ** (eff_pitch / 12.0)
                sec_entry.update(
                    {
                        "src_p10_hz": round(s_p10, 1),
                        "src_p50_hz": round(s_p50, 1),
                        "src_p90_hz": round(s_p90, 1),
                        "projected_p10_hz": round(s_p10 * scale_p, 1),
                        "projected_p90_hz": round(s_p90 * scale_p, 1),
                        "range_semitones": round(12.0 * float(np.log2(max(s_p90, 1.0) / max(s_p10, 1.0))), 1),
                        "below_comfort_min_pct": round(float(np.mean((vf_s * scale_p) < comfort_min) * 100.0), 1),
                        "above_ceiling_pct": round(float(np.mean((vf_s * scale_p) > ceiling_hz) * 100.0), 1),
                        "vibrato": estimate_vibrato(f_sec, v_sec, f0_frame_sec),
                    }
                )
            section_pitch_profiles.append(sec_entry)

        # 全曲及按 sparse/dense 汇总的发声强度与频谱倾斜 (Spectral Tilt / H1-H2 / HNR)
        effort_overall = analyze_vocal_effort(voc_m, sr, f0_hz=f0, voiced_mask=voiced, frame_sec=f0_frame_sec)
        for stype in ("sparse", "dense"):
            segs_y = []
            segs_f0 = []
            segs_v = []
            for sec in structure.get("sections", []):
                if sec.get("type") != stype or not sec.get("has_vocal"):
                    continue
                s0_a = max(0, int(round(float(sec["start_sec"]) * sr)))
                s1_a = min(len(voc_m), int(round(float(sec["end_sec"]) * sr)))
                f0_a = max(0, int(round(float(sec["start_sec"]) / f0_frame_sec)))
                f1_a = min(len(f0), int(round(float(sec["end_sec"]) / f0_frame_sec)))
                if s1_a > s0_a + 2048 and f1_a > f0_a:
                    segs_y.append(voc_m[s0_a:s1_a])
                    segs_f0.append(f0[f0_a:f1_a])
                    segs_v.append(voiced[f0_a:f1_a])
            if segs_y:
                effort_by_section[stype] = analyze_vocal_effort(
                    np.concatenate(segs_y),
                    sr,
                    f0_hz=np.concatenate(segs_f0),
                    voiced_mask=np.concatenate(segs_v),
                    frame_sec=f0_frame_sec,
                )

        effort_profile: Dict[str, Any] = {
            "overall": effort_overall,
            "by_section": effort_by_section,
        }

        # 逐句「F0 × H1-H2」双维参考干声路由图（结合伴奏密度阻尼保护，用于 Seed-VC auto_ref_routing 与 AI 精细调参）
        phrase_routing_map = analyze_phrase_routing(
            voc_m,
            sr,
            f0_hz=f0,
            voiced_mask=voiced,
            f0_frame_sec=f0_frame_sec,
            target_pitch=eff_pitch,
            character_profile=character_profile,
            sections=structure.get("sections"),
        )

        # 全曲齿音中心频点与气口分布画像
        sibilance_breath_profile = analyze_sibilance_and_breath(voc_m, sr, voiced_mask=voiced)

        # 原曲全曲母带参考指纹 (LUFS / LRA / True Peak / PSR / 相位相关性 / LTAS)
        reference_master_profile = analyze_master_fingerprint(ctx.input_wav) if ctx.input_wav.is_file() else {"measured": False}

        # 3. 原曲混响浓度、衰减时长 (RT60) 与明暗度分析 (reverb_tail vs clean_vocals)
        reverb_profile: Dict[str, Any] = {"measured": False}
        if ctx.reverb_tail_wav.is_file():
            rev_y, rsr = sf.read(str(ctx.reverb_tail_wav), dtype="float32")
            rev_m = _to_mono(rev_y)
            v_rms = float(np.sqrt(np.mean(voc_m ** 2)))
            r_rms = float(np.sqrt(np.mean(rev_m ** 2)))
            ratio_db = round(_db(r_rms) - _db(v_rms), 2)
            if ratio_db >= -10.5:
                style = "lush_ballad"
                rec_ir = "studio_hall"
            elif ratio_db >= -15.5:
                style = "medium_studio"
                rec_ir = "vocal_plate"
            else:
                style = "dry_intimate"
                rec_ir = "intimate_room"

            # 估算混响高频明暗度 (2.5-8kHz vs 250-1000Hz)
            rev_spec = _band_energies_db(rev_m, rsr)
            tilt_db = round(
                rev_spec.get("presence_harsh_2500_6500_rel_db", -8.0)
                - rev_spec.get("warmth_150_350_rel_db", -8.0),
                2,
            )
            if tilt_db >= 2.0:
                brightness = "bright"
            elif tilt_db <= -3.5:
                brightness = "dark"
                if style == "medium_studio":
                    rec_ir = "warm_chamber"
            else:
                brightness = "neutral"

            # 基于原唱句尾衰减段估算混响 RT60
            rt60_est = 1.35 if style == "medium_studio" else (2.1 if style == "lush_ballad" else 0.7)
            try:
                hop_r = max(1, int(rsr * 0.02))
                n_r = min(len(voc_m), len(rev_m)) // hop_r
                if n_r > 25:
                    v_env = np.sqrt(np.mean(voc_m[: n_r * hop_r].reshape(n_r, hop_r) ** 2, axis=1))
                    r_env = np.sqrt(np.mean(rev_m[: n_r * hop_r].reshape(n_r, hop_r) ** 2, axis=1))
                    v_th = max(float(np.percentile(v_env, 85)) * 0.12, 0.01)
                    decays = []
                    for i in range(2, n_r - 12):
                        if v_env[i - 1] >= v_th and np.all(v_env[i : i + 10] < v_th * 0.5) and r_env[i] > 0.004:
                            seg_db = 20.0 * np.log10(r_env[i : i + 10] + 1e-9)
                            slope = float(np.polyfit(np.arange(10) * 0.02, seg_db, 1)[0])
                            if slope < -5.0:
                                decays.append(float(np.clip(-60.0 / slope, 0.35, 3.8)))
                    if decays:
                        rt60_est = round(float(np.median(decays)), 2)
            except Exception:
                pass

            reverb_profile = {
                "measured": True,
                "clean_vocal_rms_db": round(_db(v_rms), 2),
                "reverb_tail_rms_db": round(_db(r_rms), 2),
                "reverb_to_dry_db": ratio_db,
                "estimated_rt60_sec": rt60_est,
                "reverb_tilt_db": tilt_db,
                "reverb_brightness": brightness,
                "inferred_space_style": style,
                "recommended_ir_preset": rec_ir,
            }

        # 4. 原唱干声 4 频段频谱轮廓
        spectral_profile = _band_energies_db(voc_m, sr)

        # 5. 和声轨存在性、多声部复调复杂度与原唱泄漏风险检测 (M8.2 / M19)
        harmony_profile: Dict[str, Any] = {
            "present": False,
            "rms_db": -90.0,
            "convert_harmony_safe": False,
            "polyphony_score": 0.0,
            "original_harmony_leak_risk": "low",
            "recommended_harmony_source": "none",
        }
        if ctx.backing_vocals_wav.is_file():
            bg_y, bg_sr = sf.read(str(ctx.backing_vocals_wav), dtype="float32")
            bg_m = _to_mono(bg_y)
            bg_rms = float(np.sqrt(np.mean(bg_m ** 2)))
            present = bg_rms > 0.008
            char_meas_p50 = float(
                ((character_profile or {}).get("acoustic_profile") or {})
                .get("measured_vocal_range", {})
                .get("target_p50_hz", 0.0)
                or target_p50
            )
            voc_for_cmp = voc_m
            if bg_sr != sr and present:
                voc_for_cmp = librosa.resample(voc_m, orig_sr=sr, target_sr=bg_sr)
            poly = (
                analyze_harmony_polyphony(
                    bg_m,
                    bg_sr,
                    vocal_mono=voc_for_cmp,
                    src_f0_p50_hz=p50,
                    target_f0_p50_hz=char_meas_p50,
                )
                if present
                else {}
            )
            harmony_profile = {
                "present": present,
                "rms_db": round(_db(bg_rms), 2),
                **poly,
            }

        return {
            "pitch_profile": pitch_profile,
            "section_pitch_profiles": section_pitch_profiles,
            "key_profile": key_profile,
            "structure": structure,
            "tempo_profile": tempo_profile,
            "stereo_profile": stereo_profile,
            "masking_profile": masking_profile,
            "effort_profile": effort_profile,
            "phrase_routing_map": phrase_routing_map,
            "sibilance_breath_profile": sibilance_breath_profile,
            "reverb_profile": reverb_profile,
            "spectral_profile": spectral_profile,
            "harmony_profile": harmony_profile,
            "reference_master_profile": reference_master_profile,
        }


def build_song_manifest_from_profile(
    ctx: JobContext,
    profile: Dict[str, Any],
    phrases: List[PhraseSegment],
    character_id: str,
    global_pitch_shift_semitones: Optional[int] = None,
    job_id: Optional[str] = None,
) -> SongManifest:
    """
    基于声学体检 profile、乐句列表 phrases 与工作区分轨文件构建合法的 SongManifest (schema_version="2.0")。
    """
    if not ctx.clean_vocals_wav.is_file():
        raise FileNotFoundError(f"缺少主唱干声文件 clean_vocals.wav: {ctx.clean_vocals_wav}")

    inst_path = ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else ctx.instrumental_wav
    if not inst_path.is_file():
        raise FileNotFoundError(f"缺少纯伴奏文件 instrumental_base.wav / instrumental.wav: {inst_path}")

    stems: Dict[str, Any] = {
        "lead_dry": audio_artifact_from_file(ctx.clean_vocals_wav),
        "instrumental": audio_artifact_from_file(inst_path),
    }
    if ctx.backing_vocals_wav.is_file():
        stems["harmony_dry"] = audio_artifact_from_file(ctx.backing_vocals_wav)

    if global_pitch_shift_semitones is None:
        pitch_profile = profile.get("pitch_profile") if isinstance(profile, dict) else {}
        if not isinstance(pitch_profile, dict):
            pitch_profile = {}
        pitch_shift = int(round(float(pitch_profile.get("recommended_vocal_pitch", 0))))
    else:
        pitch_shift = int(global_pitch_shift_semitones)

    resolved_job_id = str(job_id or ctx.job_dir.name or ctx.song_title or "untitled_job")

    return SongManifest(
        schema_version="2.0",
        job_id=resolved_job_id,
        character_id=str(character_id),
        global_pitch_shift_semitones=pitch_shift,
        stems=stems,
        phrases=list(phrases),
    )
