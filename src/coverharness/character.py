#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/character.py - 角色声学档案加载、模型与多情绪参考干声解析
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .env import MODELS_DIR


def normalize_character_profile(meta: Dict[str, Any], character: str = "") -> Dict[str, Any]:
    """
    标准化角色声学档案，确保运行时始终可读到规范字段（vocal_range / acoustic_traits），
    同时向后兼容旧示例模板中的 pitch_range_hz 与 timbre_traits 列表，防止静默回退默认值。
    """
    out = dict(meta or {})
    if character:
        out.setdefault("character", character)

    # 1. 兼容旧版 pitch_range_hz -> 规范 vocal_range
    vr = out.get("vocal_range")
    pr = out.get("pitch_range_hz")
    if (not isinstance(vr, dict) or not vr) and isinstance(pr, dict) and pr:
        c_min = pr.get("comfortable_min_hz", pr.get("comfort_min"))
        s_min = pr.get("sweet_spot_min", c_min)
        s_max = pr.get("sweet_spot_max", pr.get("comfort_max"))
        c_max = pr.get("comfort_max", s_max)
        ceil = pr.get("ceiling_hz", c_max)

        mapped: Dict[str, float] = {}
        if c_min is not None:
            mapped["comfortable_min_hz"] = float(c_min)
        if pr.get("target_p50_hz") is not None:
            mapped["target_p50_hz"] = float(pr["target_p50_hz"])
        elif s_min is not None and s_max is not None and float(s_min) > 0 and float(s_max) > 0:
            mapped["target_p50_hz"] = round(math.sqrt(float(s_min) * float(s_max)), 1)
        if pr.get("target_p90_hz") is not None:
            mapped["target_p90_hz"] = float(pr["target_p90_hz"])
        elif s_max is not None:
            mapped["target_p90_hz"] = float(s_max)
        if ceil is not None:
            mapped["ceiling_hz"] = float(ceil)
        if mapped:
            out["vocal_range"] = mapped

    # 2. 兼容 timbre_traits / list 形式 -> 规范 acoustic_traits 字符串
    traits = out.get("acoustic_traits")
    if traits is None and out.get("timbre_traits") is not None:
        traits = out.get("timbre_traits")
    if isinstance(traits, list):
        out["acoustic_traits"] = ", ".join(str(x).strip() for x in traits if str(x).strip())
    elif traits is not None:
        out["acoustic_traits"] = str(traits)

    return out


def list_characters() -> List[str]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(
        d.name
        for d in MODELS_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "metadata.json").is_file()
    )


def load_character_profile(character: str) -> Dict[str, Any]:
    char_dir = MODELS_DIR / character
    if not char_dir.is_dir():
        raise FileNotFoundError(
            f"角色目录不存在: {char_dir}。可用角色: {', '.join(list_characters()) or '(无)'}"
        )
    meta_path = char_dir / "metadata.json"
    meta: Dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = normalize_character_profile(meta, character=character)
    meta["_char_dir"] = str(char_dir.resolve())
    return meta


def resolve_rvc_models(character: str) -> Tuple[Path, Optional[Path]]:
    char_dir = MODELS_DIR / character
    if not char_dir.is_dir():
        raise FileNotFoundError(f"角色目录不存在: {char_dir}")

    pth_path = char_dir / "model.pth"
    if not pth_path.is_file():
        pth_list = sorted(char_dir.glob("*.pth"), key=lambda p: p.stat().st_size, reverse=True)
        if not pth_list:
            raise FileNotFoundError(f"在 {char_dir} 下未找到任何 RVC .pth 模型文件")
        pth_path = pth_list[0]

    index_path = char_dir / "added.index"
    if not index_path.is_file():
        idx_list = sorted(char_dir.glob("*.index"), key=lambda p: p.stat().st_size, reverse=True)
        index_path = idx_list[0] if idx_list else None

    return pth_path.resolve(), (index_path.resolve() if index_path else None)


def resolve_seedvc_ref(
    character_profile: Dict[str, Any],
    ref_key: str = "default",
    explicit_ref: Optional[str] = None,
) -> Path:
    """
    支持多情绪/多声区参考干声解析：
      1. 显式路径 explicit_ref
      2. metadata.json["refs"][ref_key]（如 soft / mid / belt / high / default）
      3. 目录默认回退 ref_10s.* / ref.*
    """
    if explicit_ref:
        p = Path(explicit_ref).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"指定的参考干声不存在: {p}")
        return p

    char_dir = Path(character_profile["_char_dir"])
    refs = character_profile.get("refs")
    if isinstance(refs, dict):
        rel = refs.get(ref_key) or refs.get("default")
        if rel:
            cand = Path(rel)
            if not cand.is_absolute():
                cand = char_dir / cand
            if cand.is_file():
                return cand.resolve()

    for stem in ("ref_10s", "ref"):
        for ext in (".wav", ".flac", ".mp3", ".m4a"):
            cand = char_dir / f"{stem}{ext}"
            if cand.is_file():
                return cand.resolve()

    raise FileNotFoundError(
        f"角色 '{character_profile.get('character')}' 未找到可用 Seed-VC 参考干声 (ref_key='{ref_key}')"
    )


def resolve_seedvc_finetune(
    character_profile: Dict[str, Any],
    explicit_ckpt: Optional[str] = None,
    explicit_cfg: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    if explicit_ckpt:
        ckpt = Path(explicit_ckpt).expanduser().resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"指定的 Seed-VC 微调权重不存在: {ckpt}")
        cfg = Path(explicit_cfg).expanduser().resolve() if explicit_cfg else next(ckpt.parent.glob("*.yml"), None)
        return ckpt, (cfg.resolve() if cfg and cfg.is_file() else None)

    char_dir = Path(character_profile["_char_dir"])
    local_ft = char_dir / "seedvc_ft.pth"
    if local_ft.is_file():
        cfg = next(char_dir.glob("*.yml"), None)
        return local_ft.resolve(), (cfg.resolve() if cfg else None)

    svc = character_profile.get("seedvc")
    if isinstance(svc, dict) and svc.get("checkpoint"):
        ckpt = Path(svc["checkpoint"])
        cfg = Path(svc["config"]) if svc.get("config") else None
        if ckpt.is_file():
            if cfg is None or not cfg.is_file():
                cfg = next(ckpt.parent.glob("*.yml"), None)
            return ckpt.resolve(), (cfg.resolve() if cfg and cfg.is_file() else None)

    return None, None


def profile_character_audio(
    character: str,
    char_dir: Optional[Path] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """
    自动扫描角色目录下的参考音频，量化角色真实声学档案并写入 metadata.json["acoustic_profile"]：
      - 各参考音频的音域 (P10/P50/P90)、响度、频谱倾斜、H1-H2、HNR、共振峰质心、齿音主峰与发声强度标签
      - 聚合角色声道明亮度、齿音峰、HNR 基线与实测音域（非破坏性写入，不覆盖用户手调 vocal_range）
    """
    import librosa
    import numpy as np
    import soundfile as sf

    from .analyzers.features import analyze_sibilance_and_breath, analyze_vocal_effort
    from .f0 import extract_f0_contour

    cdir = Path(char_dir).expanduser().resolve() if char_dir is not None else (MODELS_DIR / character).resolve()
    if not cdir.is_dir():
        raise FileNotFoundError(f"角色目录不存在: {cdir}")

    meta_path = cdir / "metadata.json"
    raw_meta: Dict[str, Any] = {}
    if meta_path.is_file():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = normalize_character_profile(raw_meta, character=character)

    # 收集待扫描参考音频 {ref_key: Path}
    ref_files: Dict[str, Path] = {}
    refs_cfg = meta.get("refs")
    if isinstance(refs_cfg, dict):
        for rk, rel in refs_cfg.items():
            if not rel:
                continue
            cand = Path(rel)
            if not cand.is_absolute():
                cand = cdir / cand
            if cand.is_file():
                ref_files[str(rk)] = cand.resolve()

    if not ref_files:
        for stem in ("ref_10s", "ref"):
            for ext in (".wav", ".flac", ".mp3", ".m4a"):
                cand = cdir / f"{stem}{ext}"
                if cand.is_file():
                    ref_files["default"] = cand.resolve()
                    break
            if ref_files:
                break

    if not ref_files:
        for p in sorted(cdir.glob("*.wav"))[:8]:
            ref_files[p.stem] = p.resolve()

    if not ref_files:
        raise FileNotFoundError(f"角色 '{character}' 目录 {cdir} 下未找到可供声学建档的参考音频")

    refs_profile: Dict[str, Any] = {}
    pooled_f0: List[Any] = []
    cent_list: List[float] = []
    tilt_list: List[float] = []
    sib_list: List[float] = []
    hnr_list: List[float] = []
    h1h2_list: List[float] = []
    f0_backend = "yin_octave_guarded"
    frame_sec = 512.0 / 22050.0

    for rk, path in ref_files.items():
        y, sr = sf.read(str(path), dtype="float32")
        if y.size == 0:
            continue
        ym = y.mean(axis=1).astype(np.float32) if y.ndim > 1 else y.astype(np.float32)
        dur = len(ym) / float(sr)

        y_22k = librosa.resample(ym, orig_sr=sr, target_sr=22050) if sr != 22050 else ym
        rms_22k = librosa.feature.rms(y=y_22k, frame_length=2048, hop_length=512)[0]
        f0, _conf, f0_backend = extract_f0_contour(ym, sr=sr, fmin=70.0, fmax=1150.0, hop_length=512, target_sr=22050)
        m = min(len(rms_22k), len(f0))
        rms_22k, f0 = rms_22k[:m], f0[:m]
        rms_th = max(float(np.percentile(rms_22k, 90)) * 0.12, 0.008) if m else 0.01
        voiced = (rms_22k >= rms_th) & np.isfinite(f0) & (f0 >= 75.0) & (f0 <= 1100.0)

        vf0 = f0[voiced]
        if len(vf0) >= 5:
            pooled_f0.append(vf0)
            f0_p10 = round(float(np.percentile(vf0, 10)), 1)
            f0_p50 = round(float(np.percentile(vf0, 50)), 1)
            f0_p90 = round(float(np.percentile(vf0, 90)), 1)
        else:
            f0_p10 = f0_p50 = f0_p90 = 0.0

        effort = analyze_vocal_effort(ym, sr, f0_hz=f0, voiced_mask=voiced, frame_sec=frame_sec)
        sib = analyze_sibilance_and_breath(ym, sr, voiced_mask=voiced)

        entry: Dict[str, Any] = {
            "file": path.name,
            "duration_sec": round(dur, 2),
            "f0_p10_hz": f0_p10,
            "f0_p50_hz": f0_p50,
            "f0_p90_hz": f0_p90,
            "effort": effort,
            "sibilance_peak_hz": sib.get("sibilance_peak_hz") if sib.get("measured") else None,
            "sibilance_crest_db": sib.get("sibilance_crest_db") if sib.get("measured") else None,
        }
        refs_profile[rk] = entry

        if effort.get("measured"):
            cent_list.append(float(effort["formant_centroid_hz"]))
            tilt_list.append(float(effort["spectral_tilt_db_per_oct"]))
            if effort.get("hnr_db") is not None:
                hnr_list.append(float(effort["hnr_db"]))
            if effort.get("h1_h2_db") is not None:
                h1h2_list.append(float(effort["h1_h2_db"]))
        if sib.get("measured") and sib.get("sibilance_peak_hz"):
            sib_list.append(float(sib["sibilance_peak_hz"]))

    measured_range: Dict[str, float] = {}
    if pooled_f0:
        all_f0 = np.concatenate(pooled_f0)
        mp10 = float(np.percentile(all_f0, 10))
        mp50 = float(np.percentile(all_f0, 50))
        mp90 = float(np.percentile(all_f0, 90))
        measured_range = {
            "comfortable_min_hz": round(mp10 * 0.92, 1),
            "target_p50_hz": round(mp50, 1),
            "target_p90_hz": round(mp90, 1),
            "ceiling_hz": round(mp90 * 1.24, 1),
        }

    acoustic_profile: Dict[str, Any] = {
        "measured": True,
        "f0_backend": f0_backend,
        "profiled_refs_count": len(refs_profile),
        "formant_centroid_hz": round(float(np.median(cent_list)), 1) if cent_list else None,
        "spectral_tilt_db_per_oct": round(float(np.median(tilt_list)), 2) if tilt_list else None,
        "sibilance_peak_hz": round(float(np.median(sib_list)), 1) if sib_list else None,
        "hnr_db": round(float(np.median(hnr_list)), 2) if hnr_list else None,
        "h1_h2_db": round(float(np.median(h1h2_list)), 2) if h1h2_list else None,
        "measured_vocal_range": measured_range,
        "refs_profile": refs_profile,
    }

    meta["acoustic_profile"] = acoustic_profile
    if (not isinstance(meta.get("vocal_range"), dict) or not meta["vocal_range"]) and measured_range:
        meta["vocal_range"] = measured_range

    if save:
        to_save = {k: v for k, v in meta.items() if k != "_char_dir"}
        meta_path.write_text(json.dumps(to_save, ensure_ascii=False, indent=2), encoding="utf-8")

    return acoustic_profile

