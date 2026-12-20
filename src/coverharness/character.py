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
