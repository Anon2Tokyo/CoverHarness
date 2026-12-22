#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/schema/character.py - 角色声学档案 Pydantic v2 模型、多模型权重与参考干声解析
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from .config import get_config


class VocalRange(BaseModel):
    comfortable_min_hz: float
    target_p50_hz: float
    target_p90_hz: float
    ceiling_hz: float


class ModelArtifacts(BaseModel):
    clean_primary_pth: Optional[Path] = None
    clean_fallback_pth: Optional[Path] = None
    clean_index: Optional[Path] = None
    belt_yingmusic_ckpt: Optional[Path] = None
    seedvc_ft_ckpt: Optional[Path] = None
    seedvc_ft_cfg: Optional[Path] = None


class CharacterProfile(BaseModel):
    model_config = ConfigDict(extra="allow")

    character: str
    display_name: Optional[str] = None
    vocal_range: Optional[VocalRange] = None
    acoustic_traits: str = ""
    refs: Dict[str, str] = Field(default_factory=dict)
    available_engines: List[str] = Field(default_factory=list)
    models: ModelArtifacts = Field(default_factory=ModelArtifacts)
    acoustic_profile: Optional[Dict[str, Any]] = None


def _effective_models_dir(models_dir: Optional[Path]) -> Path:
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve()
    cfg = get_config()
    return cfg._resolve_path(cfg.paths.models_dir)


def _as_profile_dict(profile: Union[Dict[str, Any], CharacterProfile]) -> Dict[str, Any]:
    if isinstance(profile, CharacterProfile):
        return profile.model_dump()
    return dict(profile)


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

    # 3. 规范化 models 字段容器
    if not isinstance(out.get("models"), dict):
        out["models"] = {}

    return out


def list_characters(models_dir: Optional[Path] = None) -> List[str]:
    root = _effective_models_dir(models_dir)
    if not root.is_dir():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "metadata.json").is_file()
    )


def load_character_profile(character: str, models_dir: Optional[Path] = None) -> Dict[str, Any]:
    root = _effective_models_dir(models_dir)
    char_dir = root / character
    if not char_dir.is_dir():
        raise FileNotFoundError(
            f"角色目录不存在: {char_dir}。可用角色: {', '.join(list_characters(models_dir=root)) or '(无)'}"
        )
    meta_path = char_dir / "metadata.json"
    meta: Dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = normalize_character_profile(meta, character=character)
    meta["_char_dir"] = str(char_dir.resolve())
    return meta


def _resolve_model_candidate(char_dir: Path, raw: Any) -> Optional[Path]:
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    cand = p if p.is_absolute() else (char_dir / p)
    return cand.resolve() if cand.is_file() else None


def resolve_rvc_models(character: str, models_dir: Optional[Path] = None) -> Tuple[Path, Optional[Path]]:
    root = _effective_models_dir(models_dir)
    char_dir = root / character
    if not char_dir.is_dir():
        raise FileNotFoundError(f"角色目录不存在: {char_dir}")

    meta: Dict[str, Any] = {}
    meta_path = char_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    models_cfg = meta.get("models") if isinstance(meta.get("models"), dict) else {}

    pth_path = _resolve_model_candidate(char_dir, models_cfg.get("clean_primary_pth"))
    if pth_path is None:
        pth_path = _resolve_model_candidate(char_dir, models_cfg.get("clean_fallback_pth"))
    if pth_path is None:
        default_pth = char_dir / "model.pth"
        if default_pth.is_file():
            pth_path = default_pth.resolve()
    if pth_path is None:
        pth_list = sorted(char_dir.glob("*.pth"), key=lambda p: p.stat().st_size, reverse=True)
        if not pth_list:
            raise FileNotFoundError(f"在 {char_dir} 下未找到任何 RVC .pth 模型文件")
        pth_path = pth_list[0].resolve()

    index_path = _resolve_model_candidate(char_dir, models_cfg.get("clean_index"))
    if index_path is None:
        default_idx = char_dir / "added.index"
        if default_idx.is_file():
            index_path = default_idx.resolve()
        else:
            idx_list = sorted(char_dir.glob("*.index"), key=lambda p: p.stat().st_size, reverse=True)
            index_path = idx_list[0].resolve() if idx_list else None

    return pth_path, index_path


def resolve_seedvc_ref(
    character_profile: Union[Dict[str, Any], CharacterProfile],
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

    prof = _as_profile_dict(character_profile)
    char_dir = Path(prof["_char_dir"])
    refs = prof.get("refs")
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
        f"角色 '{prof.get('character')}' 未找到可用 Seed-VC 参考干声 (ref_key='{ref_key}')"
    )


def resolve_seedvc_finetune(
    character_profile: Union[Dict[str, Any], CharacterProfile],
    explicit_ckpt: Optional[str] = None,
    explicit_cfg: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    if explicit_ckpt:
        ckpt = Path(explicit_ckpt).expanduser().resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"指定的 Seed-VC 微调权重不存在: {ckpt}")
        cfg = Path(explicit_cfg).expanduser().resolve() if explicit_cfg else next(ckpt.parent.glob("*.yml"), None)
        return ckpt, (cfg.resolve() if cfg and cfg.is_file() else None)

    prof = _as_profile_dict(character_profile)
    char_dir = Path(prof["_char_dir"])

    models_cfg = prof.get("models")
    if isinstance(models_cfg, dict) and models_cfg.get("seedvc_ft_ckpt"):
        ckpt = _resolve_model_candidate(char_dir, models_cfg.get("seedvc_ft_ckpt"))
        if ckpt is not None:
            cfg = _resolve_model_candidate(char_dir, models_cfg.get("seedvc_ft_cfg"))
            if cfg is None:
                found = next(ckpt.parent.glob("*.yml"), None)
                cfg = found.resolve() if found and found.is_file() else None
            return ckpt, cfg

    local_ft = char_dir / "seedvc_ft.pth"
    if local_ft.is_file():
        cfg = next(char_dir.glob("*.yml"), None)
        return local_ft.resolve(), (cfg.resolve() if cfg else None)

    svc = prof.get("seedvc")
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

    from ..analyzers.features import analyze_sibilance_and_breath, analyze_vocal_effort
    from ..utils.f0 import extract_f0_contour

    cdir = (
        Path(char_dir).expanduser().resolve()
        if char_dir is not None
        else (_effective_models_dir(None) / character).resolve()
    )
    if not cdir.is_dir():
        raise FileNotFoundError(f"角色目录不存在: {cdir}")

    meta_path = cdir / "metadata.json"
    raw_meta: Dict[str, Any] = {}
    if meta_path.is_file():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = normalize_character_profile(raw_meta, character=character)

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


def extract_character_refs(
    character: str,
    input_dir: Path,
    char_dir: Optional[Path] = None,
    clip_sec: float = 10.0,
    step_sec: float = 2.0,
    save: bool = True,
) -> Dict[str, Any]:
    """
    全自动按【角色自身 F0 分位数 × 声带闭合度 (H1-H2) 四象限】从干声目录中提取最干净独唱参考片段：
      - 支持扫描 prep 产出的子目录或任意纯人声 .wav/.flac 目录
      - 自动核验高独唱信噪比（若存在和声/伴奏轨）与高有效歌唱占比
      - 自动导出 ref_soft / ref_mid / ref_default / ref_belt / ref_high
      - 自动非破坏性更新 metadata.json["refs"] 并联动执行 profile_character_audio
    """
    import librosa
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    from ..analyzers.features import analyze_vocal_effort
    from ..utils.f0 import extract_f0_contour

    in_root = Path(input_dir).expanduser().resolve()
    if not in_root.is_dir():
        raise FileNotFoundError(f"输入素材目录不存在: {in_root}")

    cdir = (
        Path(char_dir).expanduser().resolve()
        if char_dir is not None
        else (_effective_models_dir(None) / character).resolve()
    )
    cdir.mkdir(parents=True, exist_ok=True)

    vocal_files = sorted(in_root.rglob("clean_vocals.wav"))
    if not vocal_files:
        skip_tokens = ("instrumental", "backing", "reverb", "01_input", "inst_", "aspiration")
        vocal_files = [
            p
            for p in sorted(list(in_root.rglob("*.wav")) + list(in_root.rglob("*.flac")))
            if not any(tok in p.stem.lower() for tok in skip_tokens)
        ]
    if not vocal_files:
        raise FileNotFoundError(f"目录 {in_root} 下未找到可供提取参考干声的音频文件")

    def _safe_db(val: float) -> float:
        return 20.0 * math.log10(max(val, 1e-9))

    target_sr = 44100
    f0_frame_sec = 512.0 / 22050.0
    candidates: List[Dict[str, Any]] = []

    for vf in vocal_files:
        y, sr = sf.read(str(vf), dtype="float32")
        if y.size == 0:
            continue
        if sr != target_sr:
            if y.ndim == 1:
                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            else:
                y = np.stack([librosa.resample(y[:, c], orig_sr=sr, target_sr=target_sr) for c in range(y.shape[1])], axis=1)
            sr = target_sr
        ym = y.mean(axis=1).astype(np.float32) if y.ndim > 1 else y.astype(np.float32)
        dur = len(ym) / float(sr)
        if dur < min(clip_sec, 3.0):
            continue
        eff_clip = min(float(clip_sec), dur)

        bg_m = None
        inst_m = None
        bg_p = vf.parent / "backing_vocals.wav"
        if bg_p.is_file():
            by, bsr = sf.read(str(bg_p), dtype="float32")
            bm = by.mean(axis=1).astype(np.float32) if by.ndim > 1 else by.astype(np.float32)
            bg_m = librosa.resample(bm, orig_sr=bsr, target_sr=sr) if bsr != sr else bm
        for inst_name in ("instrumental_base.wav", "instrumental.wav"):
            ip = vf.parent / inst_name
            if ip.is_file():
                iy, isr = sf.read(str(ip), dtype="float32")
                im = iy.mean(axis=1).astype(np.float32) if iy.ndim > 1 else iy.astype(np.float32)
                inst_m = librosa.resample(im, orig_sr=isr, target_sr=sr) if isr != sr else im
                break

        y22 = librosa.resample(ym, orig_sr=sr, target_sr=22050)
        rms22 = librosa.feature.rms(y=y22, frame_length=2048, hop_length=512)[0]
        f0, _conf, _be = extract_f0_contour(ym, sr=sr, fmin=70.0, fmax=1150.0, hop_length=512, target_sr=22050)
        nf = min(len(rms22), len(f0))
        rms22, f0 = rms22[:nf], f0[:nf]
        rms_th = max(float(np.percentile(rms22, 90)) * 0.14, 0.01) if nf else 0.01
        voiced = (rms22 >= rms_th) & np.isfinite(f0) & (f0 >= 75.0) & (f0 <= 1100.0)

        win_n = int(round(eff_clip * sr))
        step_n = max(1, int(round(max(step_sec, 0.5) * sr)))
        starts = list(range(0, max(1, len(ym) - win_n + 1), step_n))
        for s0 in starts:
            e0 = min(len(ym), s0 + win_n)
            s_sec = s0 / float(sr)
            e_sec = e0 / float(sr)
            seg_m = ym[s0:e0]
            hop_a = max(1, int(sr * 0.02))
            n_ab = len(seg_m) // hop_a
            if n_ab < 5:
                continue
            ab_rms = np.sqrt(np.mean(seg_m[: n_ab * hop_a].reshape(n_ab, hop_a) ** 2, axis=1) + 1e-12)
            active_ratio = float(np.mean(ab_rms >= 0.015))
            if active_ratio < 0.45:
                continue

            fi0 = max(0, int(round(s_sec / f0_frame_sec)))
            fi1 = min(nf, int(round(e_sec / f0_frame_sec)))
            vf0 = f0[fi0:fi1][voiced[fi0:fi1]]
            if len(vf0) < 8:
                continue

            eff = analyze_vocal_effort(seg_m, sr, f0_hz=f0[fi0:fi1], voiced_mask=voiced[fi0:fi1], frame_sec=f0_frame_sec)
            if not eff.get("measured"):
                continue

            v_rms = float(np.sqrt(np.mean(seg_m ** 2))) + 1e-9
            solo_db = 30.0
            if bg_m is not None and e0 <= len(bg_m):
                b_rms = float(np.sqrt(np.mean(bg_m[s0:e0] ** 2))) + 1e-9
                solo_db = _safe_db(v_rms) - _safe_db(b_rms)
            vi_db = 6.0
            if inst_m is not None and e0 <= len(inst_m):
                i_rms = float(np.sqrt(np.mean(inst_m[s0:e0] ** 2))) + 1e-9
                vi_db = _safe_db(v_rms) - _safe_db(i_rms)

            hnr = float(eff.get("hnr_db") or 8.0)
            h12 = float(eff.get("h1_h2_db") if eff.get("h1_h2_db") is not None else 2.0)
            tilt = float(eff.get("spectral_tilt_db_per_oct") or -6.0)
            p10 = float(np.percentile(vf0, 10))
            p25 = float(np.percentile(vf0, 25))
            p50 = float(np.percentile(vf0, 50))
            p75 = float(np.percentile(vf0, 75))
            p90 = float(np.percentile(vf0, 90))
            range_st = 12.0 * math.log2(max(p90, 1.0) / max(p10, 1.0))
            iqr_st = 12.0 * math.log2(max(p75, 1.0) / max(p25, 1.0))
            upper_move_st = 12.0 * math.log2(max(p90, 1.0) / max(p50, 1.0))

            is_inst_bleed = (iqr_st < 1.0 and upper_move_st < 0.8) or (h12 < -11.0)
            non_melodic_pen = -10.0 if is_inst_bleed else 0.0
            solo_purity_bonus = 2.0 if solo_db >= 20.0 else (-2.5 if solo_db < 18.0 else 0.0)
            clean_score = (
                min(solo_db, 32.0) * 0.12
                + solo_purity_bonus
                + max(-6.0, min(vi_db, 4.0)) * 0.12
                + active_ratio * 3.0
                + min(max(hnr, 0.0), 18.0) * 0.08
                + non_melodic_pen
            )
            candidates.append(
                {
                    "file": vf,
                    "start_sec": round(s_sec, 2),
                    "end_sec": round(e_sec, 2),
                    "s0": s0,
                    "e0": e0,
                    "f0_p10_hz": p10,
                    "f0_p50_hz": p50,
                    "f0_p90_hz": p90,
                    "range_st": round(range_st, 2),
                    "iqr_st": round(iqr_st, 2),
                    "is_inst_bleed": is_inst_bleed,
                    "h1_h2_db": h12,
                    "spectral_tilt_db_per_oct": tilt,
                    "hnr_db": hnr,
                    "active_ratio": round(active_ratio, 3),
                    "solo_margin_db": round(solo_db, 1),
                    "vi_margin_db": round(vi_db, 1),
                    "clean_score": clean_score,
                }
            )

    if not candidates:
        raise RuntimeError(f"在 {in_root} 中未找到满足有效歌唱时长与基频条件的候选窗口")

    melodic_cands = [c for c in candidates if not c["is_inst_bleed"]]
    if len(melodic_cands) >= 5:
        candidates = melodic_cands

    f0_p50s = np.array([c["f0_p50_hz"] for c in candidates], dtype=np.float64)
    f0_p90s = np.array([c["f0_p90_hz"] for c in candidates], dtype=np.float64)
    h12s = np.array([c["h1_h2_db"] for c in candidates], dtype=np.float64)
    tilts = np.array([c["spectral_tilt_db_per_oct"] for c in candidates], dtype=np.float64)

    f0_q25, f0_q50, f0_q70 = float(np.percentile(f0_p50s, 25)), float(np.percentile(f0_p50s, 50)), float(np.percentile(f0_p50s, 70))
    f0_span = max(float(np.percentile(f0_p50s, 90) - np.percentile(f0_p50s, 10)), 25.0)
    h12_q50 = float(np.percentile(h12s, 50))
    h12_span = max(float(np.percentile(h12s, 90) - np.percentile(h12s, 10)), 4.0)
    tilt_span = max(float(np.percentile(tilts, 90) - np.percentile(tilts, 10)), 2.0)

    def _overlaps_picked(cand: Dict[str, Any], picked: List[Dict[str, Any]]) -> bool:
        for p in picked:
            if p["file"] == cand["file"] and min(cand["end_sec"], p["end_sec"]) - max(cand["start_sec"], p["start_sec"]) > 2.0:
                return True
        return False

    def _pick(score_fn, picked: List[Dict[str, Any]]) -> Dict[str, Any]:
        non_ov = [c for c in candidates if not _overlaps_picked(c, picked)]
        pool = non_ov if non_ov else candidates
        return max(pool, key=score_fn)

    picked_list: List[Dict[str, Any]] = []
    selected: Dict[str, Dict[str, Any]] = {}

    selected["soft"] = _pick(
        lambda c: c["clean_score"]
        + ((c["h1_h2_db"] - h12_q50) / h12_span) * 3.2
        - (max(0.0, c["f0_p50_hz"] - f0_q25) / f0_span) * 2.2,
        picked_list,
    )
    picked_list.append(selected["soft"])

    f90_q50 = float(np.percentile(f0_p90s, 50))
    f90_span = max(float(np.percentile(f0_p90s, 90) - np.percentile(f0_p90s, 10)), 30.0)
    selected["high"] = _pick(
        lambda c: c["clean_score"]
        + (2.2 if c["solo_margin_db"] >= 20.0 else (-3.5 if c["solo_margin_db"] < 18.0 else 0.0))
        + ((c["f0_p90_hz"] - f90_q50) / f90_span) * 3.2
        + ((c["f0_p50_hz"] - f0_q50) / f0_span) * 1.4,
        picked_list,
    )
    picked_list.append(selected["high"])

    selected["belt"] = _pick(
        lambda c: c["clean_score"]
        + (2.0 if c["solo_margin_db"] >= 20.0 else (-3.0 if c["solo_margin_db"] < 18.0 else 0.0))
        - ((c["h1_h2_db"] - h12_q50) / h12_span) * 3.2
        + ((c["f0_p50_hz"] - f0_q50) / f0_span) * 1.6
        + ((c["spectral_tilt_db_per_oct"] - float(np.median(tilts))) / tilt_span) * 1.2,
        picked_list,
    )
    picked_list.append(selected["belt"])

    selected["mid"] = _pick(
        lambda c: c["clean_score"]
        - abs(c["f0_p50_hz"] - f0_q50) / f0_span * 2.4
        - abs(c["h1_h2_db"] - h12_q50) / h12_span * 1.5
        + min(c["hnr_db"], 18.0) * 0.12,
        picked_list,
    )
    picked_list.append(selected["mid"])

    selected["default"] = _pick(
        lambda c: c["clean_score"]
        - abs(c["f0_p50_hz"] - f0_q70) / f0_span * 2.8
        - (max(0.0, c["h1_h2_db"] - h12_q50) / h12_span) * 1.2,
        picked_list,
    )

    sos_hp = butter(2, 65.0 / (0.5 * target_sr), btype="high", output="sos")
    target_peak = float(10.0 ** (-1.5 / 20.0))
    exported_summary: Dict[str, Any] = {}
    new_refs_map: Dict[str, str] = {}

    audio_cache: Dict[Path, Any] = {}
    for slot, cand in selected.items():
        vf = cand["file"]
        if vf not in audio_cache:
            raw_y, raw_sr = sf.read(str(vf), dtype="float32")
            if raw_sr != target_sr:
                if raw_y.ndim == 1:
                    raw_y = librosa.resample(raw_y, orig_sr=raw_sr, target_sr=target_sr)
                else:
                    raw_y = np.stack(
                        [librosa.resample(raw_y[:, c], orig_sr=raw_sr, target_sr=target_sr) for c in range(raw_y.shape[1])],
                        axis=1,
                    )
            if raw_y.ndim == 1:
                raw_y = np.stack([raw_y, raw_y], axis=1)
            audio_cache[vf] = raw_y.astype(np.float32)

        clip = audio_cache[vf][cand["s0"] : cand["e0"]].copy()
        padlen = min(len(clip) - 1, 3 * (2 * len(sos_hp) + 1))
        if len(clip) > padlen and padlen > 0:
            clip = sosfiltfilt(sos_hp, clip.astype(np.float64), axis=0, padlen=padlen).astype(np.float32)
        pk = float(np.max(np.abs(clip))) + 1e-9
        clip = (clip * (target_peak / pk)).astype(np.float32)

        fade_n = min(int(0.025 * target_sr), len(clip) // 4)
        if fade_n > 1:
            fi = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
            clip[:fade_n] *= fi[:, None]
            clip[-fade_n:] *= fi[::-1, None]

        out_name = f"ref_{slot}.wav"
        out_path = cdir / out_name
        if save:
            sf.write(str(out_path), clip, target_sr, subtype="PCM_16")
        new_refs_map[slot] = out_name
        exported_summary[slot] = {
            "file": out_name,
            "source_file": str(vf.name),
            "source_parent": str(vf.parent.name),
            "start_sec": cand["start_sec"],
            "end_sec": cand["end_sec"],
            "f0_p50_hz": round(cand["f0_p50_hz"], 1),
            "f0_p90_hz": round(cand["f0_p90_hz"], 1),
            "h1_h2_db": round(cand["h1_h2_db"], 2),
            "hnr_db": round(cand["hnr_db"], 2),
            "solo_margin_db": cand["solo_margin_db"],
            "vi_margin_db": cand["vi_margin_db"],
        }

    meta_path = cdir / "metadata.json"
    raw_meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.is_file() else {}
    meta = normalize_character_profile(raw_meta, character=character)
    merged_refs = dict(meta.get("refs") or {})
    merged_refs.update(new_refs_map)
    meta["refs"] = merged_refs
    engines = list(meta.get("available_engines") or [])
    if "seed_vc" not in engines:
        engines.append("seed_vc")
    meta["available_engines"] = engines

    acoustic_profile = None
    if save:
        to_save = {k: v for k, v in meta.items() if k != "_char_dir"}
        meta_path.write_text(json.dumps(to_save, ensure_ascii=False, indent=2), encoding="utf-8")
        acoustic_profile = profile_character_audio(character=character, char_dir=cdir, save=True)

    return {
        "character": character,
        "char_dir": str(cdir),
        "scanned_files": len(vocal_files),
        "scanned_windows": len(candidates),
        "saved": save,
        "extracted_refs": exported_summary,
        "acoustic_profile_updated": acoustic_profile is not None,
    }
