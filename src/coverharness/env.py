#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/env.py - Configuration loader (coverharness.toml + env vars),
cache isolation, FFmpeg resolution, and common audio utilities.
"""

import os
import re
import sys
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _load_toml_config() -> Tuple[Dict[str, Any], Path]:
    """Load coverharness.toml from COVERHARNESS_CONFIG or current working directory."""
    env_cfg = os.environ.get("COVERHARNESS_CONFIG")
    if env_cfg:
        cfg_path = Path(env_cfg).expanduser().resolve()
        if cfg_path.is_file():
            return tomllib.loads(cfg_path.read_text(encoding="utf-8")), cfg_path.parent
    cwd_cfg = Path.cwd() / "coverharness.toml"
    if cwd_cfg.is_file():
        return tomllib.loads(cwd_cfg.read_text(encoding="utf-8")), cwd_cfg.parent
    return {}, Path.cwd()


def _resolve_path(
    env_key: str,
    cfg: Dict[str, Any],
    section: str,
    key: str,
    base_dir: Path,
    default_rel: str,
) -> Path:
    val = os.environ.get(env_key) or cfg.get(section, {}).get(key) or default_rel
    p = Path(str(val)).expanduser()
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


_CFG, _BASE_DIR = _load_toml_config()

PROJECT_ROOT = _BASE_DIR
CACHE_DIR = _resolve_path("COVERHARNESS_CACHE_DIR", _CFG, "paths", "cache_dir", _BASE_DIR, "cache")
HF_CACHE_DIR = CACHE_DIR / "huggingface"
TORCH_CACHE_DIR = CACHE_DIR / "torch"
TMP_CACHE_DIR = CACHE_DIR / "tmp"
SEPARATOR_MODEL_DIR = CACHE_DIR / "audio_separator"
APPLIO_CONFIG_DIR = CACHE_DIR / "applio_config"

MODELS_DIR = _resolve_path("COVERHARNESS_MODELS_DIR", _CFG, "paths", "models_dir", _BASE_DIR, "models")
WORKSPACE_DIR = _resolve_path("COVERHARNESS_WORKSPACE_DIR", _CFG, "paths", "workspace_dir", _BASE_DIR, "workspace")
OUTPUT_DIR = _resolve_path("COVERHARNESS_OUTPUT_DIR", _CFG, "paths", "output_dir", _BASE_DIR, "output")
ENGINE_DIR = _resolve_path("COVERHARNESS_ENGINE_DIR", _CFG, "paths", "engine_dir", _BASE_DIR, "engine")
BIN_DIR = ENGINE_DIR / "bin"

APPLIO_DIR = _resolve_path("COVERHARNESS_APPLIO_DIR", _CFG, "backends", "applio_dir", _BASE_DIR, "engine/Applio")

_seedvc_raw = (
    os.environ.get("COVERHARNESS_SEEDVC_DIR")
    or os.environ.get("SEED_VC_DIR")
    or _CFG.get("backends", {}).get("seed_vc_dir")
    or ""
)
SEED_VC_DIR = (
    (Path(_seedvc_raw).expanduser().resolve() if Path(_seedvc_raw).is_absolute() else (_BASE_DIR / _seedvc_raw).resolve())
    if _seedvc_raw
    else (ENGINE_DIR / "seed-vc")
)

_campplus_raw = os.environ.get("COVERHARNESS_CAMPPLUS_CKPT") or _CFG.get("backends", {}).get("campplus_ckpt") or ""
CAMPPLUS_CKPT: Optional[Path] = (
    (Path(_campplus_raw).expanduser().resolve() if Path(_campplus_raw).is_absolute() else (_BASE_DIR / _campplus_raw).resolve())
    if _campplus_raw
    else None
)

_ISOLATE_CACHE = str(
    os.environ.get("COVERHARNESS_ISOLATE_CACHE", _CFG.get("runtime", {}).get("isolate_cache", True))
).lower() not in ("0", "false", "no")


def init_environment() -> None:
    """Optionally isolate model/temp caches into CACHE_DIR and prepend portable binaries to PATH."""
    if _ISOLATE_CACHE:
        for d in (
            CACHE_DIR,
            HF_CACHE_DIR,
            TORCH_CACHE_DIR,
            TMP_CACHE_DIR,
            SEPARATOR_MODEL_DIR,
            APPLIO_CONFIG_DIR,
        ):
            d.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
        os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
        os.environ.setdefault("TEMP", str(TMP_CACHE_DIR))
        os.environ.setdefault("TMP", str(TMP_CACHE_DIR))
        os.environ.setdefault("TMPDIR", str(TMP_CACHE_DIR))
        os.environ.setdefault("APPLIO_CONFIG_DIR", str(APPLIO_CONFIG_DIR))
        os.environ.setdefault("APPLIO_ONNX_CACHE_DIR", str(CACHE_DIR / "applio_onnx"))

    cuda_dev = os.environ.get("CUDA_VISIBLE_DEVICES") or str(_CFG.get("runtime", {}).get("cuda_visible_devices", "0"))
    if cuda_dev:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_dev

    extra_paths = [str(p) for p in (BIN_DIR, APPLIO_DIR) if p.is_dir()]
    venv_scripts = Path(sys.executable).resolve().parent
    if venv_scripts.exists():
        extra_paths.insert(0, str(venv_scripts))
    current_path = os.environ.get("PATH", "")
    missing = [p for p in extra_paths if p not in current_path]
    if missing:
        os.environ["PATH"] = os.pathsep.join(missing + [current_path])


def log_banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78, flush=True)


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|“”‘’\'`\r\n\t]+', "_", name).strip(" ._")
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned or "untitled_track"


def is_url(source: str) -> bool:
    return bool(re.match(r"^(https?|ftp)://", source.strip(), re.IGNORECASE))


def resolve_ffmpeg() -> Tuple[str, str]:
    """Locate ffmpeg / ffprobe (explicit config/env -> portable engine/bin -> system PATH)."""
    env_ff = os.environ.get("COVERHARNESS_FFMPEG") or _CFG.get("binaries", {}).get("ffmpeg") or ""
    env_fp = os.environ.get("COVERHARNESS_FFPROBE") or _CFG.get("binaries", {}).get("ffprobe") or ""

    candidates_ffmpeg = [
        Path(env_ff) if env_ff else None,
        BIN_DIR / "ffmpeg.exe",
        APPLIO_DIR / "ffmpeg.exe",
        BIN_DIR / "ffmpeg",
        APPLIO_DIR / "ffmpeg",
    ]
    candidates_ffprobe = [
        Path(env_fp) if env_fp else None,
        BIN_DIR / "ffprobe.exe",
        APPLIO_DIR / "ffprobe.exe",
        BIN_DIR / "ffprobe",
        APPLIO_DIR / "ffprobe",
    ]
    ffmpeg_bin = next((str(p) for p in candidates_ffmpeg if p and p.is_file()), None) or shutil.which("ffmpeg")
    ffprobe_bin = next((str(p) for p in candidates_ffprobe if p and p.is_file()), None) or shutil.which("ffprobe")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg into PATH or set COVERHARNESS_FFMPEG / [binaries].ffmpeg in coverharness.toml."
        )
    return ffmpeg_bin, (ffprobe_bin or ffmpeg_bin)


def get_audio_duration(audio_path: Path, ffprobe_bin: Optional[str] = None) -> Optional[float]:
    if ffprobe_bin:
        try:
            cmd = [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(res.stdout.strip())
        except Exception:
            pass
    try:
        import soundfile as sf

        return float(sf.info(str(audio_path)).duration)
    except Exception:
        return None


def free_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
