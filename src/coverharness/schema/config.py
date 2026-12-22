#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/schema/config.py - 无 import 副作用的 Pydantic v2 分层配置模型

合并优先级：模型默认值 < profile_path < config_path (或 COVERHARNESS_CONFIG / cwd coverharness.toml) < 环境变量。
严禁在模块 import 时创建目录、修改 os.environ 或探测 GPU/FFmpeg。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


class PathsConfig(BaseModel):
    models_dir: Path = Path("models")
    cache_dir: Path = Path("cache")
    workspace_dir: Path = Path("workspace")
    output_dir: Path = Path("output")
    engine_dir: Path = Path("engine")


class BinariesConfig(BaseModel):
    ffmpeg: Optional[str] = None
    ffprobe: Optional[str] = None


class BackendsConfig(BaseModel):
    applio_dir: Path = Path("engine/Applio")
    seed_vc_dir: Path = Path("engine/seed-vc")
    yingmusic_dir: Optional[Path] = None
    soulx_dir: Optional[Path] = None
    qwen_aligner_dir: Optional[Path] = None
    applio_pretrained_dir: Optional[Path] = None
    campplus_ckpt: Optional[Path] = None
    eres2netv2_ckpt: Optional[Path] = None


class RuntimeConfig(BaseModel):
    train_and_separate: str = "local_4060"
    batch_convert: str = "local_4060"
    quick_heal_and_mix: str = "local_4060"
    isolate_cache: bool = True
    cuda_visible_devices: str = "0"
    cuda_memory_fraction: float = 0.85
    proxy_url: Optional[str] = None
    colab_drive_root: str = "/content/drive/MyDrive/CoverHarness"
    ssh_host: Optional[str] = None
    ssh_port: int = 22
    ssh_user: Optional[str] = None
    ssh_key_path: Optional[str] = None
    ssh_remote_dir: str = "/root/coverharness"


class JudgeConfig(BaseModel):
    mode: Literal["subagent_handoff", "api_audio", "noop"] = "subagent_handoff"
    api_model: Optional[str] = None
    api_key_env: str = "GEMINI_API_KEY"


class TrainingConfig(BaseModel):
    clean_primary: str = "refinegan_klm50_44k"
    clean_fallback: str = "hifigan_klm49_48k"
    belt_engine: str = "yingmusic_svc"
    epoch_candidates: List[int] = Field(default_factory=lambda: [150, 200, 250, 300])


class CoverHarnessConfig(BaseModel):
    base_dir: Path = Field(default_factory=Path.cwd)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    binaries: BinariesConfig = Field(default_factory=BinariesConfig)
    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    def _resolve_path(self, path: Path) -> Path:
        p = path.expanduser()
        return p.resolve() if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def hf_cache_dir(self) -> Path:
        return self._resolve_path(self.paths.cache_dir) / "huggingface"

    @property
    def torch_cache_dir(self) -> Path:
        return self._resolve_path(self.paths.cache_dir) / "torch"

    @property
    def tmp_cache_dir(self) -> Path:
        return self._resolve_path(self.paths.cache_dir) / "tmp"

    @property
    def separator_model_dir(self) -> Path:
        return self._resolve_path(self.paths.cache_dir) / "audio_separator"

    @property
    def applio_config_dir(self) -> Path:
        return self._resolve_path(self.paths.cache_dir) / "applio_config"

    @property
    def bin_dir(self) -> Path:
        return self._resolve_path(self.paths.engine_dir) / "bin"


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _read_toml(path: Path) -> Dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _resolve_against_base(raw: Any, base_dir: Path) -> Path:
    p = Path(str(raw)).expanduser()
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def _parse_env_bool(raw: str) -> bool:
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


_ACTIVE_CONFIG: Optional[CoverHarnessConfig] = None


def load_config(
    config_path: Optional[Path] = None,
    profile_path: Optional[Path] = None,
) -> CoverHarnessConfig:
    """
    加载并合并配置：
      profile_path -> config_path (或 COVERHARNESS_CONFIG / cwd coverharness.toml) -> 环境变量覆盖。
    相对路径基于有效配置文件所在目录解析。
    """
    merged: Dict[str, Any] = {}
    profile_file: Optional[Path] = None
    cfg_file: Optional[Path] = None

    if profile_path is not None:
        pf = Path(profile_path).expanduser().resolve()
        if not pf.is_file():
            raise FileNotFoundError(f"Profile 配置文件不存在: {pf}")
        profile_file = pf
        merged = _deep_merge(merged, _read_toml(pf))

    if config_path is not None:
        cf = Path(config_path).expanduser().resolve()
        if not cf.is_file():
            raise FileNotFoundError(f"配置文件不存在: {cf}")
        cfg_file = cf
        merged = _deep_merge(merged, _read_toml(cf))
    else:
        env_cfg = os.environ.get("COVERHARNESS_CONFIG")
        if env_cfg:
            cf = Path(env_cfg).expanduser().resolve()
            if cf.is_file():
                cfg_file = cf
                merged = _deep_merge(merged, _read_toml(cf))
        if cfg_file is None:
            cwd_cfg = Path.cwd() / "coverharness.toml"
            if cwd_cfg.is_file():
                cfg_file = cwd_cfg.resolve()
                merged = _deep_merge(merged, _read_toml(cfg_file))

    if cfg_file is not None:
        base_dir = cfg_file.parent
    elif profile_file is not None:
        base_dir = profile_file.parent
    else:
        base_dir = Path.cwd().resolve()

    paths_sec = dict(merged.get("paths") or {})
    binaries_sec = dict(merged.get("binaries") or {})
    backends_sec = dict(merged.get("backends") or {})
    runtime_sec = dict(merged.get("runtime") or {})

    # 环境变量覆盖（最高优先级）
    path_env_map = {
        "COVERHARNESS_MODELS_DIR": "models_dir",
        "COVERHARNESS_CACHE_DIR": "cache_dir",
        "COVERHARNESS_WORKSPACE_DIR": "workspace_dir",
        "COVERHARNESS_OUTPUT_DIR": "output_dir",
        "COVERHARNESS_ENGINE_DIR": "engine_dir",
    }
    for env_key, field_name in path_env_map.items():
        val = os.environ.get(env_key)
        if val:
            paths_sec[field_name] = val

    backend_env_map = {
        "COVERHARNESS_APPLIO_DIR": "applio_dir",
        "COVERHARNESS_SEEDVC_DIR": "seed_vc_dir",
        "COVERHARNESS_YINGMUSIC_DIR": "yingmusic_dir",
        "COVERHARNESS_SOULX_DIR": "soulx_dir",
        "COVERHARNESS_QWEN_ALIGNER_DIR": "qwen_aligner_dir",
        "COVERHARNESS_APPLIO_PRETRAINED_DIR": "applio_pretrained_dir",
        "COVERHARNESS_CAMPPLUS_CKPT": "campplus_ckpt",
        "COVERHARNESS_ERES2NETV2_CKPT": "eres2netv2_ckpt",
    }
    for env_key, field_name in backend_env_map.items():
        val = os.environ.get(env_key)
        if val:
            backends_sec[field_name] = val
    if not os.environ.get("COVERHARNESS_SEEDVC_DIR") and os.environ.get("SEED_VC_DIR"):
        backends_sec["seed_vc_dir"] = os.environ["SEED_VC_DIR"]

    if os.environ.get("COVERHARNESS_FFMPEG"):
        binaries_sec["ffmpeg"] = os.environ["COVERHARNESS_FFMPEG"]
    if os.environ.get("COVERHARNESS_FFPROBE"):
        binaries_sec["ffprobe"] = os.environ["COVERHARNESS_FFPROBE"]
    if "COVERHARNESS_ISOLATE_CACHE" in os.environ:
        runtime_sec["isolate_cache"] = _parse_env_bool(os.environ["COVERHARNESS_ISOLATE_CACHE"])
    if os.environ.get("COVERHARNESS_PROXY_URL"):
        runtime_sec["proxy_url"] = os.environ["COVERHARNESS_PROXY_URL"]

    # 基于配置文件所在目录解析所有相对路径（含未显式覆盖的默认字段）
    default_paths = {
        "models_dir": "models",
        "cache_dir": "cache",
        "workspace_dir": "workspace",
        "output_dir": "output",
        "engine_dir": "engine",
    }
    for key, default_rel in default_paths.items():
        raw = paths_sec.get(key)
        paths_sec[key] = _resolve_against_base(raw if raw not in (None, "") else default_rel, base_dir)

    default_backends = {
        "applio_dir": "engine/Applio",
        "seed_vc_dir": "engine/seed-vc",
    }
    for key in (
        "applio_dir",
        "seed_vc_dir",
        "yingmusic_dir",
        "soulx_dir",
        "qwen_aligner_dir",
        "applio_pretrained_dir",
        "campplus_ckpt",
        "eres2netv2_ckpt",
    ):
        raw = backends_sec.get(key)
        if raw is not None and str(raw) != "":
            backends_sec[key] = _resolve_against_base(raw, base_dir)
        elif key in default_backends:
            backends_sec[key] = _resolve_against_base(default_backends[key], base_dir)

    merged["base_dir"] = base_dir
    merged["paths"] = paths_sec
    merged["binaries"] = binaries_sec
    merged["backends"] = backends_sec
    merged["runtime"] = runtime_sec

    return CoverHarnessConfig.model_validate(merged)


def get_config() -> CoverHarnessConfig:
    global _ACTIVE_CONFIG
    if _ACTIVE_CONFIG is None:
        _ACTIVE_CONFIG = load_config()
    return _ACTIVE_CONFIG


def set_config(cfg: CoverHarnessConfig) -> None:
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = cfg


def reset_config() -> None:
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = None


def apply_runtime_env(cfg: CoverHarnessConfig) -> None:
    """
    显式应用运行时环境副作用：创建隔离缓存目录、设置缓存/CUDA/代理环境变量并前置可执行目录到 PATH。
    严禁在模块 import 时自动调用。
    """
    if cfg.runtime.isolate_cache:
        cache_dir = cfg._resolve_path(cfg.paths.cache_dir)
        for d in (
            cache_dir,
            cfg.hf_cache_dir,
            cfg.torch_cache_dir,
            cfg.tmp_cache_dir,
            cfg.separator_model_dir,
            cfg.applio_config_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault("HF_HOME", str(cfg.hf_cache_dir))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cfg.hf_cache_dir / "hub"))
        os.environ.setdefault("TORCH_HOME", str(cfg.torch_cache_dir))
        os.environ.setdefault("TEMP", str(cfg.tmp_cache_dir))
        os.environ.setdefault("TMP", str(cfg.tmp_cache_dir))
        os.environ.setdefault("TMPDIR", str(cfg.tmp_cache_dir))
        os.environ.setdefault("APPLIO_CONFIG_DIR", str(cfg.applio_config_dir))
        os.environ.setdefault("APPLIO_ONNX_CACHE_DIR", str(cache_dir / "applio_onnx"))

    cuda_dev = os.environ.get("CUDA_VISIBLE_DEVICES") or str(cfg.runtime.cuda_visible_devices)
    if cuda_dev:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_dev

    if cfg.runtime.proxy_url:
        os.environ.setdefault("HTTP_PROXY", cfg.runtime.proxy_url)
        os.environ.setdefault("HTTPS_PROXY", cfg.runtime.proxy_url)

    applio_dir = cfg._resolve_path(cfg.backends.applio_dir)
    extra_paths = [str(p) for p in (cfg.bin_dir, applio_dir) if p.is_dir()]
    venv_scripts = Path(sys.executable).resolve().parent
    if venv_scripts.exists():
        extra_paths.insert(0, str(venv_scripts))
    current_path = os.environ.get("PATH", "")
    missing = [p for p in extra_paths if p not in current_path]
    if missing:
        os.environ["PATH"] = os.pathsep.join(missing + [current_path])
