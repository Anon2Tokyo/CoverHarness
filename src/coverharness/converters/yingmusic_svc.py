#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/yingmusic_svc.py - YingMusic-SVC 高张力爆发句多 Seed 抽卡插件

- 已微调角色：优先加载 models.belt_yingmusic_ckpt（或顶层字段）进行高张力推理
- 未微调角色且未注入 _infer_fn：自动回退至 seed_vc 双参考模式并标记 fallback_engine="seed_vc"
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..core.cache import ContentAddressableCache
from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS
from ..schema.config import get_config
from ..schema.manifest import CandidateTake, PhraseSegment
from ..utils.audio import audio_artifact_from_file, log_banner, resample_audio

YingInferFn = Callable[[Path, Path, Optional[Path], int, Dict[str, Any]], Path]

TARGET_PIPELINE_SR = 44100


def _scalar_params(raw: Dict[str, Any]) -> Dict[str, float | int | str | bool]:
    out: Dict[str, float | int | str | bool] = {}
    for key, val in raw.items():
        if str(key).startswith("_"):
            continue
        if isinstance(val, (bool, int, float, str)):
            out[str(key)] = val
    return out


def _align_wav_to_sr(wav_path: Path, target_sr: int = TARGET_PIPELINE_SR) -> int:
    import numpy as np
    import soundfile as sf

    info = sf.info(str(wav_path))
    orig_sr = int(info.samplerate)
    if orig_sr == int(target_sr):
        return orig_sr
    y, sr = sf.read(str(wav_path), dtype="float32")
    y_resamp = resample_audio(y, orig_sr=sr, target_sr=int(target_sr))
    sf.write(str(wav_path), np.asarray(y_resamp, dtype=np.float32), int(target_sr), subtype="FLOAT")
    return orig_sr


def _resolve_belt_checkpoint(character_profile: Dict[str, Any]) -> Optional[Path]:
    models_cfg = character_profile.get("models")
    raw = None
    if isinstance(models_cfg, dict):
        raw = models_cfg.get("belt_yingmusic_ckpt")
    if not raw:
        raw = character_profile.get("belt_yingmusic_ckpt")
    if not raw:
        return None
    cand = Path(str(raw)).expanduser()
    if not cand.is_absolute():
        char_dir = character_profile.get("_char_dir")
        if char_dir:
            cand = Path(char_dir) / cand
    return cand.resolve()


def _run_yingmusic_infer(
    input_wav: Path,
    output_wav: Path,
    ckpt_path: Optional[Path],
    pitch: int,
    params: Dict[str, Any],
) -> Path:
    import shutil

    cfg = get_config()
    ym_dir_raw = cfg.backends.yingmusic_dir
    if ym_dir_raw is None:
        raise FileNotFoundError(
            "未配置 [backends].yingmusic_dir，无法执行本地 YingMusic-SVC CLI 推理。"
            "请在 coverharness.toml 中配置 yingmusic_dir 或使用 seed_vc 兜底 / 注入 _infer_fn。"
        )
    ym_dir = cfg._resolve_path(ym_dir_raw)
    infer_script = ym_dir / "my_inference.py"
    if not infer_script.is_file():
        infer_script = ym_dir / "inference.py"
    if not infer_script.is_file():
        raise FileNotFoundError(f"未找到 YingMusic-SVC 推理脚本: {ym_dir / 'my_inference.py'}")

    eff_ckpt = ckpt_path
    if eff_ckpt is None or not eff_ckpt.is_file():
        default_full = ym_dir / "checkpoints" / "YingMusic-SVC-full.pt"
        if default_full.is_file():
            eff_ckpt = default_full
        else:
            raise FileNotFoundError(f"未找到 YingMusic-SVC 权重: {ckpt_path} 或 {default_full}")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if infer_script.name == "my_inference.py":
        target_ref = params.get("target_ref_wav") or params.get("ref_wav")
        if not target_ref or not Path(str(target_ref)).is_file():
            raise FileNotFoundError(f"YingMusic-SVC my_inference.py 需要参考干声 target_ref_wav: {target_ref}")
        expname = f"ch_{output_wav.stem}"
        config_yml = ym_dir / "configs" / "YingMusic-SVC.yml"
        cmd = [
            sys.executable,
            str(infer_script),
            "--source",
            str(Path(input_wav).resolve()),
            "--target",
            str(Path(str(target_ref)).resolve()),
            "--diffusion-steps",
            str(int(params.get("diffusion_steps", 40))),
            "--checkpoint",
            str(eff_ckpt.resolve()),
            "--expname",
            expname,
            "--cuda",
            str(params.get("cuda", "0")),
            "--fp16",
            str(bool(params.get("fp16", True))),
            "--config",
            str(config_yml.resolve()),
        ]
        subprocess.run(cmd, cwd=str(ym_dir), env=os.environ.copy(), check=True)
        out_dir = ym_dir / "outputs" / expname
        produced = sorted(out_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True) if out_dir.is_dir() else []
        if not produced:
            raise RuntimeError(f"YingMusic-SVC 未在 {out_dir} 生成有效输出")
        shutil.copy2(str(produced[0]), str(output_wav))
    else:
        cmd = [
            sys.executable,
            str(infer_script),
            "--source",
            str(Path(input_wav).resolve()),
            "--output",
            str(Path(output_wav).resolve()),
            "--checkpoint",
            str(eff_ckpt.resolve()),
            "--semi-tone-shift",
            str(int(pitch)),
            "--seed",
            str(int(params.get("seed", 42))),
            "--diffusion-steps",
            str(int(params.get("diffusion_steps", 40))),
            "--cfg-rate",
            str(float(params.get("cfg_rate", 0.7))),
        ]
        subprocess.run(cmd, cwd=str(ym_dir), env=os.environ.copy(), check=True)

    if not output_wav.is_file() or output_wav.stat().st_size == 0:
        raise RuntimeError(f"YingMusic-SVC 未生成有效输出: {output_wav}")
    return output_wav


@CONVERTERS.register("yingmusic_svc")
class YingMusicSvcConverter(ConverterPlugin):
    """YingMusic-SVC 高张力/高音爆发引擎（未微调角色自动回退至 seed_vc 双参考模式）。"""

    description = "YingMusic-SVC 高张力爆发句多 Seed 批量抽卡（无微调权重时自动回退至 seed_vc 双参考模式）"

    def _build_seedvc_fallback_cfg(
        self,
        convert_cfg: Dict[str, Any],
        pitch: int,
        base_params: Dict[str, Any],
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        fb_params = dict(base_params)
        fb_params["auto_ref_routing"] = True
        fb_params.setdefault("ref_key", "belt")
        fb_params["dual_ref_mode"] = True
        fb_params["fallback_engine"] = "seed_vc"
        if seed is not None:
            fb_params["seed"] = int(seed)
        return {
            **convert_cfg,
            "engine": "seed_vc",
            "pitch": int(pitch),
            "params": fb_params,
            "section_overrides": convert_cfg.get("section_overrides") or {},
        }

    def convert(
        self,
        ctx: JobContext,
        source_wav: Path,
        output_wav: Path,
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        t0 = time.perf_counter()
        log_banner("Stage 2 [音色转换引擎: yingmusic_svc]")

        pitch = int(convert_cfg.get("pitch", 0))
        raw_params = dict(convert_cfg.get("params") or {})
        infer_fn: Optional[YingInferFn] = convert_cfg.get("_infer_fn") or raw_params.pop("_infer_fn", None)
        base_params = {k: v for k, v in raw_params.items() if k != "_infer_fn"}
        ckpt = _resolve_belt_checkpoint(character_profile)

        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)

        if infer_fn is None and (ckpt is None or not ckpt.is_file()):
            print("[*] [yingmusic_svc] 未检测到微调权重 belt_yingmusic_ckpt，自动回退至 seed_vc 双参考模式")
            fb_cfg = self._build_seedvc_fallback_cfg(convert_cfg, pitch, base_params)
            seed_vc = CONVERTERS.create("seed_vc")
            res = seed_vc.convert(ctx, Path(source_wav), output_wav, character_profile, fb_cfg, sections=sections)
            _align_wav_to_sr(Path(res), target_sr=TARGET_PIPELINE_SR)
            return Path(res)

        runner = infer_fn if infer_fn is not None else _run_yingmusic_infer
        runner(Path(source_wav), output_wav, ckpt, pitch, base_params)
        _align_wav_to_sr(output_wav, target_sr=TARGET_PIPELINE_SR)
        print(f"[✓] yingmusic_svc 完成 -> {output_wav.name} | 耗时: {time.perf_counter() - t0:.2f}s")
        return output_wav

    def convert_phrase_batch(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        seeds: List[int],
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        backend: str = "colab_l4",
        out_dir: Optional[Path] = None,
        _infer_fn: Optional[YingInferFn] = None,
    ) -> List[CandidateTake]:
        """对单句 PhraseSegment 狂抽多个随机 seed，新角色无微调权重时自动回退至 seed_vc 双参考模式。"""
        if not seeds:
            return []

        src_artifact = phrase.guide_slice if phrase.guide_slice is not None else phrase.source_slice
        source_wav = Path(src_artifact.uri)
        source_sha256 = str(src_artifact.sha256)

        target_dir = Path(out_dir) if out_dir is not None else (ctx.job_dir / "candidates" / phrase.phrase_id)
        target_dir.mkdir(parents=True, exist_ok=True)

        raw_params = dict(convert_cfg.get("params") or {})
        infer_fn: Optional[YingInferFn] = _infer_fn or convert_cfg.get("_infer_fn") or raw_params.get("_infer_fn")
        base_params = {k: v for k, v in raw_params.items() if k != "_infer_fn"}
        pitch = int(convert_cfg.get("pitch", 0))
        sub_persona = str(convert_cfg.get("sub_persona") or base_params.get("sub_persona") or "belt")
        if sub_persona not in ("clean", "belt"):
            sub_persona = "belt"

        ckpt = _resolve_belt_checkpoint(character_profile)
        use_fallback = infer_fn is None and (ckpt is None or not ckpt.is_file())
        character_id = str(character_profile.get("character") or ctx.character or "")

        seed_vc_fallback = CONVERTERS.create("seed_vc") if use_fallback else None
        takes: List[CandidateTake] = []

        for raw_seed in seeds:
            seed = int(raw_seed)
            run_params = {**base_params, "seed": seed, "pitch": pitch}
            if use_fallback:
                run_params["fallback_engine"] = "seed_vc"
                run_params["dual_ref_mode"] = True
                run_params["auto_ref_routing"] = True
                run_params.setdefault("ref_key", "belt")

            take_params = _scalar_params(run_params)
            cache_key = ContentAddressableCache.make_key(
                source_sha256=source_sha256,
                engine="yingmusic_svc",
                sub_persona=sub_persona,
                seed=seed,
                params=take_params,
                character_id=character_id,
            )
            take_id = f"{phrase.phrase_id}_yingmusic_svc_s{seed}"
            out_wav = target_dir / f"{take_id}.wav"

            if use_fallback and seed_vc_fallback is not None:
                fb_cfg = self._build_seedvc_fallback_cfg(convert_cfg, pitch, base_params, seed=seed)
                seed_vc_fallback.convert(ctx, source_wav, out_wav, character_profile, fb_cfg, sections=None)
            else:
                runner = infer_fn if infer_fn is not None else _run_yingmusic_infer
                runner(source_wav, out_wav, ckpt, pitch, run_params)

            if not out_wav.is_file() or out_wav.stat().st_size == 0:
                raise RuntimeError(f"yingmusic_svc 推理未生成有效音频: {out_wav}")

            orig_sr = _align_wav_to_sr(out_wav, target_sr=TARGET_PIPELINE_SR)
            if orig_sr != TARGET_PIPELINE_SR:
                take_params["resampled_from_sr"] = orig_sr

            artifact = audio_artifact_from_file(out_wav)
            takes.append(
                CandidateTake(
                    take_id=take_id,
                    cache_key=cache_key,
                    backend=backend,  # type: ignore[arg-type]
                    engine="yingmusic_svc",
                    sub_persona=sub_persona,  # type: ignore[arg-type]
                    seed=seed,
                    params=take_params,
                    artifact=artifact,
                )
            )
        return takes
