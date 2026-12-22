#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/core/trainer.py - Stage 0 全自动角色炼丹编排（纯 Python/numpy + 可注入钩子）

包含：
  1. wash_character_dataset: 自动洗干声底料（剔除过短、静音、削波、高底噪脏切片，统一响度/采样率）
  2. detect_loss_instability: Loss NaN/Inf/超限/暴涨检测
  3. train_clean_model: 轻声/常规版（refinegan_klm50_44k bf16 + 梯度裁剪 -> 炸炉自动回退 hifigan_klm49_48k）
  4. train_belt_model: 高音爆发版（仅筛纯高张力干声微调 YingMusic-SVC，样本不足回退 Seed-VC 双参考）
  5. select_best_epoch: 按 score_audit_card 横评候选 epoch 权重挑选最优 .pth
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..schema.config import TrainingConfig
from ..schema.manifest import AuditScoreCard
from .guardrails import score_audit_card

_AUDIO_SUFFIXES = {".wav", ".flac"}


def _max_consecutive_true(mask) -> int:
    import numpy as np

    if len(mask) == 0 or not np.any(mask):
        return 0
    best = 0
    cur = 0
    for val in mask:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def wash_character_dataset(
    raw_dir: Path,
    out_dir: Path,
    target_sr: int = 44100,
    min_dur_sec: float = 1.5,
    max_peak: float = 0.99,
    max_noise_floor_db: float = -32.0,
    target_rms_db: float = -20.0,
) -> Dict[str, Any]:
    """扫描 raw_dir 下所有 .wav/.flac，剔除脏切片并统一采样率与响度，产出 dataset_manifest.json。"""
    import numpy as np
    import soundfile as sf

    from ..utils.audio import resample_audio

    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    files = sorted(
        p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_SUFFIXES
    ) if raw_path.is_dir() else []

    for src in files:
        try:
            audio, sr = sf.read(str(src), dtype="float32")
        except Exception as exc:
            rejected.append({"file": str(src), "reason": f"read_error:{exc}"})
            continue

        if audio.size == 0 or sr <= 0:
            rejected.append({"file": str(src), "reason": "empty_audio"})
            continue

        mono = audio.mean(axis=1).astype(np.float32) if audio.ndim > 1 else audio.astype(np.float32)
        dur_sec = float(len(mono)) / float(sr)
        if dur_sec < float(min_dur_sec):
            rejected.append({"file": str(src), "reason": f"too_short:{dur_sec:.3f}s<{min_dur_sec:.3f}s"})
            continue

        overall_rms = float(np.sqrt(np.mean(mono ** 2) + 1e-12))
        overall_rms_db = 20.0 * math.log10(max(overall_rms, 1e-9))
        if overall_rms_db < -55.0:
            rejected.append({"file": str(src), "reason": f"silence:{overall_rms_db:.1f}dBFS"})
            continue

        clip_mask = np.abs(mono) >= float(max_peak)
        clip_ratio = float(np.mean(clip_mask))
        max_run = _max_consecutive_true(clip_mask)
        if clip_ratio >= 0.001 or max_run >= 3:
            rejected.append(
                {"file": str(src), "reason": f"clipping:ratio={clip_ratio:.5f},max_run={max_run}"}
            )
            continue

        # 20ms 帧 RMS 的 10% 低分位用于估计底噪/重混响尾噪
        hop = max(1, int(round(sr * 0.02)))
        n_frames = len(mono) // hop
        if n_frames >= 5:
            blocks = mono[: n_frames * hop].reshape(n_frames, hop)
            frame_rms = np.sqrt(np.mean(blocks ** 2, axis=1) + 1e-12)
            noise_floor_rms = float(np.percentile(frame_rms, 10))
            noise_floor_db = 20.0 * math.log10(max(noise_floor_rms, 1e-9))
            if noise_floor_db > float(max_noise_floor_db):
                rejected.append(
                    {"file": str(src), "reason": f"high_noise_floor:{noise_floor_db:.1f}dB>{max_noise_floor_db:.1f}dB"}
                )
                continue
        else:
            noise_floor_db = overall_rms_db

        # 统一采样率至 target_sr (默认 44100Hz)
        out_audio = audio.astype(np.float32)
        if int(sr) != int(target_sr):
            out_audio = resample_audio(out_audio, int(sr), int(target_sr))

        # RMS 响度归一并柔和限峰防削波
        out_mono = out_audio.mean(axis=1) if out_audio.ndim > 1 else out_audio
        cur_rms = float(np.sqrt(np.mean(out_mono ** 2) + 1e-12))
        target_rms_lin = float(10.0 ** (float(target_rms_db) / 20.0))
        if cur_rms > 1e-8:
            out_audio = (out_audio * (target_rms_lin / cur_rms)).astype(np.float32)

        peak = float(np.max(np.abs(out_audio)))
        safe_ceiling = min(0.95, float(max_peak) - 0.02)
        if peak > safe_ceiling and peak > 0.0:
            out_audio = (out_audio * (safe_ceiling / peak)).astype(np.float32)

        dst = out_path / f"{src.stem}.wav"
        sf.write(str(dst), out_audio.astype(np.float32), int(target_sr), subtype="FLOAT")
        kept.append(
            {
                "source_file": str(src),
                "output_file": str(dst),
                "duration_sec": round(dur_sec, 3),
                "sample_rate": int(target_sr),
                "noise_floor_db": round(noise_floor_db, 2),
                "orig_rms_db": round(overall_rms_db, 2),
            }
        )

    manifest_path = out_path / "dataset_manifest.json"
    manifest_payload = {
        "raw_dir": str(raw_path),
        "out_dir": str(out_path),
        "target_sr": int(target_sr),
        "kept_count": len(kept),
        "rejected_count": len(rejected),
        "kept": kept,
        "rejected": rejected,
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "kept": kept,
        "rejected": rejected,
        "manifest_path": str(manifest_path),
    }


def detect_loss_instability(
    loss_history: List[float],
    max_loss: float = 100.0,
    explosion_ratio: float = 10.0,
) -> Tuple[bool, str]:
    """检测训练 Loss 曲线是否存在 NaN/Inf、超过阈值上限或相对前期中位数暴涨。"""
    import numpy as np

    if not loss_history:
        return False, ""

    for idx, raw_val in enumerate(loss_history):
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return True, f"invalid_loss_at_step_{idx}:{raw_val}"
        if not math.isfinite(val):
            return True, f"non_finite_loss_at_step_{idx}:{val}"
        if val > float(max_loss):
            return True, f"loss_exceeded_max_at_step_{idx}:{val:.4f}>{max_loss}"
        if idx >= 2:
            baseline = float(np.median(np.asarray(loss_history[:idx], dtype=np.float64)))
            if baseline > 1e-6 and val > baseline * float(explosion_ratio):
                return (
                    True,
                    f"loss_explosion_at_step_{idx}:{val:.4f}>{baseline * float(explosion_ratio):.4f}",
                )

    return False, ""


def train_clean_model(
    character_id: str,
    dataset_dir: Path,
    output_dir: Path,
    training_cfg: Optional[TrainingConfig] = None,
    _train_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """轻声/常规模型训练：优先 RefineGAN KLM 5.0 (bf16 + grad clip)，Loss 异常自动回退 HiFi-GAN KLM 4.9 (48k)。"""
    cfg = training_cfg if training_cfg is not None else TrainingConfig()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if _train_fn is None:
        raise RuntimeError(
            "train_clean_model requires an active GPU trainer backend or injected _train_fn callable."
        )

    attempts: List[Dict[str, Any]] = []
    primary_spec: Dict[str, Any] = {
        "character_id": character_id,
        "dataset_dir": str(Path(dataset_dir)),
        "output_dir": str(out_path),
        "variant": cfg.clean_primary,
        "precision": "bf16",
        "grad_clip": 1.0,
        "sample_rate": 44100,
        "epoch_candidates": list(cfg.epoch_candidates),
    }

    primary_res = dict(_train_fn(primary_spec) or {})
    loss_hist = list(primary_res.get("loss_history") or [])
    unstable, reason = detect_loss_instability(loss_hist)
    if not unstable and primary_res.get("unstable") is True:
        unstable = True
        reason = str(primary_res.get("reason") or "reported_unstable")
    if not unstable and str(primary_res.get("status", "")).lower() == "failed":
        unstable = True
        reason = str(primary_res.get("reason") or "primary_run_failed")

    attempts.append({"spec": primary_spec, "result": primary_res, "unstable": unstable, "reason": reason})

    if not unstable:
        return {
            "character_id": character_id,
            "selected_variant": cfg.clean_primary,
            "fallback_triggered": False,
            "fallback_reason": "",
            "checkpoint_path": str(primary_res["checkpoint_path"]) if primary_res.get("checkpoint_path") else None,
            "sample_rate": int(primary_res.get("sample_rate", 44100)),
            "precision": "bf16",
            "attempts": attempts,
        }

    fallback_spec: Dict[str, Any] = {
        "character_id": character_id,
        "dataset_dir": str(Path(dataset_dir)),
        "output_dir": str(out_path),
        "variant": cfg.clean_fallback,
        "precision": "fp16",
        "grad_clip": 1.0,
        "sample_rate": 48000,
        "epoch_candidates": list(cfg.epoch_candidates),
    }
    fallback_res = dict(_train_fn(fallback_spec) or {})
    fb_unstable, fb_reason = detect_loss_instability(list(fallback_res.get("loss_history") or []))
    attempts.append({"spec": fallback_spec, "result": fallback_res, "unstable": fb_unstable, "reason": fb_reason})

    return {
        "character_id": character_id,
        "selected_variant": cfg.clean_fallback,
        "fallback_triggered": True,
        "fallback_reason": reason,
        "checkpoint_path": str(fallback_res["checkpoint_path"]) if fallback_res.get("checkpoint_path") else None,
        "sample_rate": int(fallback_res.get("sample_rate", 48000)),
        "precision": "fp16",
        "attempts": attempts,
    }


def train_belt_model(
    character_id: str,
    dataset_dir: Path,
    output_dir: Path,
    min_tension_clips: int = 1,
    h1_h2_max_db: float = 2.0,
    min_rms_db: float = -24.0,
    _train_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """高音爆发模型微调：严格仅筛选高张力干声（严禁轻声混训）；样本不足自动回退 Seed-VC 双参考。"""
    import numpy as np
    import soundfile as sf

    from ..analyzers.features import analyze_vocal_effort
    from ..utils.f0 import extract_f0_contour

    ds_path = Path(dataset_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    selected_clips: List[Dict[str, Any]] = []
    rejected_low_tension: List[Dict[str, Any]] = []

    files = sorted(
        p for p in ds_path.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_SUFFIXES
    ) if ds_path.is_dir() else []

    for clip in files:
        try:
            audio, sr = sf.read(str(clip), dtype="float32")
        except Exception as exc:
            rejected_low_tension.append({"file": str(clip), "reason": f"read_error:{exc}"})
            continue
        if audio.size == 0 or sr <= 0:
            rejected_low_tension.append({"file": str(clip), "reason": "empty_audio"})
            continue

        mono = audio.mean(axis=1).astype(np.float32) if audio.ndim > 1 else audio.astype(np.float32)
        rms = float(np.sqrt(np.mean(mono ** 2) + 1e-12))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))

        f0_hz, conf, _backend = extract_f0_contour(mono, sr=sr, hop_length=512, target_sr=22050)
        voiced = conf > 0.5
        effort = analyze_vocal_effort(mono, sr=sr, f0_hz=f0_hz, voiced_mask=voiced)
        h1_h2_db = effort.get("h1_h2_db")
        active_rms_db = float(effort.get("active_rms_db", rms_db)) if effort.get("measured") else rms_db

        if active_rms_db < float(min_rms_db):
            rejected_low_tension.append(
                {
                    "file": str(clip),
                    "reason": f"low_rms:{active_rms_db:.2f}dB<{min_rms_db:.2f}dB",
                    "active_rms_db": round(active_rms_db, 2),
                    "h1_h2_db": h1_h2_db,
                }
            )
            continue

        if h1_h2_db is None or float(h1_h2_db) > float(h1_h2_max_db):
            rejected_low_tension.append(
                {
                    "file": str(clip),
                    "reason": f"soft_h1_h2:{h1_h2_db}>{h1_h2_max_db:.2f}dB",
                    "active_rms_db": round(active_rms_db, 2),
                    "h1_h2_db": h1_h2_db,
                }
            )
            continue

        selected_clips.append(
            {
                "file": str(clip),
                "active_rms_db": round(active_rms_db, 2),
                "h1_h2_db": round(float(h1_h2_db), 2),
            }
        )

    if len(selected_clips) < int(min_tension_clips):
        return {
            "status": "fallback_seedvc_dual_ref",
            "character_id": character_id,
            "selected_clips": selected_clips,
            "rejected_low_tension": rejected_low_tension,
            "checkpoint_path": None,
        }

    if _train_fn is None:
        raise RuntimeError(
            "train_belt_model requires an active GPU trainer backend or injected _train_fn callable."
        )

    belt_spec: Dict[str, Any] = {
        "character_id": character_id,
        "dataset_dir": str(ds_path),
        "output_dir": str(out_path),
        "engine": "yingmusic_svc",
        "sub_persona": "belt",
        "selected_clips": [c["file"] for c in selected_clips],
    }
    res = dict(_train_fn(belt_spec) or {})
    return {
        "status": str(res.get("status", "completed")),
        "character_id": character_id,
        "engine": "yingmusic_svc",
        "selected_clips": selected_clips,
        "rejected_low_tension": rejected_low_tension,
        "checkpoint_path": str(res["checkpoint_path"]) if res.get("checkpoint_path") else None,
        "train_result": res,
    }


def select_best_epoch(
    checkpoints: Dict[int, Path],
    test_wav: Path,
    character_profile: Dict[str, Any],
    _eval_fn: Optional[Callable[[Path, Path, Dict[str, Any]], AuditScoreCard]] = None,
) -> Dict[str, Any]:
    """横评候选 epoch 权重，按 score_audit_card 综合声纹/粗糙度/音分选出最优 epoch 与权重路径。"""
    if not checkpoints:
        raise ValueError("checkpoints mapping must not be empty")
    if _eval_fn is None:
        raise RuntimeError("select_best_epoch requires an evaluator callable (_eval_fn).")

    leaderboard: List[Dict[str, Any]] = []
    for epoch, ckpt in sorted(checkpoints.items(), key=lambda kv: int(kv[0])):
        ckpt_path = Path(ckpt)
        raw_card = _eval_fn(ckpt_path, Path(test_wav), character_profile)
        card = raw_card if isinstance(raw_card, AuditScoreCard) else AuditScoreCard.model_validate(raw_card)
        score = score_audit_card(card)
        leaderboard.append(
            {
                "epoch": int(epoch),
                "checkpoint": str(ckpt_path),
                "score": float(score),
                "passed": bool(card.passed),
                "speaker_similarity": float(card.speaker_similarity),
                "roughness_bad_spans": int(card.roughness_bad_spans),
                "f0_rmse_cents": float(card.f0_rmse_cents),
                "audit_card": card.model_dump(),
            }
        )

    leaderboard.sort(
        key=lambda row: (
            row["score"],
            1 if row["passed"] else 0,
            row["speaker_similarity"],
            -row["roughness_bad_spans"],
            -row["f0_rmse_cents"],
        ),
        reverse=True,
    )
    best = leaderboard[0]
    return {
        "best_epoch": int(best["epoch"]),
        "best_checkpoint": best["checkpoint"],
        "best_score": float(best["score"]),
        "leaderboard": leaderboard,
    }


def build_colab_a100_trainer_fn(
    colab_script_path: Path,
    *,
    session_prefix: str = "ch_train",
    drive_root: str = "/content/drive/MyDrive/CoverHarness",
    proxy_url: Optional[str] = None,
    _worker: Optional[Any] = None,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """
    构造面向 Colab A100 的 Stage 0 真实训练回调（通过 ColabA100WorkerBackend 执行，
    跑完在 finally 中强制 colab stop 绝不挂机烧 CCU）。
    """
    from ..runtime.colab_worker import ColabA100WorkerBackend

    worker = _worker if _worker is not None else ColabA100WorkerBackend(proxy_url=proxy_url, drive_root=drive_root)
    script = Path(colab_script_path)

    def _run(spec: Dict[str, Any]) -> Dict[str, Any]:
        char_id = str(spec.get("character_id", "char"))
        variant = str(spec.get("variant") or spec.get("engine") or "clean")
        session_name = f"{session_prefix}_{char_id}_{variant}"[:40]
        res = worker.submit(
            {
                "session": session_name,
                "gpu_type": "A100",
                "mount_drive": True,
                "exec_file": str(script),
                "timeout": 0,
                "fallback_to_local": False,
                "env": {
                    "CH_TRAIN_SPEC_JSON": json.dumps(spec, ensure_ascii=False),
                    "CH_DRIVE_ROOT": drive_root,
                },
            }
        )
        stdout = str(res.get("stdout") or "")
        # 解析远端脚本末尾打印的 JSON 结果行（前缀 CH_TRAIN_RESULT:）
        for line in reversed(stdout.splitlines()):
            if line.startswith("CH_TRAIN_RESULT:"):
                payload = json.loads(line[len("CH_TRAIN_RESULT:") :].strip())
                if isinstance(payload, dict):
                    return payload
        return {
            "status": "completed" if res.get("ok") else "failed",
            "loss_history": [],
            "stdout": stdout,
            "sample_rate": int(spec.get("sample_rate", 48000)),
        }

    return _run


def build_epoch_evaluator(
    *,
    config: Optional[Any] = None,
    pitch: int = 0,
    f0_method: str = "rmvpe",
    index_path: Optional[Path] = None,
) -> Callable[[Path, Path, Dict[str, Any]], AuditScoreCard]:
    """
    构造真实 Epoch 盲评回调：对每个候选 .pth 用 rvc_applio 转换测试音频，
    再跑 6 项硬排雷门禁（声纹 ERes2NetV2 + 音准 cents + 局部粗糙度 + 齿音/底噪）返回 AuditScoreCard。
    """
    from ..auditors import aggregate_six_gate_scorecard
    from ..interfaces import JobContext
    from ..registry import AUDITORS, CONVERTERS
    from ..schema.config import get_config
    from ..utils.audio import resolve_ffmpeg

    cfg = config if config is not None else get_config()
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg(cfg)

    def _eval(ckpt_path: Path, test_wav: Path, character_profile: Dict[str, Any]) -> AuditScoreCard:
        eval_dir = ckpt_path.parent / f"_epoch_eval_{ckpt_path.stem}"
        eval_dir.mkdir(parents=True, exist_ok=True)
        out_wav = eval_dir / f"{ckpt_path.stem}_eval.wav"
        ctx = JobContext(
            job_dir=eval_dir,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            character=str(character_profile.get("character", "")),
            song_title=ckpt_path.stem,
            metadata={},
            config=cfg,
        )
        prof_override = dict(character_profile)
        models_ov = dict(prof_override.get("models") or {})
        models_ov["clean_primary_pth"] = str(ckpt_path)
        if index_path is not None and Path(index_path).is_file():
            models_ov["clean_index"] = str(index_path)
            prof_override["index_file"] = str(index_path)
        prof_override["models"] = models_ov
        prof_override["model_file"] = str(ckpt_path)

        converter = CONVERTERS.create("rvc_applio")
        converter.convert(
            ctx,
            source_wav=Path(test_wav),
            output_wav=out_wav,
            character_profile=prof_override,
            convert_cfg={
                "engine": "rvc_applio",
                "pitch": int(pitch),
                "params": {
                    "f0_method": f0_method,
                    "index_rate": 0.65 if (index_path and Path(index_path).is_file()) else 0.0,
                    "protect": 0.35,
                    "volume_envelope": 0.25,
                },
            },
        )
        reports: Dict[str, Dict[str, Any]] = {}
        for aud_name in (
            "pitch_f0_auditor",
            "speaker_similarity_auditor",
            "vocal_roughness_auditor",
            "vocal_artifact_auditor",
        ):
            if AUDITORS.has(aud_name):
                reports[aud_name] = AUDITORS.create(aud_name).audit(
                    ctx,
                    {
                        "source_wav": Path(test_wav),
                        "converted_wav": out_wav,
                        "character_profile": prof_override,
                        "pitch": int(pitch),
                        "engine": "rvc_applio",
                        "convert_cfg": {"engine": "rvc_applio", "params": {}},
                    },
                )
        return aggregate_six_gate_scorecard(reports)

    return _eval
