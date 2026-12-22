#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/converters/phrase_router.py - 语种/张力/音高智能路由与 Stage 2 源声直通预处理

核心规则：
- 日语（lang == "ja"）无条件硬跳过 SoulX-Singer，保住高频空气感与日语咬字。
- 仅中/英/粤语跨性别翻唱且声纹相似度 < 0.75 时才按需触发 SoulX 洗白。
- 燃曲/摇滚日语高音同时规划 yingmusic_svc 与 seed_vc 双模型同池竞选。
- 反差曲主歌走 rvc_applio (clean, fcpe, hop_length=64)，副歌走 yingmusic_svc (belt)。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..interfaces import ConverterPlugin, JobContext
from ..registry import CONVERTERS
from ..schema.manifest import LanguageCode, PhraseSegment
from ..utils.audio import log_banner, resample_audio

logger = logging.getLogger(__name__)

TARGET_PIPELINE_SR = 44100


def _normalize_lang(lang: LanguageCode | str) -> str:
    if isinstance(lang, LanguageCode):
        return lang.value
    return str(lang).strip().lower()


def should_run_soulx_rescue(
    lang: LanguageCode | str,
    speaker_similarity: Optional[float],
    is_cross_gender: bool = True,
) -> bool:
    """判定是否对当前乐句按需调用 SoulX-Singer 洗白（日语硬跳过，无条件返回 False）。"""
    lang_val = _normalize_lang(lang)
    if lang_val == LanguageCode.JA.value:
        return False
    if lang_val not in (LanguageCode.ZH.value, LanguageCode.EN.value, LanguageCode.YUE.value):
        return False
    if is_cross_gender is not True:
        return False
    if speaker_similarity is None:
        return False
    return float(speaker_similarity) < 0.75


def plan_phrase_conversion(
    phrase: PhraseSegment,
    song_style: str = "contrast",
    character_profile: Optional[Dict[str, Any]] = None,
    high_pitch_hz_threshold: float = 420.0,
) -> List[Dict[str, Any]]:
    """按曲风、语种、段落角色与 F0 高音分位规划单句换声引擎与参数。"""
    lang_val = _normalize_lang(phrase.lang)
    style = str(song_style).strip().lower()
    f0_p95 = float(phrase.f0_p95_hz)
    threshold = float(high_pitch_hz_threshold)
    is_high = f0_p95 >= threshold

    char_tag = ""
    if isinstance(character_profile, dict) and character_profile.get("character"):
        char_tag = str(character_profile["character"])

    if style == "rock_high_energy":
        if lang_val == LanguageCode.JA.value and is_high:
            return [
                {
                    "engine": "yingmusic_svc",
                    "sub_persona": "belt",
                    "params": {
                        "lang": lang_val,
                        "song_style": style,
                        "dual_model_pool": True,
                    },
                },
                {
                    "engine": "seed_vc",
                    "sub_persona": "belt",
                    "params": {
                        "lang": lang_val,
                        "song_style": style,
                        "ref_key": "belt",
                        "auto_ref_routing": False,
                        "dual_model_pool": True,
                    },
                },
            ]
        return [
            {
                "engine": "yingmusic_svc",
                "sub_persona": "belt",
                "params": {"lang": lang_val, "song_style": style},
            }
        ]

    # 默认反差曲（contrast）策略
    if phrase.section_role == "sparse_verse":
        return [
            {
                "engine": "rvc_applio",
                "sub_persona": "clean",
                "params": {
                    "f0_method": "fcpe",
                    "hop_length": 64,
                    "vocoder_variant": "refinegan_klm50_44k",
                    "lang": lang_val,
                    "song_style": style,
                    **({"character": char_tag} if char_tag else {}),
                },
            }
        ]

    if phrase.section_role == "dense_chorus" or is_high:
        return [
            {
                "engine": "yingmusic_svc",
                "sub_persona": "belt",
                "params": {
                    "lang": lang_val,
                    "song_style": style,
                    **({"character": char_tag} if char_tag else {}),
                },
            }
        ]

    # pre_chorus / bridge：按 f0_p95_hz 在高音阈值 85% 处柔和分流 clean / belt
    if f0_p95 >= threshold * 0.85:
        return [
            {
                "engine": "yingmusic_svc",
                "sub_persona": "belt",
                "params": {"lang": lang_val, "song_style": style},
            }
        ]
    return [
        {
            "engine": "rvc_applio",
            "sub_persona": "clean",
            "params": {
                "f0_method": "fcpe",
                "hop_length": 64,
                "vocoder_variant": "refinegan_klm50_44k",
                "lang": lang_val,
                "song_style": style,
            },
        }
    ]


def _extract_consonant_envelope(y: Any, sr: int, cutoff_hz: float = 6000.0, hop_ms: float = 10.0):
    """提取 6kHz+ 清辅音瞬态包络（用于后处理保留清晰度与空气感）。"""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    mono = y.mean(axis=1).astype(np.float32) if y.ndim > 1 else np.asarray(y, dtype=np.float32)
    nyquist = 0.5 * float(sr)
    eff_cutoff = min(float(cutoff_hz), nyquist * 0.9)
    hop = max(1, int(round(sr * (hop_ms / 1000.0))))

    if len(mono) == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), hop, eff_cutoff

    if eff_cutoff > 50.0 and len(mono) > 32:
        sos = butter(4, eff_cutoff / nyquist, btype="high", output="sos")
        padlen = min(len(mono) - 1, 3 * (2 * len(sos) + 1))
        if padlen > 0 and len(mono) > padlen:
            high_band = sosfiltfilt(sos, mono.astype(np.float64), padlen=padlen).astype(np.float32)
        else:
            high_band = mono
    else:
        high_band = mono

    n_frames = max(1, len(high_band) // hop)
    padded_len = n_frames * hop
    if len(high_band) < padded_len:
        high_band = np.pad(high_band, (0, padded_len - len(high_band)))
    frames = high_band[:padded_len].reshape(n_frames, hop)
    envelope = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12).astype(np.float32)
    times_sec = ((np.arange(n_frames, dtype=np.float32) + 0.5) * (hop / float(sr))).astype(np.float32)
    return envelope, times_sec, hop, eff_cutoff


def _apply_parselmouth_formant(y: Any, sr: int, ratio: float) -> Any:
    """延迟导入 Parselmouth 执行轻度共振峰补偿（支持 1D/2D float32）。"""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call

    arr = np.asarray(y, dtype=np.float32)

    def _shift_mono(sig: Any) -> Any:
        snd = parselmouth.Sound(sig.astype(np.float64), sampling_frequency=float(sr))
        shifted = call(snd, "Change gender", 75.0, 600.0, float(ratio), 0.0, 1.0, 1.0)
        vals = np.asarray(shifted.values[0], dtype=np.float32)
        if len(vals) < len(sig):
            vals = np.pad(vals, (0, len(sig) - len(vals)))
        return vals[: len(sig)]

    if arr.ndim == 1:
        return _shift_mono(arr)
    return np.stack([_shift_mono(arr[:, ch]) for ch in range(arr.shape[1])], axis=1).astype(np.float32)


def _make_local_soulx_svc_runner(soulx_dir: Path, model_svc: Path) -> Callable[[Path, Path, str], Path]:
    """构建本地 SoulX-Singer-SVC CLI 救火回调（按需提取 F0 并调用 cli.inference_svc）。"""
    import os
    import shutil
    import subprocess
    import sys

    def _runner(in_wav: Path, out_wav: Path, _lang: str) -> Path:
        import numpy as np
        import soundfile as sf
        from ..utils.f0 import extract_f0_contour

        work_dir = out_wav.parent / f"_soulx_{out_wav.stem}"
        work_dir.mkdir(parents=True, exist_ok=True)
        y, sr = sf.read(str(in_wav), dtype="float32")
        mono = y.mean(axis=1) if y.ndim > 1 else y
        f0_hz, _conf, _ = extract_f0_contour(mono, sr=int(sr), hop_length=256, target_sr=24000)
        f0_path = work_dir / "target_f0.npy"
        np.save(str(f0_path), np.asarray(f0_hz, dtype=np.float32))

        prompt_wav = soulx_dir / "example" / "audio" / "zh_prompt.mp3"
        prompt_f0 = soulx_dir / "example" / "audio" / "zh_prompt_f0.npy"
        if not prompt_wav.is_file() or not prompt_f0.is_file():
            prompt_wav = in_wav
            prompt_f0 = f0_path

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{soulx_dir}{os.pathsep}{env.get('PYTHONPATH', '')}"
        cmd = [
            sys.executable,
            "-m",
            "cli.inference_svc",
            "--device",
            "cuda",
            "--model_path",
            str(model_svc),
            "--config",
            str(soulx_dir / "soulxsinger" / "config" / "soulxsinger.yaml"),
            "--prompt_wav_path",
            str(prompt_wav),
            "--target_wav_path",
            str(in_wav),
            "--prompt_f0_path",
            str(prompt_f0),
            "--target_f0_path",
            str(f0_path),
            "--save_dir",
            str(work_dir),
            "--auto_shift",
            "--fp16",
        ]
        subprocess.run(cmd, cwd=str(soulx_dir), env=env, check=True)
        gen = work_dir / "generated.wav"
        if not gen.is_file():
            raise RuntimeError(f"SoulX-Singer-SVC 未生成 {gen}")
        shutil.copy2(str(gen), str(out_wav))
        return out_wav

    return _runner


def preprocess_source_phrase(
    input_wav: Path,
    output_wav: Path,
    lang: LanguageCode | str = LanguageCode.ZH,
    use_soulx: bool = False,
    formant_shift_ratio: float = 1.0,
    hpf_hz: float = 80.0,
    _parselmouth_fn: Optional[Callable[..., Any]] = None,
    _soulx_fn: Optional[Callable[..., Path]] = None,
) -> Dict[str, Any]:
    """
    Stage 2 源声预处理（默认 44.1kHz float32 直通）：
      1. 轻度高通滤波去除浑浊低频（scipy.signal.butter + sosfiltfilt）；
      2. 可选 lazy Parselmouth（或 _parselmouth_fn）共振峰补偿；
      3. 提取并落盘 6kHz+ 清辅音瞬态包络 sidecar (.npz)；
      4. 当 use_soulx=True 且 lang != JA 时按需调用 _soulx_fn 并升频对齐至 44.1kHz；
         当 lang == JA 时强制跳过 SoulX 并标记 soulx_skipped_ja=True。
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    lang_val = _normalize_lang(lang)
    in_path = Path(input_wav)
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    y, orig_sr = sf.read(str(in_path), dtype="float32")
    if orig_sr != TARGET_PIPELINE_SR:
        y = resample_audio(y, orig_sr=orig_sr, target_sr=TARGET_PIPELINE_SR)
    sr = TARGET_PIPELINE_SR

    # 1. 轻度高通滤波
    y_proc = np.asarray(y, dtype=np.float32)
    eff_hpf = float(hpf_hz)
    if eff_hpf > 0.0 and eff_hpf < sr * 0.45 and y_proc.shape[0] > 32:
        sos = butter(2, eff_hpf / (0.5 * float(sr)), btype="high", output="sos")
        padlen = min(y_proc.shape[0] - 1, 3 * (2 * len(sos) + 1))
        if padlen > 0 and y_proc.shape[0] > padlen:
            y_proc = sosfiltfilt(sos, y_proc.astype(np.float64), axis=0, padlen=padlen).astype(np.float32)

    # 2. 提取 6kHz+ 清辅音瞬态包络并保存 sidecar .npz
    env, times_sec, hop, eff_cutoff = _extract_consonant_envelope(y_proc, sr=sr, cutoff_hz=6000.0)
    sidecar_path = out_path.with_suffix(".consonant_env.npz")
    np.savez_compressed(
        str(sidecar_path),
        envelope=env,
        times_sec=times_sec,
        sr=np.int32(sr),
        hop_samples=np.int32(hop),
        cutoff_hz=np.float32(eff_cutoff),
    )

    # 3. 可选共振峰补偿
    formant_applied = False
    ratio = float(formant_shift_ratio)
    if _parselmouth_fn is not None:
        pm_res = _parselmouth_fn(y_proc, sr, ratio)
        if isinstance(pm_res, tuple) and len(pm_res) == 2:
            pm_y, pm_sr = pm_res
            y_proc = resample_audio(np.asarray(pm_y, dtype=np.float32), orig_sr=int(pm_sr), target_sr=sr)
        else:
            y_proc = np.asarray(pm_res, dtype=np.float32)
        formant_applied = True
    elif abs(ratio - 1.0) > 1e-4:
        try:
            y_proc = _apply_parselmouth_formant(y_proc, sr=sr, ratio=ratio)
            formant_applied = True
        except ImportError:
            logger.warning("未安装 parselmouth，跳过共振峰补偿（ratio=%.3f），保持 44.1kHz 干声直通", ratio)

    sf.write(str(out_path), y_proc.astype(np.float32), sr, subtype="FLOAT")

    # 4. 按需 SoulX-Singer 洗白（日语硬跳过）
    soulx_skipped_ja = False
    soulx_applied = False
    if use_soulx:
        if lang_val == LanguageCode.JA.value:
            soulx_skipped_ja = True
        else:
            if _soulx_fn is None:
                from ..schema.config import get_config

                cfg = get_config()
                soulx_dir = cfg._resolve_path(cfg.backends.soulx_dir) if cfg.backends.soulx_dir else None
                model_svc = (soulx_dir / "pretrained_models" / "SoulX-Singer" / "model-svc.pt") if soulx_dir else None
                if soulx_dir is None or model_svc is None or not model_svc.is_file():
                    raise FileNotFoundError(
                        "未检测到本地 SoulX-Singer 权重或 [backends].soulx_dir，且未注入 _soulx_fn。"
                        "请配置 SoulX-Singer 或仅对需要救火的句子注入执行回调。"
                    )
                _soulx_fn = _make_local_soulx_svc_runner(soulx_dir, model_svc)
            soulx_tmp = out_path.with_suffix(".soulx_tmp.wav")
            res = _soulx_fn(out_path, soulx_tmp, lang_val)
            res_path = Path(res) if res is not None else soulx_tmp
            if not res_path.is_file() or res_path.stat().st_size == 0:
                raise RuntimeError(f"SoulX-Singer 未生成有效音频: {res_path}")
            sy, s_sr = sf.read(str(res_path), dtype="float32")
            if int(s_sr) != sr:
                sy = resample_audio(sy, orig_sr=int(s_sr), target_sr=sr)
            sf.write(str(out_path), np.asarray(sy, dtype=np.float32), sr, subtype="FLOAT")
            if soulx_tmp.is_file() and soulx_tmp != out_path:
                soulx_tmp.unlink(missing_ok=True)
            soulx_applied = True

    return {
        "output_wav": out_path,
        "sample_rate": sr,
        "lang": lang_val,
        "hpf_hz": eff_hpf,
        "formant_shift_ratio": ratio,
        "formant_applied": formant_applied,
        "consonant_env_path": sidecar_path,
        "consonant_env_frames": int(len(env)),
        "soulx_requested": bool(use_soulx),
        "soulx_applied": soulx_applied,
        "soulx_skipped_ja": soulx_skipped_ja,
    }


@CONVERTERS.register("phrase_router")
class PhraseRouterConverter(ConverterPlugin):
    """按语种/张力/音高智能路由转换插件（日语硬跳过 SoulX、燃曲双模型竞选、反差曲双引擎）。"""

    description = "语种/张力智能路由（日语禁 SoulX、日语高音燃曲双模型竞选、反差曲主歌 Applio / 副歌 YingMusic-SVC）"

    def convert(
        self,
        ctx: JobContext,
        source_wav: Path,
        output_wav: Path,
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        log_banner("Stage 2 [音色转换引擎: phrase_router]")
        params = dict(convert_cfg.get("params") or {})
        song_style = str(params.get("song_style", "contrast"))
        pitch = int(convert_cfg.get("pitch", 0))
        phrase_obj = params.get("phrase")

        if isinstance(phrase_obj, PhraseSegment):
            plans = plan_phrase_conversion(
                phrase=phrase_obj,
                song_style=song_style,
                character_profile=character_profile,
                high_pitch_hz_threshold=float(params.get("high_pitch_hz_threshold", 420.0)),
            )
            primary = plans[0]
            eng_name = str(primary["engine"])
            sub_params = {**params, **dict(primary.get("params") or {})}
            sub_params.pop("phrase", None)
            sub_cfg = {
                **convert_cfg,
                "engine": eng_name,
                "sub_persona": primary["sub_persona"],
                "pitch": pitch,
                "params": sub_params,
            }
            return CONVERTERS.create(eng_name).convert(
                ctx, source_wav, output_wav, character_profile, sub_cfg, sections=None
            )

        if sections:
            section_engines: Dict[str, Dict[str, Any]] = {}
            for sec in sections:
                st = str(sec.get("type", "dense"))
                if st in section_engines:
                    continue
                if st in ("sparse", "sparse_verse"):
                    section_engines[st] = {
                        "engine": "rvc_applio",
                        "pitch": pitch,
                        "params": {"f0_method": "fcpe", "hop_length": 64, "vocoder_variant": "refinegan_klm50_44k"},
                    }
                else:
                    section_engines[st] = {
                        "engine": "yingmusic_svc",
                        "pitch": pitch,
                        "params": dict(params),
                    }
            hybrid_cfg = {
                **convert_cfg,
                "engine": "hybrid_router",
                "params": {
                    "default_engine": "yingmusic_svc" if song_style == "rock_high_energy" else "rvc_applio",
                    "default_params": dict(params),
                    "section_engines": section_engines,
                },
            }
            return CONVERTERS.create("hybrid_router").convert(
                ctx, source_wav, output_wav, character_profile, hybrid_cfg, sections=sections
            )

        default_eng = "yingmusic_svc" if song_style == "rock_high_energy" else "rvc_applio"
        sub_params = dict(params)
        if default_eng == "rvc_applio":
            sub_params.setdefault("f0_method", "fcpe")
            sub_params.setdefault("hop_length", 64)
        sub_cfg = {**convert_cfg, "engine": default_eng, "pitch": pitch, "params": sub_params}
        return CONVERTERS.create(default_eng).convert(
            ctx, source_wav, output_wav, character_profile, sub_cfg, sections=None
        )
