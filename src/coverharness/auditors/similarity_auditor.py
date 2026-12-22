#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/similarity_auditor.py - ERes2NetV2 (首选) / CAMPPlus (回退) 声纹相似度审计插件

支持：
  - backend="auto" / "eres2netv2": 优先尝试 lazy 加载 ERes2NetV2，缺失依赖或权重时无缝回退 CAMPPlus
  - backend="campplus": 强制使用 CAMPPlus
  - _embed_fn Mock 注入（embedding_backend="mock_injected"）
  - PostDspSpeakerSimilarityAuditor 混音链前后声纹漂移检测
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from ..analyzers.acoustic_profiler import _to_mono
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS
from ..schema.character import resolve_seedvc_ref
from ..schema.config import get_config

_CAMPPLUS_CLS = None


def _load_campplus_cls(seed_vc_dir: Path):
    """安全加载 Seed-VC 的 CAMPPlus 类。

    说明：Seed-VC 的 `modules/` 目录通常不含 `__init__.py`（namespace package），
    一旦同进程其他依赖（如 audio_separator / demucs）在 `sys.path` 上暴露了常规文件 `modules.py`，
    Python 的常规 import 优先级会永远优先加载 `modules.py` 导致 `No module named 'modules.campplus'`。
    因此通过 `importlib.util.spec_from_file_location` 直接按绝对路径加载 `layers.py` 与 `DTDNN.py`，
    并在导入期间临时隔离 `sys.modules['modules*']`、结束后无损恢复。
    """
    global _CAMPPLUS_CLS
    if _CAMPPLUS_CLS is not None:
        return _CAMPPLUS_CLS

    import importlib.util
    import types

    camp_dir = seed_vc_dir / "modules" / "campplus"
    layers_py = camp_dir / "layers.py"
    dtdnn_py = camp_dir / "DTDNN.py"
    if not dtdnn_py.is_file():
        raise FileNotFoundError(f"CAMPPlus DTDNN.py not found under: {camp_dir}")

    stashed: Dict[str, Any] = {}
    for k in list(sys.modules.keys()):
        if k == "modules" or k.startswith("modules."):
            stashed[k] = sys.modules.pop(k)

    try:
        pkg_modules = types.ModuleType("modules")
        pkg_modules.__path__ = [str(seed_vc_dir / "modules")]
        pkg_camp = types.ModuleType("modules.campplus")
        pkg_camp.__path__ = [str(camp_dir)]
        sys.modules["modules"] = pkg_modules
        sys.modules["modules.campplus"] = pkg_camp

        if layers_py.is_file():
            spec_layers = importlib.util.spec_from_file_location("modules.campplus.layers", str(layers_py))
            assert spec_layers and spec_layers.loader
            mod_layers = importlib.util.module_from_spec(spec_layers)
            sys.modules["modules.campplus.layers"] = mod_layers
            spec_layers.loader.exec_module(mod_layers)

        spec_dtdnn = importlib.util.spec_from_file_location("modules.campplus.DTDNN", str(dtdnn_py))
        assert spec_dtdnn and spec_dtdnn.loader
        mod_dtdnn = importlib.util.module_from_spec(spec_dtdnn)
        sys.modules["modules.campplus.DTDNN"] = mod_dtdnn
        spec_dtdnn.loader.exec_module(mod_dtdnn)

        _CAMPPLUS_CLS = mod_dtdnn.CAMPPlus
        return _CAMPPLUS_CLS
    finally:
        for k in list(sys.modules.keys()):
            if k == "modules" or k.startswith("modules."):
                sys.modules.pop(k, None)
        sys.modules.update(stashed)


def _load_eres2netv2(ckpt_path: Path):
    """按需 lazy 加载 ERes2NetV2 声纹模型；支持 HF safetensors 目录或 ModelScope ckpt，不可用时返回 None。"""
    if ckpt_path is None:
        return None
    p = Path(ckpt_path)
    if not p.exists():
        return None

    try:
        import importlib.util
        import json as _json
        import types
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 路径 1: 本地 HF 目录（如 artyomboyko/eres2netv2-192，含 eres2netv2_core.py + model.safetensors）
        model_dir = p if p.is_dir() else p.parent
        core_py = model_dir / "eres2netv2_core.py"
        safetensors_file = p if (p.is_file() and p.suffix == ".safetensors") else (model_dir / "model.safetensors")
        if core_py.is_file() and safetensors_file.is_file():
            from safetensors.torch import load_file as _load_safetensors

            pkg_name = "_ch_eres2netv2_pkg"
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(model_dir)]
            sys.modules[pkg_name] = pkg
            for mod_name in ("pooling_layers", "fusion", "eres2netv2_core"):
                mod_file = model_dir / f"{mod_name}.py"
                if mod_file.is_file():
                    spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_name}", str(mod_file))
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        sys.modules[f"{pkg_name}.{mod_name}"] = mod
                        spec.loader.exec_module(mod)

            core_mod = sys.modules.get(f"{pkg_name}.eres2netv2_core")
            if core_mod is not None and hasattr(core_mod, "ERes2NetV2"):
                cfg_file = model_dir / "config.json"
                cfg_data = _json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
                raw_blocks = cfg_data.get("num_blocks", [3, 4, 6, 3])
                num_blocks = [int(x) for x in raw_blocks] if isinstance(raw_blocks, (list, tuple)) else [3, 4, 6, 3]
                model = core_mod.ERes2NetV2(
                    feat_dim=int(cfg_data.get("feat_dim", 80)),
                    embedding_size=int(cfg_data.get("embedding_size", 192)),
                    num_blocks=num_blocks,
                    m_channels=int(cfg_data.get("m_channels", 64)),
                    baseWidth=int(cfg_data.get("base_width", 26)),
                    scale=int(cfg_data.get("scale", 2)),
                    expansion=int(cfg_data.get("expansion", 2)),
                    pooling_func=str(cfg_data.get("pooling_func", "TSTP")),
                    two_emb_layer=bool(cfg_data.get("two_emb_layer", False)),
                )
                raw_sd = _load_safetensors(str(safetensors_file), device="cpu")
                cleaned_sd = {
                    (k[len("encoder.") :] if k.startswith("encoder.") else k): v
                    for k, v in raw_sd.items()
                }
                model.load_state_dict(cleaned_sd, strict=False)
                model.eval().to(device)
                return model

        # 路径 2: ModelScope 官方 ERes2NetV2 checkpoint
        if p.is_file():
            try:
                from modelscope.models.audio.sv.ERes2NetV2 import ERes2NetV2  # type: ignore
            except ImportError:
                from modelscope.models.audio.sv.eres2netv2 import ERes2NetV2  # type: ignore

            model = ERes2NetV2(feat_dim=80, embedding_size=192)
            state = torch.load(str(p), map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.eval().to(device)
            return model
        return None
    except Exception:
        return None


def _extract_voiced_audio_16k(arr_16k):
    """提取连续完整活跃乐句（每段 >= 0.3s，总上限 35s），避免跳帧破坏 fbank 相位连续性。"""
    import numpy as np

    if len(arr_16k) < 16000:
        return None
    hop = 160
    nf = len(arr_16k) // hop
    rms = np.sqrt(np.mean(arr_16k[: nf * hop].reshape(nf, hop) ** 2, axis=1))
    active = rms >= max(float(np.percentile(rms, 85)) * 0.15, 0.01)
    if int(active.sum()) < 50:
        return None

    filled = active.copy()
    i = 0
    while i < nf:
        if not filled[i]:
            j = i
            while j < nf and not filled[j]:
                j += 1
            if i > 0 and j < nf and (j - i) < 25:
                filled[i:j] = True
            i = j
        else:
            i += 1

    segs: List[Tuple[int, int]] = []
    in_s, s0 = False, 0
    for idx_f, flag in enumerate(filled):
        if flag and not in_s:
            s0, in_s = idx_f, True
        elif not flag and in_s:
            if idx_f - s0 >= 30:
                segs.append((s0 * hop, idx_f * hop))
            in_s = False
    if in_s and (nf - s0) >= 30:
        segs.append((s0 * hop, nf * hop))

    max_samples = 35 * 16000
    if not segs:
        voiced = arr_16k[: min(len(arr_16k), max_samples)].astype(np.float32)
    else:
        total_s = sum(b - a for a, b in segs)
        if total_s <= max_samples:
            voiced = np.concatenate([arr_16k[a:b] for a, b in segs]).astype(np.float32)
        else:
            chosen = []
            acc = 0
            per_seg_cap = max(int(2.5 * 16000), max_samples // max(len(segs), 1))
            for a, b in segs:
                take = min(b - a, per_seg_cap, max_samples - acc)
                if take >= 8000:
                    mid = (a + b) // 2
                    sa = max(a, mid - take // 2)
                    chosen.append(arr_16k[sa : sa + take])
                    acc += take
                if acc >= max_samples:
                    break
            voiced = (
                np.concatenate(chosen).astype(np.float32)
                if chosen
                else arr_16k[:max_samples].astype(np.float32)
            )
    if len(voiced) < 8000:
        return None
    return voiced


@AUDITORS.register("speaker_similarity_auditor")
class SpeakerSimilarityAuditor(AuditorPlugin):
    """基于 ERes2NetV2 (首选) / CAMPPlus (回退) 的多参考自适应声纹审计"""

    description = "声纹像度质检 (ERes2NetV2 首选 / CAMPPlus 自动回退)：量化全曲与 sparse/dense 段落像不像目标角色"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
        backend: Literal["eres2netv2", "campplus", "auto"] = "auto",
    ) -> Dict[str, Any]:
        cfg = params or {}
        min_sim = float(cfg.get("min_cosine_similarity", 0.58))
        req_backend = str(cfg.get("backend", backend) if backend == "auto" else backend).lower()
        char_profile = targets.get("character_profile")
        if not isinstance(char_profile, dict):
            return {"passed": True, "warnings": [], "metrics": {"skipped": "缺少 character_profile"}}

        convert_cfg = targets.get("convert_cfg") if isinstance(targets.get("convert_cfg"), dict) else {}
        engine = str(targets.get("engine") or convert_cfg.get("engine") or "").lower()
        is_seedvc = engine == "seed_vc"

        # 收集角色所有可用的参考干声路径（按 ref_key 映射）
        ref_paths: Dict[str, Path] = {}
        try:
            default_ref = resolve_seedvc_ref(char_profile, ref_key=str(cfg.get("ref_key", "default")))
            ref_paths["default"] = default_ref
        except FileNotFoundError:
            return {"passed": True, "warnings": [], "metrics": {"skipped": "角色未配置参考干声 ref，跳过声纹对比"}}

        refs_map = char_profile.get("refs") or {}
        if isinstance(refs_map, dict):
            for rk in refs_map.keys():
                if rk in ref_paths:
                    continue
                try:
                    p = resolve_seedvc_ref(char_profile, ref_key=str(rk))
                    if p.is_file():
                        ref_paths[str(rk)] = p
                except FileNotFoundError:
                    continue

        embed_fn = cfg.get("_embed_fn")

        import librosa
        import numpy as np
        import soundfile as sf

        model = None
        device = "cpu"
        embedding_backend = "none"

        if embed_fn is not None:
            embedding_backend = "mock_injected"

            def _embed(arr_16k: np.ndarray) -> Optional[np.ndarray]:
                emb = embed_fn(arr_16k)
                if emb is None:
                    return None
                arr = np.asarray(emb, dtype=np.float32)
                return arr / (float(np.linalg.norm(arr)) + 1e-9)
        else:
            app_cfg = ctx.config if ctx.config is not None else get_config()
            seed_vc_dir = app_cfg._resolve_path(app_cfg.backends.seed_vc_dir)
            camp_cfg_ckpt = (
                app_cfg._resolve_path(app_cfg.backends.campplus_ckpt)
                if app_cfg.backends.campplus_ckpt is not None
                else None
            )
            eres_cfg_ckpt = (
                Path(str(cfg["eres2netv2_ckpt"]))
                if cfg.get("eres2netv2_ckpt")
                else (
                    app_cfg._resolve_path(app_cfg.backends.eres2netv2_ckpt)
                    if app_cfg.backends.eres2netv2_ckpt is not None
                    else None
                )
            )

            if req_backend in ("auto", "eres2netv2") and eres_cfg_ckpt is not None:
                model = _load_eres2netv2(eres_cfg_ckpt)
                if model is not None:
                    embedding_backend = "eres2netv2"

            if model is None:
                ckpt = (
                    camp_cfg_ckpt
                    if (camp_cfg_ckpt is not None and camp_cfg_ckpt.is_file())
                    else (seed_vc_dir / "campplus_cn_common.bin")
                )
                if not ckpt.is_file():
                    return {
                        "passed": True,
                        "warnings": [],
                        "metrics": {
                            "skipped": f"ERes2NetV2/CAMPPlus checkpoint not found: {ckpt}",
                            "embedding_backend": "none",
                        },
                    }

                import torch

                CAMPPlus = _load_campplus_cls(seed_vc_dir)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = CAMPPlus(feat_dim=80, embedding_size=192)
                model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
                model.eval().to(device)
                embedding_backend = "campplus"
            else:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"

            def _embed(arr_16k: np.ndarray) -> Optional[np.ndarray]:
                import torchaudio

                voiced = _extract_voiced_audio_16k(arr_16k)
                if voiced is None:
                    return None
                t = torch.from_numpy(voiced).unsqueeze(0).to(device)
                feat = torchaudio.compliance.kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
                feat = feat - feat.mean(dim=0, keepdim=True)
                with torch.no_grad():
                    emb = model(feat.unsqueeze(0)).squeeze(0).cpu().numpy()
                norm = float(np.linalg.norm(emb)) + 1e-9
                return emb / norm

        # 为去重后的每个参考音频文件计算声纹向量
        file_emb_cache: Dict[str, Optional[np.ndarray]] = {}
        ref_embs: Dict[str, np.ndarray] = {}
        for rk, rpath in ref_paths.items():
            fkey = str(rpath.resolve())
            if fkey not in file_emb_cache:
                ry, rsr = sf.read(str(rpath), dtype="float32")
                r16 = librosa.resample(_to_mono(ry), orig_sr=rsr, target_sr=16000) if rsr != 16000 else _to_mono(ry)
                file_emb_cache[fkey] = _embed(r16)
            if file_emb_cache[fkey] is not None:
                ref_embs[rk] = file_emb_cache[fkey]  # type: ignore[assignment]

        ref_emb_default = ref_embs.get("default")
        conv_y, csr = sf.read(str(targets["converted_wav"]), dtype="float32")
        conv_16k = librosa.resample(_to_mono(conv_y), orig_sr=csr, target_sr=16000) if csr != 16000 else _to_mono(conv_y)
        full_emb = _embed(conv_16k)

        if ref_emb_default is None or full_emb is None:
            return {
                "passed": True,
                "warnings": [],
                "metrics": {
                    "skipped": "有效唱段过短无法提取声纹",
                    "embedding_backend": embedding_backend,
                },
            }

        def _best_match(emb: np.ndarray, preferred_key: Optional[str] = None) -> tuple[str, float]:
            best_k = "default"
            best_s = float(np.dot(ref_emb_default, emb))
            if preferred_key and preferred_key in ref_embs:
                pref_s = float(np.dot(ref_embs[preferred_key], emb))
                best_k, best_s = preferred_key, pref_s
            for rk, remb in ref_embs.items():
                s = float(np.dot(remb, emb))
                if s > best_s:
                    best_s = s
                    best_k = rk
            return best_k, round(best_s, 4)

        overall_vs_default = round(float(np.dot(ref_emb_default, full_emb)), 4)
        overall_best_k, overall_best_sim = _best_match(full_emb)

        sec_ov = convert_cfg.get("section_overrides") if isinstance(convert_cfg.get("section_overrides"), dict) else {}
        base_ref_k = str((convert_cfg.get("params") or {}).get("ref_key", "default"))

        section_sims: Dict[str, float] = {}
        section_sims_vs_default: Dict[str, float] = {}
        section_matched_refs: Dict[str, str] = {}

        if ctx.song_profile_path.is_file():
            prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8-sig"))
            sections = prof.get("structure", {}).get("sections", [])
            for st in ("sparse", "dense"):
                pieces = []
                for sec in sections:
                    if sec.get("type") == st and sec.get("has_vocal"):
                        a = max(0, int(float(sec["start_sec"]) * 16000))
                        b = min(len(conv_16k), int(float(sec["end_sec"]) * 16000))
                        if b > a:
                            pieces.append(conv_16k[a:b])
                if pieces:
                    se = _embed(np.concatenate(pieces))
                    if se is not None:
                        section_sims_vs_default[st] = round(float(np.dot(ref_emb_default, se)), 4)
                        pref_k = None
                        if isinstance(sec_ov.get(st), dict) and sec_ov[st].get("ref_key"):
                            pref_k = str(sec_ov[st]["ref_key"])
                        elif st == "sparse" and "soft" in ref_embs:
                            pref_k = "soft"
                        elif st == "dense" and base_ref_k in ref_embs:
                            pref_k = base_ref_k
                        mk, ms = _best_match(se, preferred_key=pref_k)
                        section_sims[st] = ms
                        section_matched_refs[st] = mk

        if model is not None:
            import torch

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        effective_overall_sim = overall_best_sim
        if section_sims:
            effective_overall_sim = round(max(overall_best_sim, float(np.mean(list(section_sims.values())))), 4)

        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        if effective_overall_sim < min_sim:
            if is_seedvc:
                warnings.append(
                    f"整体声纹相似度偏低 ({effective_overall_sim:.3f} < {min_sim:.2f}，最佳匹配={overall_best_k})，"
                    f"建议提高 cfg_rate 或开启 auto_ref_routing 匹配多档参考干声"
                )
                repair_hints.append(
                    {
                        "param_path": "convert.params.cfg_rate",
                        "action": "increase",
                        "suggested_delta": 0.08,
                        "bounds": [0.55, 0.85],
                        "reason": f"Seed-VC 整体声纹相似度 {effective_overall_sim:.3f} < {min_sim:.2f}，提高 cfg_rate 强化角色音色牵引",
                        "spans": [],
                    }
                )
            else:
                warnings.append(
                    f"整体声纹相似度偏低 ({effective_overall_sim:.3f} < {min_sim:.2f})，建议提高 index_rate 或切换参考干声"
                )
                repair_hints.append(
                    {
                        "param_path": "convert.params.index_rate",
                        "action": "increase",
                        "suggested_delta": 0.12,
                        "bounds": [0.25, 0.70],
                        "reason": f"整体声纹相似度 {effective_overall_sim:.3f} < {min_sim:.2f}",
                        "spans": [],
                    }
                )

        if "sparse" in section_sims and section_sims["sparse"] < min_sim - 0.04:
            if is_seedvc:
                warnings.append(
                    f"稀疏段(开头/主歌)声纹相似度偏低 ({section_sims['sparse']:.3f}, ref={section_matched_refs.get('sparse')})，"
                    f"建议在 sparse 覆盖中切换 ref_soft/ref_mid 或微调 cfg_rate"
                )
                repair_hints.append(
                    {
                        "param_path": "convert.section_overrides.sparse.ref_key",
                        "action": "set",
                        "suggested_delta": "soft" if "soft" in ref_embs else "mid",
                        "bounds": ["soft", "mid", "default"],
                        "reason": f"Seed-VC 稀疏段声纹相似度 {section_sims['sparse']:.3f} 偏低",
                        "spans": [],
                    }
                )
            else:
                warnings.append(
                    f"稀疏段(开头/主歌)声纹相似度偏低 ({section_sims['sparse']:.3f})，建议在 sparse 覆盖中提高 index_rate 或改用 ref_mid"
                )
                repair_hints.append(
                    {
                        "param_path": "convert.section_overrides.sparse.index_rate",
                        "action": "increase",
                        "suggested_delta": 0.12,
                        "bounds": [0.20, 0.65],
                        "reason": f"稀疏段声纹相似度 {section_sims['sparse']:.3f} 偏低",
                        "spans": [],
                    }
                )

        if "dense" in section_sims and section_sims["dense"] < min_sim - 0.04:
            warnings.append(
                f"满编段(副歌)声纹相似度偏低 ({section_sims['dense']:.3f}, ref={section_matched_refs.get('dense')})，"
                f"建议检查副歌是否逼近音域天花板或换用 belt/high 参考干声"
            )
            repair_hints.append(
                {
                    "param_path": "convert.section_overrides.dense.ref_key" if is_seedvc else "convert.section_overrides.dense.index_rate",
                    "action": "set" if is_seedvc else "increase",
                    "suggested_delta": ("belt" if "belt" in ref_embs else "default") if is_seedvc else 0.10,
                    "bounds": ["default", "mid", "belt", "high"] if is_seedvc else [0.25, 0.70],
                    "reason": f"满编副歌段声纹相似度 {section_sims['dense']:.3f} 偏低",
                    "spans": [],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "embedding_backend": embedding_backend,
                "ref_audio": default_ref.name,
                "evaluated_refs": sorted(list(ref_embs.keys())),
                "overall_cosine_similarity": effective_overall_sim,
                "overall_vs_default_similarity": overall_vs_default,
                "overall_best_ref": overall_best_k,
                "section_cosine_similarity": section_sims,
                "section_matched_refs": section_matched_refs,
                "section_vs_default_similarity": section_sims_vs_default,
            },
        }


@AUDITORS.register("post_dsp_speaker_similarity_auditor")
class PostDspSpeakerSimilarityAuditor(AuditorPlugin):
    """
    Stage 3 混音后（Post-DSP 干声）声纹保真与音色漂移审计：
    专门检测混音链（EQ/饱和/共振抑制/去齿音/并行压缩）之后、混入伴奏与混响之前的 dry_vocal_wav，
    避免伴奏污染声纹特征，同时对比 Stage 2 裸干声量化 dsp_timbre_drift，防止后期 DSP 把角色音色磨变形。
    """

    description = "混音后 Post-DSP 干声声纹保真质检：量化 DSP 链前后音色漂移量 (dsp_timbre_drift)，防止后期磨丢角色特征"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = dict(params or {})
        max_timbre_drop = abs(float(cfg.get("max_timbre_drop", 0.045)))

        dry_path: Optional[Path] = None
        if targets.get("dry_vocal_wav"):
            cand = Path(str(targets["dry_vocal_wav"]))
            if cand.is_file() and cand.stat().st_size > 10000:
                dry_path = cand
        if dry_path is None:
            for name in ("dsp_90_vi_match_dry.wav", "dsp_section_blended_dry_vocal.wav"):
                cand = ctx.job_dir / name
                if cand.is_file() and cand.stat().st_size > 10000:
                    dry_path = cand
                    break
        if dry_path is None:
            return {
                "passed": True,
                "warnings": [],
                "repair_hints": [],
                "metrics": {"skipped": "未找到 Post-DSP 干声 (dry_vocal_wav)，跳过混音后声纹保真审计"},
            }

        base_rep = SpeakerSimilarityAuditor().audit(
            ctx,
            {**targets, "converted_wav": dry_path},
            params=cfg,
        )
        base_metrics = base_rep.get("metrics") or {}
        if base_metrics.get("skipped"):
            return base_rep

        post_sim = float(base_metrics.get("overall_cosine_similarity", 0.0))
        post_sec = base_metrics.get("section_cosine_similarity") or {}

        pre_sim: Optional[float] = None
        pre_sec: Dict[str, float] = {}
        if targets.get("pre_dsp_similarity") is not None:
            pre_sim = float(targets["pre_dsp_similarity"])
        elif ctx.vocal_audit_path.is_file():
            try:
                va = json.loads(ctx.vocal_audit_path.read_text(encoding="utf-8-sig"))
                sim_m = ((va.get("reports") or {}).get("speaker_similarity_auditor") or {}).get("metrics") or {}
                if sim_m.get("overall_cosine_similarity") is not None:
                    pre_sim = float(sim_m["overall_cosine_similarity"])
                if isinstance(sim_m.get("section_cosine_similarity"), dict):
                    pre_sec = {k: float(v) for k, v in sim_m["section_cosine_similarity"].items()}
            except Exception:
                pre_sim = None

        drift: Optional[float] = round(post_sim - pre_sim, 4) if pre_sim is not None else None
        sec_drift: Dict[str, float] = {}
        for k, pv in post_sec.items():
            if k in pre_sec:
                sec_drift[k] = round(float(pv) - float(pre_sec[k]), 4)

        warnings = list(base_rep.get("warnings") or [])
        repair_hints = list(base_rep.get("repair_hints") or [])

        if drift is not None and drift < -max_timbre_drop:
            warnings.append(
                f"混音 DSP 链导致声纹相似度显著漂移下降 ({drift:+.4f}, Stage2={pre_sim:.4f} -> Post-DSP={post_sim:.4f}，"
                f"容忍下限 -{max_timbre_drop:.3f})，疑似 EQ/饱和/共振抑制下手过重磨掉了目标角色特征"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[dynamic_resonance_tamer].depth",
                    "action": "decrease",
                    "suggested_delta": -0.15,
                    "bounds": [0.20, 0.70],
                    "reason": (
                        f"Post-DSP 声纹漂移 {drift:+.4f} 超阈值，建议降低 dynamic_resonance_tamer.depth、"
                        f"收轻 tube_warmth.drive 或检查 vocal_eq_dynamics 是否过度削减角色核心共振区"
                    ),
                    "spans": [],
                }
            )

        for st, sd in sec_drift.items():
            if sd < -(max_timbre_drop + 0.015):
                warnings.append(
                    f"段落 '{st}' 混音 DSP 声纹漂移过大 ({sd:+.4f})，建议检查 mix.section_overrides.{st} 参数是否过激"
                )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "embedding_backend": base_metrics.get("embedding_backend", "none"),
                "evaluated_dry_vocal": dry_path.name,
                "post_dsp_cosine_similarity": post_sim,
                "post_dsp_vs_default_similarity": base_metrics.get("overall_vs_default_similarity"),
                "post_dsp_best_ref": base_metrics.get("overall_best_ref"),
                "post_dsp_section_similarity": post_sec,
                "pre_dsp_cosine_similarity": pre_sim,
                "dsp_timbre_drift": drift,
                "dsp_section_timbre_drift": sec_drift,
                "evaluated_refs": base_metrics.get("evaluated_refs", []),
            },
        }
