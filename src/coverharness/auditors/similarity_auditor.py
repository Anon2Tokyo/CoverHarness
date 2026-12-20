#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/similarity_auditor.py - CAMPPlus speaker similarity auditor plugin.
Evaluates overall and per-section (sparse/dense) cosine similarity against target voice reference audio.
"""

import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _to_mono
from ..character import resolve_seedvc_ref
from ..env import CAMPPLUS_CKPT, SEED_VC_DIR
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


@AUDITORS.register("speaker_similarity_auditor")
class SpeakerSimilarityAuditor(AuditorPlugin):
    """基于本地 CAMPPlus 声纹模型计算全曲及 sparse/dense 段落与角色参考干声的余弦相似度"""

    description = "声纹像度质检 (CAMPPlus)：量化全曲与 sparse/dense 段落像不像目标角色"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = params or {}
        min_sim = float(cfg.get("min_cosine_similarity", 0.58))
        char_profile = targets.get("character_profile")
        if not isinstance(char_profile, dict):
            return {"passed": True, "warnings": [], "metrics": {"skipped": "缺少 character_profile"}}

        try:
            ref_wav = resolve_seedvc_ref(char_profile, ref_key=str(cfg.get("ref_key", "default")))
        except FileNotFoundError:
            return {"passed": True, "warnings": [], "metrics": {"skipped": "角色未配置参考干声 ref，跳过声纹对比"}}

        ckpt = CAMPPLUS_CKPT if (CAMPPLUS_CKPT and CAMPPLUS_CKPT.is_file()) else (SEED_VC_DIR / "campplus_cn_common.bin")
        if not ckpt.is_file():
            return {"passed": True, "warnings": [], "metrics": {"skipped": f"CAMPPlus checkpoint not found: {ckpt}"}}

        import librosa
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio

        seedvc_str = str(SEED_VC_DIR)
        if seedvc_str not in sys.path:
            sys.path.insert(0, seedvc_str)
        from modules.campplus.DTDNN import CAMPPlus

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CAMPPlus(feat_dim=80, embedding_size=192)
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
        model.eval().to(device)

        def _embed(arr_16k: np.ndarray) -> Optional[np.ndarray]:
            if len(arr_16k) < 16000:
                return None
            # 截取活跃唱段（最多 25s）避免长静音稀释声纹
            hop = 160
            nf = len(arr_16k) // hop
            rms = np.sqrt(np.mean(arr_16k[: nf * hop].reshape(nf, hop) ** 2, axis=1))
            active_idx = np.where(rms >= max(float(np.percentile(rms, 85)) * 0.15, 0.01))[0]
            if len(active_idx) < 50:
                return None
            if len(active_idx) > 2500:
                active_idx = active_idx[np.linspace(0, len(active_idx) - 1, 2500, dtype=int)]
            chunks = [arr_16k[i * hop : (i + 1) * hop] for i in active_idx]
            voiced = np.concatenate(chunks).astype(np.float32)
            t = torch.from_numpy(voiced).unsqueeze(0).to(device)
            feat = torchaudio.compliance.kaldi.fbank(t, num_mel_bins=80, dither=0, sample_frequency=16000)
            feat = feat - feat.mean(dim=0, keepdim=True)
            with torch.no_grad():
                emb = model(feat.unsqueeze(0)).squeeze(0).cpu().numpy()
            norm = float(np.linalg.norm(emb)) + 1e-9
            return emb / norm

        ref_y, rsr = sf.read(str(ref_wav), dtype="float32")
        ref_16k = librosa.resample(_to_mono(ref_y), orig_sr=rsr, target_sr=16000) if rsr != 16000 else _to_mono(ref_y)
        ref_emb = _embed(ref_16k)

        conv_y, csr = sf.read(str(targets["converted_wav"]), dtype="float32")
        conv_16k = librosa.resample(_to_mono(conv_y), orig_sr=csr, target_sr=16000) if csr != 16000 else _to_mono(conv_y)
        full_emb = _embed(conv_16k)

        if ref_emb is None or full_emb is None:
            return {"passed": True, "warnings": [], "metrics": {"skipped": "有效唱段过短无法提取声纹"}}

        overall_sim = round(float(np.dot(ref_emb, full_emb)), 4)
        section_sims: Dict[str, float] = {}
        if ctx.song_profile_path.is_file():
            prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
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
                        section_sims[st] = round(float(np.dot(ref_emb, se)), 4)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []
        if overall_sim < min_sim:
            warnings.append(
                f"整体声纹相似度偏低 ({overall_sim:.3f} < {min_sim:.2f})，建议提高 index_rate 或切换参考干声"
            )
            repair_hints.append(
                {
                    "param_path": "convert.params.index_rate",
                    "action": "increase",
                    "suggested_delta": 0.12,
                    "bounds": [0.25, 0.70],
                    "reason": f"整体声纹相似度 {overall_sim:.3f} < {min_sim:.2f}",
                    "spans": [],
                }
            )
        if "sparse" in section_sims and section_sims["sparse"] < min_sim - 0.04:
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
                f"满编段(副歌)声纹相似度偏低 ({section_sims['dense']:.3f})，建议检查副歌是否逼近音域天花板或换用 belt 参考干声"
            )
            repair_hints.append(
                {
                    "param_path": "convert.section_overrides.dense.ref_key",
                    "action": "set",
                    "suggested_delta": "belt",
                    "bounds": ["default", "mid", "belt"],
                    "reason": f"满编副歌段声纹相似度 {section_sims['dense']:.3f} 偏低",
                    "spans": [],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "ref_audio": ref_wav.name,
                "overall_cosine_similarity": overall_sim,
                "section_cosine_similarity": section_sims,
            },
        }
