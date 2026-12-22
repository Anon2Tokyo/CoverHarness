#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/core/orchestrator.py - CoverHarness v2.0 全自动状态机控制面

围绕 `workspace/<job_id>/manifest.json` 驱动 Stage 1 → Stage 5 闭环：
  - Stage 1 (run_prep): 四轨分离 + 歌词粗对齐/VAD 换气谷值切句 + 声学体检 -> manifest.json
  - Stage 2 (run_guide): 44.1kHz float32 源声预处理（日语硬跳过 SoulX）
  - Stage 3 (run_convert): SHA256 内容寻址缓存秒跳 + 按曲风/语种/音高智能路由抽卡
  - Stage 4a (run_audit_and_heal): 6 项硬排雷门禁聚合 + AttemptLedger 坏句单句自动重修与劣化回滚
  - Stage 4b (run_judge): 可插拔盲听裁判（支持 subagent_handoff 优雅暂停 awaiting_subagent_handoff 与断点续跑）
  - Stage 5 (run_mix): 余弦交叉淡化 + 跨引擎 LTAS 频谱对齐 + 副歌异源双轨叠唱 + DSP 链 + 48k24bit FLAC 母带与验收
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..analyzers.acoustic_profiler import build_song_manifest_from_profile
from ..analyzers.lyric_aligner import LyricAlignerAnalyzer
from ..auditors import aggregate_six_gate_scorecard
from ..converters.phrase_router import plan_phrase_conversion, preprocess_source_phrase
from ..converters.stitch import stitch_phrases_with_crossfade
from ..interfaces import JobContext
from ..registry import ANALYZERS, AUDITORS, CONVERTERS, DSP_NODES, JUDGES, SEPARATORS
from ..schema.config import CoverHarnessConfig
from ..schema.manifest import (
    AudioArtifact,
    AuditScoreCard,
    CandidateTake,
    LanguageCode,
    PhraseSegment,
    SongManifest,
    load_manifest,
    save_manifest,
)
from .cache import ContentAddressableCache
from .guardrails import AttemptLedgerManager, diagnose_and_prescribe, score_audit_card

logger = logging.getLogger(__name__)

_VALID_BACKENDS = {"local_4060", "colab_l4", "colab_a100", "ssh_remote"}
_VALID_ENGINES = {"rvc_applio", "yingmusic_svc", "seed_vc", "ddsp_reflow"}
_DEFAULT_VOCAL_AUDITORS = (
    "separation_auditor",
    "pitch_f0_auditor",
    "speaker_similarity_auditor",
    "vocal_roughness_auditor",
    "vocal_artifact_auditor",
)


def _coerce_backend(name: str) -> str:
    raw = str(name or "local_4060").strip().lower()
    if raw in _VALID_BACKENDS:
        return raw
    if "a100" in raw:
        return "colab_a100"
    if "l4" in raw or "colab" in raw:
        return "colab_l4"
    if "ssh" in raw or "remote" in raw:
        return "ssh_remote"
    return "local_4060"


def _coerce_engine(name: str) -> str:
    raw = str(name or "rvc_applio").strip().lower()
    if raw in _VALID_ENGINES:
        return raw
    if raw == "rvc_v2":
        return "rvc_applio"
    if "ying" in raw:
        return "yingmusic_svc"
    if "seed" in raw:
        return "seed_vc"
    if "ddsp" in raw:
        return "ddsp_reflow"
    return "rvc_applio"


def _sanitize_take_params(params: Dict[str, Any]) -> Dict[str, float | int | str | bool]:
    out: Dict[str, float | int | str | bool] = {}
    for k, v in params.items():
        if isinstance(v, (bool, int, float, str)):
            out[str(k)] = v
        elif v is not None:
            out[str(k)] = str(v)
    return out


class CoverHarnessOrchestrator:
    """围绕 SongManifest / manifest.json 运转的 v2.0 全自动控制面状态机。"""

    def __init__(
        self,
        config: CoverHarnessConfig,
        job_dir: Path,
        cache: Optional[ContentAddressableCache] = None,
        ledger: Optional[AttemptLedgerManager] = None,
    ) -> None:
        self.config = config
        self.job_dir = Path(job_dir).expanduser().resolve()
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.job_dir / "manifest.json"
        if cache is not None:
            self.cache = cache
        else:
            cache_root = config._resolve_path(config.paths.cache_dir) / "cas_audio"
            self.cache = ContentAddressableCache(cache_root)
        self.ledger = ledger if ledger is not None else AttemptLedgerManager()

    def _make_ctx(self, character: Optional[str] = None, song_title: str = "") -> JobContext:
        ffmpeg_bin = self.config.binaries.ffmpeg or "ffmpeg"
        ffprobe_bin = self.config.binaries.ffprobe or ffmpeg_bin
        try:
            from ..utils.audio import resolve_ffmpeg

            ffmpeg_bin, ffprobe_bin = resolve_ffmpeg(self.config)
        except Exception:
            pass
        title = song_title or self.job_dir.name
        return JobContext(
            job_dir=self.job_dir,
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            character=character,
            song_title=title,
            metadata={},
            config=self.config,
        )

    def _save_manifest(self, manifest: SongManifest) -> Path:
        return save_manifest(manifest, self.manifest_path)

    def load_manifest(self) -> SongManifest:
        return load_manifest(self.manifest_path)

    def run_prep(
        self,
        source: str,
        character_id: str,
        lyrics: str = "",
        separator_name: str = "roformer_4stem",
        lang: LanguageCode = LanguageCode.ZH,
        global_pitch: int = 0,
        *,
        preview: bool = False,
        dereverb_blend: float = 0.85,
        dereverb_echo: bool = False,
        debleed_inst: bool = False,
        extract_aspiration: bool = False,
        separator_override: Optional[Callable[[JobContext, str, Dict[str, Any]], Dict[str, Path]]] = None,
        profiler_override: Optional[Callable[[JobContext, Optional[Dict[str, Any]]], Dict[str, Any]]] = None,
        aligner_fn: Optional[Callable[..., Any]] = None,
        vad_fn: Optional[Callable[..., Any]] = None,
    ) -> SongManifest:
        """Stage 1: 分离四轨 + 运行 lyric_aligner + acoustic_profiler -> 落盘 manifest.json。"""
        lang_code = lang if isinstance(lang, LanguageCode) else LanguageCode(str(lang).strip().lower())
        ctx = self._make_ctx(character=character_id)
        ctx.metadata["lyrics"] = lyrics
        ctx.metadata["lang"] = lang_code.value

        sep_params = {
            "dereverb_blend": float(dereverb_blend),
            "dereverb_echo": bool(dereverb_echo),
            "debleed_inst": bool(debleed_inst),
            "extract_aspiration": bool(extract_aspiration),
        }
        if separator_override is not None:
            separator_override(ctx, source, sep_params)
        else:
            from ..separators.roformer_4stem import acquire_source_audio

            acquire_source_audio(source=source, ctx=ctx, preview=preview)
            SEPARATORS.create(separator_name).separate(ctx, sep_params)

        char_profile: Optional[Dict[str, Any]] = None
        try:
            from ..schema.character import load_character_profile

            char_profile = load_character_profile(character_id)
        except Exception:
            char_profile = None

        if profiler_override is not None:
            profile = profiler_override(ctx, char_profile)
        else:
            profile = ANALYZERS.create("acoustic_profiler").analyze(ctx, character_profile=char_profile)
        ctx.song_profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")

        sections = (profile.get("structure") or {}).get("sections")
        align_params: Dict[str, Any] = {
            "lyrics": lyrics,
            "lang": lang_code.value,
            "sections": sections,
            "wav_path": ctx.clean_vocals_wav,
        }
        if aligner_fn is not None:
            align_params["_aligner_fn"] = aligner_fn
        if vad_fn is not None:
            align_params["_vad_fn"] = vad_fn

        aligner = ANALYZERS.create("lyric_aligner") if ANALYZERS.has("lyric_aligner") else LyricAlignerAnalyzer()
        align_res = aligner.analyze(ctx, character_profile=char_profile, params=align_params)
        raw_phrases = (align_res.get("lyric_alignment") or {}).get("phrases") or []
        phrases = [PhraseSegment.model_validate(p) for p in raw_phrases]

        manifest = build_song_manifest_from_profile(
            ctx=ctx,
            profile=profile,
            phrases=phrases,
            character_id=character_id,
            global_pitch_shift_semitones=int(global_pitch),
            job_id=self.job_dir.name,
        )
        self._save_manifest(manifest)
        return manifest

    def run_guide(
        self,
        manifest: SongManifest,
        formant_shift_ratio: float = 1.0,
        force_soulx: bool = False,
        *,
        _parselmouth_fn: Optional[Callable[..., Any]] = None,
        _soulx_fn: Optional[Callable[..., Path]] = None,
    ) -> SongManifest:
        """Stage 2: 对每句运行 preprocess_source_phrase（默认 44.1k 直通，日语硬跳过 SoulX）。"""
        from ..utils.audio import audio_artifact_from_file

        guide_dir = self.job_dir / "phrases_guide"
        guide_dir.mkdir(parents=True, exist_ok=True)
        for phrase in manifest.phrases:
            src_uri = Path(phrase.source_slice.uri)
            out_wav = guide_dir / f"{phrase.phrase_id}_guide.wav"
            preprocess_source_phrase(
                input_wav=src_uri,
                output_wav=out_wav,
                lang=phrase.lang,
                use_soulx=bool(force_soulx),
                formant_shift_ratio=float(formant_shift_ratio),
                _parselmouth_fn=_parselmouth_fn,
                _soulx_fn=_soulx_fn,
            )
            phrase.guide_slice = audio_artifact_from_file(out_wav)
        self._save_manifest(manifest)
        return manifest

    def _default_convert_phrase(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        engine: str,
        sub_persona: str,
        seed: int,
        params: Dict[str, Any],
        output_wav: Path,
        character_profile: Dict[str, Any],
        global_pitch: int,
    ) -> Path:
        source_wav = Path(phrase.guide_slice.uri) if phrase.guide_slice is not None else Path(phrase.source_slice.uri)
        conv_cfg: Dict[str, Any] = {
            "engine": engine,
            "sub_persona": sub_persona,
            "pitch": int(global_pitch),
            "seed": int(seed),
            "params": {**params, "seed": int(seed)},
        }
        return CONVERTERS.create(engine).convert(
            ctx=ctx,
            source_wav=source_wav,
            output_wav=output_wav,
            character_profile=character_profile,
            convert_cfg=conv_cfg,
            sections=None,
        )

    def run_convert(
        self,
        manifest: SongManifest,
        seeds_per_phrase: int = 2,
        song_style: str = "contrast",
        character_profile: Optional[Dict[str, Any]] = None,
        converter_override: Optional[Callable[..., Path]] = None,
        base_seed: int = 42,
    ) -> SongManifest:
        """
        Stage 3: 逐句规划路由并执行多 Seed 抽卡。
        每句每种先查 ContentAddressableCache；命中则 0 秒复用并跳过转换回调。
        """
        from ..utils.audio import audio_artifact_from_file

        if seeds_per_phrase < 1:
            raise ValueError(f"seeds_per_phrase 必须 >= 1，收到 {seeds_per_phrase}")

        ctx = self._make_ctx(character=manifest.character_id)
        eff_char_profile = dict(character_profile or {})
        if not eff_char_profile:
            try:
                from ..schema.character import load_character_profile

                eff_char_profile = load_character_profile(manifest.character_id)
            except Exception:
                eff_char_profile = {}

        cand_dir = self.job_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        backend_name = _coerce_backend(self.config.runtime.batch_convert)

        for phrase in manifest.phrases:
            active_slice = phrase.guide_slice if phrase.guide_slice is not None else phrase.source_slice
            plans = plan_phrase_conversion(
                phrase=phrase,
                song_style=song_style,
                character_profile=eff_char_profile,
            )
            existing_keys = {t.cache_key for t in phrase.candidates}

            for plan in plans:
                engine = _coerce_engine(str(plan["engine"]))
                sub_persona = "belt" if str(plan.get("sub_persona", "clean")).lower() == "belt" else "clean"
                base_params = dict(plan.get("params") or {})
                base_params["pitch"] = int(manifest.global_pitch_shift_semitones)

                for seed_offset in range(int(seeds_per_phrase)):
                    seed = int(base_seed) + seed_offset
                    take_params = _sanitize_take_params({**base_params, "seed": seed})
                    cache_key = self.cache.make_key(
                        source_sha256=active_slice.sha256,
                        engine=engine,
                        sub_persona=sub_persona,
                        seed=seed,
                        params=take_params,
                        character_id=manifest.character_id,
                    )
                    if cache_key in existing_keys:
                        continue

                    take_id = f"{phrase.phrase_id}_{engine}_{sub_persona}_s{seed}"
                    cached_path = self.cache.get(cache_key)
                    if cached_path is not None:
                        artifact = audio_artifact_from_file(cached_path)
                        cached_meta = self.cache.get_metadata(cache_key) or {}
                        audit_card = None
                        if isinstance(cached_meta.get("audit"), dict):
                            try:
                                audit_card = AuditScoreCard.model_validate(cached_meta["audit"])
                            except Exception:
                                audit_card = None
                    else:
                        out_wav = cand_dir / f"{take_id}.wav"
                        if converter_override is not None:
                            res_path = converter_override(
                                phrase=phrase,
                                engine=engine,
                                sub_persona=sub_persona,
                                seed=seed,
                                params=take_params,
                                output_wav=out_wav,
                            )
                            produced = Path(res_path) if res_path is not None else out_wav
                        else:
                            produced = self._default_convert_phrase(
                                ctx=ctx,
                                phrase=phrase,
                                engine=engine,
                                sub_persona=sub_persona,
                                seed=seed,
                                params=take_params,
                                output_wav=out_wav,
                                character_profile=eff_char_profile,
                                global_pitch=manifest.global_pitch_shift_semitones,
                            )
                        artifact = self.cache.put(
                            cache_key,
                            produced,
                            metadata={
                                "phrase_id": phrase.phrase_id,
                                "take_id": take_id,
                                "engine": engine,
                                "sub_persona": sub_persona,
                                "seed": seed,
                                "params": take_params,
                            },
                        )
                        audit_card = None

                    phrase.candidates.append(
                        CandidateTake(
                            take_id=take_id,
                            cache_key=cache_key,
                            backend=backend_name,  # type: ignore[arg-type]
                            engine=engine,  # type: ignore[arg-type]
                            sub_persona=sub_persona,  # type: ignore[arg-type]
                            seed=seed,
                            params=take_params,
                            artifact=artifact,
                            audit=audit_card,
                        )
                    )
                    existing_keys.add(cache_key)

        self._save_manifest(manifest)
        return manifest

    def _default_audit_take(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        take: CandidateTake,
        character_profile: Optional[Dict[str, Any]] = None,
    ) -> AuditScoreCard:
        src_wav = Path(phrase.guide_slice.uri) if phrase.guide_slice is not None else Path(phrase.source_slice.uri)
        conv_wav = Path(take.artifact.uri)
        reports: Dict[str, Dict[str, Any]] = {}
        for name in _DEFAULT_VOCAL_AUDITORS:
            if not AUDITORS.has(name):
                continue
            reports[name] = AUDITORS.create(name).audit(
                ctx,
                {
                    "source_wav": src_wav,
                    "converted_wav": conv_wav,
                    "character_profile": character_profile,
                    "pitch": int(take.params.get("pitch", 0)),
                    "engine": take.engine,
                    "convert_cfg": {"engine": take.engine, "params": take.params},
                },
            )
        return aggregate_six_gate_scorecard(reports)

    def _pick_best_take(self, phrase: PhraseSegment) -> Optional[CandidateTake]:
        scored = [t for t in phrase.candidates if t.audit is not None]
        if not scored:
            return None
        return max(scored, key=lambda t: score_audit_card(t.audit))  # type: ignore[arg-type]

    def run_audit_and_heal(
        self,
        manifest: SongManifest,
        auditor_fn: Optional[Callable[[PhraseSegment, CandidateTake], AuditScoreCard]] = None,
        heal_fn: Optional[Callable[[PhraseSegment, Dict[str, Any], int], CandidateTake]] = None,
        character_profile: Optional[Dict[str, Any]] = None,
    ) -> SongManifest:
        """
        Stage 4a: 对未质检候选运行 6 项硬排雷聚合得到 AuditScoreCard；
        若某句 0 条过关，则查阅 AttemptLedgerManager + diagnose_and_prescribe 仅重修该句
        （最多 max_rounds_per_phrase 轮，连续 max_consecutive_degradations 次劣化自动回滚）。
        """
        ctx = self._make_ctx(character=manifest.character_id)
        eff_char_profile = character_profile
        if eff_char_profile is None and auditor_fn is None:
            try:
                from ..schema.character import load_character_profile

                eff_char_profile = load_character_profile(manifest.character_id)
            except Exception:
                eff_char_profile = None

        def _score_take(ph: PhraseSegment, tk: CandidateTake) -> AuditScoreCard:
            if auditor_fn is not None:
                raw_card = auditor_fn(ph, tk)
                return raw_card if isinstance(raw_card, AuditScoreCard) else AuditScoreCard.model_validate(raw_card)
            return self._default_audit_take(ctx, ph, tk, character_profile=eff_char_profile)

        for phrase in manifest.phrases:
            # 1. 对尚未评分的候选执行 6 项硬排雷
            for take in phrase.candidates:
                if take.audit is None:
                    take.audit = _score_take(phrase, take)

            # 2. 若某句 0 条过关且提供 heal_fn，则按处方单句自动重修
            if not phrase.candidates:
                continue
            if any(t.audit is not None and t.audit.passed for t in phrase.candidates):
                continue
            if heal_fn is None:
                best_now = self._pick_best_take(phrase)
                if best_now is not None and phrase.selected_take_id is None:
                    phrase.selected_take_id = best_now.take_id
                continue

            while self.ledger.can_retry(manifest, phrase.phrase_id):
                if any(t.audit is not None and t.audit.passed for t in phrase.candidates):
                    break
                prev_best = self._pick_best_take(phrase)
                if prev_best is None or prev_best.audit is None:
                    break

                prescription = diagnose_and_prescribe(
                    phrase=phrase,
                    failed_card=prev_best.audit,
                    current_params=dict(prev_best.params),
                )
                round_idx = len(self.ledger.phrase_attempts(manifest, phrase.phrase_id)) + 1
                new_take = heal_fn(phrase, prescription, round_idx)
                if new_take.audit is None:
                    new_take.audit = _score_take(phrase, new_take)

                reason = "; ".join(prescription.get("reasons") or []) or "auto_heal_retry"
                self.ledger.record_attempt(
                    manifest=manifest,
                    phrase_id=phrase.phrase_id,
                    action_reason=reason,
                    new_take=new_take,
                    prev_best_take=prev_best,
                )
                if new_take.audit.passed:
                    break

        self._save_manifest(manifest)
        return manifest

    def run_judge(
        self,
        manifest: SongManifest,
        judge_mode: Optional[str] = None,
        judge_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Stage 4b: 调用 JUDGES 插件为每句尚未定稿的合格候选执行盲选。
        若任一句返回 status == 'pending_handoff'，保存 manifest 并优雅返回 awaiting_subagent_handoff。
        """
        mode = str(judge_mode or self.config.judge.mode or "noop").strip().lower()
        judge = JUDGES.create(mode)
        ctx = self._make_ctx(character=manifest.character_id)

        pending_phrases: List[Dict[str, Any]] = []
        committed_phrases: List[str] = []

        for phrase in manifest.phrases:
            if phrase.selected_take_id:
                committed_phrases.append(phrase.phrase_id)
                continue
            eligible = [t for t in phrase.candidates if t.audit is None or t.audit.passed]
            if not eligible:
                continue

            res = judge.judge_phrase(ctx, phrase, eligible, params=dict(judge_params or {}))
            status = str(res.get("status", "")).lower()
            if status == "pending_handoff":
                pending_phrases.append(
                    {
                        "phrase_id": phrase.phrase_id,
                        "blind_dir": res.get("blind_dir"),
                        "handoff_request_path": res.get("handoff_request_path"),
                        "verdict_path": res.get("verdict_path"),
                        "key_path": res.get("key_path"),
                    }
                )
                continue

            if res.get("selected_take_id"):
                phrase.selected_take_id = str(res["selected_take_id"])
            if "double_track_take_id" in res and res["double_track_take_id"] is not None:
                phrase.double_track_take_id = str(res["double_track_take_id"])
            committed_phrases.append(phrase.phrase_id)

        self._save_manifest(manifest)

        if pending_phrases:
            return {
                "status": "awaiting_subagent_handoff",
                "judge_mode": mode,
                "pending_phrases": pending_phrases,
                "committed_phrases": committed_phrases,
                "manifest_path": str(self.manifest_path),
            }

        return {
            "status": "completed",
            "judge_mode": mode,
            "committed_phrases": committed_phrases,
            "manifest_path": str(self.manifest_path),
        }

    def run_mix(
        self,
        manifest: SongManifest,
        output_flac: Optional[Path] = None,
        lossless_48k24: bool = True,
        *,
        target_lufs: float = -14.0,
        target_tp: float = -1.0,
        crossfade_ms: float = 60.0,
        double_track_params: Optional[Dict[str, Any]] = None,
        extra_vocal_nodes: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
        mix_auditor_override: Optional[Callable[[JobContext, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Stage 5: 按 selected_take_id 无缝拼接（含跨引擎 LTAS 对齐）→ 可选副歌异源双轨叠唱 →
        核心 DSP 混音与 TwoPassLoudnormNode(lossless_master_48k24=...) → mix_reference_auditor。
        """
        ctx = self._make_ctx(character=manifest.character_id)

        selected_wavs: List[Path] = []
        selected_phrases: List[PhraseSegment] = []
        selected_engines: List[str] = []

        double_wavs: List[Path] = []
        double_phrases: List[PhraseSegment] = []
        double_engines: List[str] = []
        has_dense_double = False

        for phrase in manifest.phrases:
            take: Optional[CandidateTake] = None
            if phrase.selected_take_id:
                take = manifest.get_take(phrase.phrase_id, phrase.selected_take_id)
            if take is None and phrase.candidates:
                take = self._pick_best_take(phrase) or phrase.candidates[0]
            if take is None:
                continue

            selected_wavs.append(Path(take.artifact.uri))
            selected_phrases.append(phrase)
            selected_engines.append(str(take.engine))

            dt_take: Optional[CandidateTake] = None
            if phrase.section_role == "dense_chorus" and phrase.double_track_take_id:
                dt_take = manifest.get_take(phrase.phrase_id, phrase.double_track_take_id)
                if dt_take is not None:
                    has_dense_double = True
            ref_dt = dt_take if dt_take is not None else take
            double_wavs.append(Path(ref_dt.artifact.uri))
            double_phrases.append(phrase)
            double_engines.append(str(ref_dt.engine))

        if not selected_wavs:
            raise ValueError(f"Manifest {manifest.job_id} 中没有可用于混音的已选乐句")

        stitched_lead = self.job_dir / "stitched_lead_vocals.wav"
        stitch_phrases_with_crossfade(
            phrase_wavs=selected_wavs,
            phrases=selected_phrases,
            out_wav=stitched_lead,
            sr=44100,
            crossfade_ms=crossfade_ms,
            engines=selected_engines,
            apply_ltas_between_engines=True,
        )

        state: Dict[str, Any] = {
            "vocal_wav": stitched_lead,
            "dry_vocal_wav": stitched_lead,
            "inst_wav": Path(manifest.stems["instrumental"].uri),
            "harmony_wav": Path(manifest.stems["harmony_dry"].uri) if "harmony_dry" in manifest.stems else None,
        }

        step_idx = 1
        if has_dense_double and DSP_NODES.has("hetero_double_track"):
            stitched_double = self.job_dir / "stitched_double_track.wav"
            stitch_phrases_with_crossfade(
                phrase_wavs=double_wavs,
                phrases=double_phrases,
                out_wav=stitched_double,
                sr=44100,
                crossfade_ms=crossfade_ms,
                engines=double_engines,
                apply_ltas_between_engines=True,
            )
            state["double_track_wav"] = stitched_double
            state = DSP_NODES.create("hetero_double_track").process(
                ctx,
                {**state, "_step_idx": step_idx},
                dict(double_track_params or {"enabled": True}),
            )
            step_idx += 1

        for node_name, node_params in list(extra_vocal_nodes or []):
            state = DSP_NODES.create(node_name).process(
                ctx,
                {**state, "_step_idx": step_idx},
                dict(node_params or {}),
            )
            step_idx += 1

        # 混音节点（伴奏与人声合成）
        mix_node_name = "sidechain_mix"
        if DSP_NODES.has(mix_node_name):
            state = DSP_NODES.create(mix_node_name).process(
                ctx,
                {**state, "_step_idx": step_idx},
                {"vocal_gain_db": 0.0, "inst_gain_db": 0.0},
            )
            step_idx += 1

        # 两遍线性响度母带导出（支持 48kHz / 24-bit FLAC 无损母带）
        out_dir = self.config._resolve_path(self.config.paths.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        flac_target = (
            Path(output_flac).expanduser().resolve()
            if output_flac is not None
            else (out_dir / f"{manifest.job_id}_{manifest.character_id}.flac")
        )
        mp3_target = flac_target.with_suffix(".mp3")
        state["output_mp3"] = mp3_target
        state["output_flac"] = flac_target

        master_params: Dict[str, Any] = {
            "target_lufs": float(target_lufs),
            "target_tp": float(target_tp),
            "lossless_master_48k24": bool(lossless_48k24),
            "export_flac": True,
        }
        state = DSP_NODES.create("two_pass_loudnorm").process(ctx, state, master_params)

        final_mp3 = Path(state.get("output_mp3", mp3_target))
        final_flac = Path(state["output_flac"]) if state.get("output_flac") else None

        audit_targets: Dict[str, Any] = {
            "mix_path": final_mp3 if final_mp3.is_file() else (final_flac or final_mp3),
            "eval_wav": final_flac if (final_flac is not None and final_flac.is_file()) else None,
            "vocal_wav": state.get("vocal_wav"),
            "dry_vocal_wav": state.get("dry_vocal_wav"),
            "inst_wav": state.get("inst_wav"),
            "harmony_wav": state.get("harmony_wav"),
        }
        if mix_auditor_override is not None:
            mix_report = mix_auditor_override(ctx, audit_targets)
        else:
            mix_report = AUDITORS.create("mix_reference_auditor").audit(
                ctx,
                audit_targets,
                params={"target_lufs": float(target_lufs), "target_tp": float(target_tp)},
            )

        summary = {
            "status": "completed",
            "passed": bool(mix_report.get("passed", True)),
            "output_mp3": str(final_mp3) if final_mp3.is_file() else None,
            "output_flac": str(final_flac) if (final_flac is not None and final_flac.is_file()) else None,
            "lossless_48k24": bool(lossless_48k24),
            "double_track_applied": bool(has_dense_double),
            "manifest_path": str(self.manifest_path),
            "mix_audit": mix_report,
        }
        ctx.mix_audit_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    def run_all(
        self,
        source: Optional[str] = None,
        character_id: Optional[str] = None,
        *,
        lyrics: str = "",
        separator_name: str = "roformer_4stem",
        lang: LanguageCode = LanguageCode.ZH,
        global_pitch: int = 0,
        formant_shift_ratio: float = 1.0,
        force_soulx: bool = False,
        seeds_per_phrase: int = 2,
        song_style: str = "contrast",
        character_profile: Optional[Dict[str, Any]] = None,
        judge_mode: Optional[str] = None,
        judge_params: Optional[Dict[str, Any]] = None,
        output_flac: Optional[Path] = None,
        lossless_48k24: bool = True,
        separator_override: Optional[Callable[..., Any]] = None,
        profiler_override: Optional[Callable[..., Any]] = None,
        aligner_fn: Optional[Callable[..., Any]] = None,
        vad_fn: Optional[Callable[..., Any]] = None,
        converter_override: Optional[Callable[..., Path]] = None,
        auditor_fn: Optional[Callable[[PhraseSegment, CandidateTake], AuditScoreCard]] = None,
        heal_fn: Optional[Callable[[PhraseSegment, Dict[str, Any], int], CandidateTake]] = None,
        mix_auditor_override: Optional[Callable[[JobContext, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """串联 Stage 1 → 5，支持从已有 manifest.json 断点续跑与 awaiting_subagent_handoff 优雅暂停。"""
        if self.manifest_path.is_file():
            manifest = self.load_manifest()
        else:
            if not source or not character_id:
                raise ValueError("首次运行 run_all 必须提供 source 与 character_id（或先创建 manifest.json）")
            manifest = self.run_prep(
                source=source,
                character_id=character_id,
                lyrics=lyrics,
                separator_name=separator_name,
                lang=lang,
                global_pitch=global_pitch,
                separator_override=separator_override,
                profiler_override=profiler_override,
                aligner_fn=aligner_fn,
                vad_fn=vad_fn,
            )

        if any(p.guide_slice is None for p in manifest.phrases):
            manifest = self.run_guide(
                manifest,
                formant_shift_ratio=formant_shift_ratio,
                force_soulx=force_soulx,
            )

        manifest = self.run_convert(
            manifest,
            seeds_per_phrase=seeds_per_phrase,
            song_style=song_style,
            character_profile=character_profile,
            converter_override=converter_override,
        )

        manifest = self.run_audit_and_heal(
            manifest,
            auditor_fn=auditor_fn,
            heal_fn=heal_fn,
            character_profile=character_profile,
        )

        judge_res = self.run_judge(manifest, judge_mode=judge_mode, judge_params=judge_params)
        if judge_res.get("status") == "awaiting_subagent_handoff":
            return judge_res

        return self.run_mix(
            manifest,
            output_flac=output_flac,
            lossless_48k24=lossless_48k24,
            mix_auditor_override=mix_auditor_override,
        )
