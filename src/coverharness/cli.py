#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/cli.py - CoverHarness v2.0 统一 CLI 入口

全局参数（仅在子命令实际执行时生效，import 与 --help 零副作用）:
  --config PATH     指定 coverharness.toml 配置文件
  --profile PATH    指定 profile_*.toml 预设档

v2.0 子命令:
  - run             : 全自动状态机主循环（Stage 1→5，支持断点续跑与 Subagent 握手暂停）
  - prep            : Stage 1 音源获取、四轨分离与可选切句落盘 manifest.json
  - guide           : Stage 2 源声 44.1kHz 直通预处理（日语硬跳过 SoulX）
  - convert         : Stage 3 支持 --manifest 批量抽卡或旧 --recipe 全曲转换
  - audit           : Stage 4a 6 项硬排雷门禁（支持 --manifest 或旧 --stage）
  - judge           : Stage 4b 主观盲听裁判（--action auto|pack|commit，支持文件握手）
  - mix             : Stage 5 支持 --manifest 48k24bit 无损母带或旧 --recipe 混音
  - train           : Stage 0 自动洗数据 / clean KLM 5.0→4.9 回退 / belt YingMusic / epoch 横评
  - list-plugins    : 列出全部 7 大插件注册表与可用角色

兼容子命令:
  - analyze | init-recipe | profile-character | extract-refs | blind-pack
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .converters.stitch import apply_convert_span_overrides, build_pitch_schedule, patch_audio_span
from .core.orchestrator import CoverHarnessOrchestrator
from .interfaces import JobContext
from .judges.blind_packer import pack_blind_audit_clips
from .registry import (
    ANALYZERS,
    AUDITORS,
    CONVERTERS,
    DSP_NODES,
    JUDGES,
    RUNTIME_BACKENDS,
    SEPARATORS,
)
from .schema.character import (
    extract_character_refs,
    list_characters,
    load_character_profile,
    profile_character_audio,
)
from .schema.config import CoverHarnessConfig, apply_runtime_env, load_config, set_config
from .schema.manifest import LanguageCode, load_manifest, save_manifest
from .schema.recipe import (
    build_recipe_template,
    load_recipe,
    save_recipe,
    validate_convert_recipe,
    validate_mix_recipe,
)
from .separators.roformer_4stem import acquire_source_audio, build_blended_clean_vocals
from .utils.audio import log_banner, resolve_ffmpeg, sanitize_filename


def _activate_config(args: argparse.Namespace) -> CoverHarnessConfig:
    """仅在命令真正执行时加载配置并应用运行时环境副作用。"""
    cfg_path = Path(args.config) if getattr(args, "config", None) else None
    prof_path = Path(args.profile) if getattr(args, "profile", None) else None
    cfg = load_config(config_path=cfg_path, profile_path=prof_path)
    set_config(cfg)
    apply_runtime_env(cfg)
    return cfg


def _make_ctx(
    job_dir: Path,
    character: Optional[str] = None,
    song_title: str = "",
    config: Optional[CoverHarnessConfig] = None,
) -> JobContext:
    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg(config)
    job_dir = job_dir.expanduser().resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    meta_file = job_dir / "job_meta.json"
    meta: Dict[str, Any] = {}
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
        except Exception:
            meta = {}
    title = song_title or meta.get("song_title") or job_dir.name
    char = character or meta.get("character")
    return JobContext(
        job_dir=job_dir,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        character=char,
        song_title=title,
        metadata=meta,
        config=config,
    )


def _save_job_meta(ctx: JobContext) -> None:
    meta = {
        **ctx.metadata,
        "song_title": ctx.song_title,
        "character": ctx.character,
        "job_dir": str(ctx.job_dir),
    }
    (ctx.job_dir / "job_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _resolve_manifest_path(args: argparse.Namespace) -> Path:
    if getattr(args, "manifest", None):
        return Path(args.manifest).expanduser().resolve()
    if getattr(args, "job_dir", None):
        return (Path(args.job_dir).expanduser().resolve() / "manifest.json")
    raise ValueError("必须提供 --manifest 或 --job-dir")


def _load_lyrics_text(args: argparse.Namespace) -> str:
    if getattr(args, "lyrics_file", None):
        return Path(args.lyrics_file).expanduser().read_text(encoding="utf-8")
    return str(getattr(args, "lyrics", "") or "")


def cmd_list_plugins(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)
    models_dir = cfg._resolve_path(cfg.paths.models_dir)
    info = {
        "characters": list_characters(models_dir=models_dir),
        "runtime_backends": RUNTIME_BACKENDS.describe_all(),
        "separators": SEPARATORS.describe_all(),
        "analyzers": ANALYZERS.describe_all(),
        "converters": CONVERTERS.describe_all(),
        "dsp_nodes": DSP_NODES.describe_all(),
        "auditors": AUDITORS.describe_all(),
        "judges": JUDGES.describe_all(),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)
    ws_dir = cfg._resolve_path(cfg.paths.workspace_dir)
    if args.job_dir:
        job_dir = Path(args.job_dir).expanduser().resolve()
    else:
        tag = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_dir = ws_dir / tag

    source = " ".join(args.source).strip() if args.source else None
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)
    lang = LanguageCode(str(args.lang).strip().lower())
    out_flac = Path(args.output).expanduser().resolve() if args.output else None
    res = orch.run_all(
        source=source,
        character_id=args.character,
        lyrics=_load_lyrics_text(args),
        separator_name=args.separator,
        lang=lang,
        global_pitch=int(args.global_pitch),
        formant_shift_ratio=float(args.formant_shift_ratio),
        force_soulx=bool(args.force_soulx),
        seeds_per_phrase=int(args.seeds),
        song_style=str(args.song_style),
        judge_mode=args.judge_mode,
        output_flac=out_flac,
        lossless_48k24=not bool(args.no_48k24),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_prep(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)
    ws_dir = cfg._resolve_path(cfg.paths.workspace_dir)
    source = " ".join(args.source).strip()
    if args.job_dir:
        job_dir = Path(args.job_dir).expanduser().resolve()
    else:
        tag = f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        job_dir = ws_dir / tag

    if args.character and bool(getattr(args, "emit_manifest", True)):
        orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)
        lang = LanguageCode(str(args.lang).strip().lower())
        manifest = orch.run_prep(
            source=source,
            character_id=args.character,
            lyrics=_load_lyrics_text(args),
            separator_name=args.separator,
            lang=lang,
            global_pitch=int(args.global_pitch),
            preview=bool(args.preview),
            dereverb_blend=float(args.dereverb_blend),
            dereverb_echo=bool(getattr(args, "dereverb_echo", False)),
            debleed_inst=bool(getattr(args, "debleed_inst", False)),
            extract_aspiration=bool(getattr(args, "extract_aspiration", False)),
        )
        print(
            json.dumps(
                {
                    "status": "completed",
                    "job_dir": str(job_dir),
                    "manifest_path": str(orch.manifest_path),
                    "phrase_count": len(manifest.phrases),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    ctx = _make_ctx(job_dir, character=args.character, config=cfg)
    acquire_source_audio(source=source, ctx=ctx, preview=args.preview)
    sep = SEPARATORS.create(args.separator)
    sep.separate(
        ctx,
        {
            "dereverb_blend": args.dereverb_blend,
            "dereverb_echo": bool(getattr(args, "dereverb_echo", False)),
            "debleed_inst": bool(getattr(args, "debleed_inst", False)),
            "extract_aspiration": bool(getattr(args, "extract_aspiration", False)),
        },
    )
    sep_rep = AUDITORS.create("separation_auditor").audit(ctx, {})
    sep_audit_path = ctx.job_dir / "separation_audit.json"
    sep_audit_path.write_text(json.dumps(sep_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    ctx.metadata["separation_audit"] = sep_rep
    _save_job_meta(ctx)
    status_str = "PASS" if sep_rep.get("passed", True) else f"WARNING ({len(sep_rep.get('warnings', []))} 条)"
    print(f"[*] 分轨质检 ({status_str}) -> {sep_audit_path.name}")
    for w in sep_rep.get("warnings", []):
        print(f"    [!] {w}")
    print(f"\n[OK] Stage 1 (prep) 完成 | job_dir = {ctx.job_dir}")


def cmd_guide(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)
    manifest_path = _resolve_manifest_path(args)
    manifest = load_manifest(manifest_path)
    orch = CoverHarnessOrchestrator(config=cfg, job_dir=manifest_path.parent)
    manifest = orch.run_guide(
        manifest,
        formant_shift_ratio=float(args.formant_shift_ratio),
        force_soulx=bool(args.force_soulx),
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "manifest_path": str(manifest_path),
                "phrase_count": len(manifest.phrases),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)
    ctx = _make_ctx(Path(args.job_dir), character=args.character, config=cfg)
    char_profile = load_character_profile(args.character) if args.character else None

    plugin_names = [p.strip() for p in args.analyzers.split(",") if p.strip()]
    sep_audit = ctx.metadata.get("separation_audit")
    sep_audit_file = ctx.job_dir / "separation_audit.json"
    if sep_audit is None and sep_audit_file.is_file():
        try:
            sep_audit = json.loads(sep_audit_file.read_text(encoding="utf-8"))
        except Exception:
            sep_audit = None

    merged: Dict[str, Any] = {
        "job_dir": str(ctx.job_dir),
        "song_title": ctx.song_title,
        "character": args.character,
        "source_quality": ctx.metadata.get("source_quality") or (
            sep_audit.get("metrics", {}).get("source_quality") if isinstance(sep_audit, dict) else None
        ),
        "separation_audit": (
            {"passed": sep_audit.get("passed"), "warnings": sep_audit.get("warnings"), "metrics": sep_audit.get("metrics")}
            if isinstance(sep_audit, dict)
            else None
        ),
        "character_profile": (
            {
                "display_name": char_profile.get("display_name"),
                "vocal_range": char_profile.get("vocal_range"),
                "acoustic_traits": char_profile.get("acoustic_traits"),
                "refs": char_profile.get("refs"),
                "available_engines": char_profile.get("available_engines"),
                "acoustic_profile": char_profile.get("acoustic_profile"),
            }
            if char_profile
            else None
        ),
    }
    for pname in plugin_names:
        analyzer = ANALYZERS.create(pname)
        res = analyzer.analyze(ctx, character_profile=char_profile)
        merged.update(res)

    char_ap = (char_profile or {}).get("acoustic_profile")
    if isinstance(char_ap, dict) and char_ap.get("measured"):
        song_eff = (merged.get("effort_profile") or {}).get("overall") or {}
        delta_info: Dict[str, Any] = {}
        if char_ap.get("formant_centroid_hz") and song_eff.get("formant_centroid_hz"):
            delta_info["formant_centroid_delta_hz"] = round(
                float(char_ap["formant_centroid_hz"]) - float(song_eff["formant_centroid_hz"]), 1
            )
        if char_ap.get("spectral_tilt_db_per_oct") is not None and song_eff.get("spectral_tilt_db_per_oct") is not None:
            delta_info["spectral_tilt_delta_db_per_oct"] = round(
                float(char_ap["spectral_tilt_db_per_oct"]) - float(song_eff["spectral_tilt_db_per_oct"]), 2
            )
        refs_prof = char_ap.get("refs_profile") or {}
        by_sec_eff = (merged.get("effort_profile") or {}).get("by_section") or {}
        sec_pitches = merged.get("section_pitch_profiles") or []
        if isinstance(refs_prof, dict) and refs_prof and by_sec_eff:
            from .analyzers.features import match_ref_for_acoustic_features

            rec_refs: Dict[str, str] = {}
            for stype, seff in by_sec_eff.items():
                if not isinstance(seff, dict) or not seff.get("measured"):
                    continue
                p50_list = [
                    float(sp["projected_p10_hz"] + sp["projected_p90_hz"]) * 0.5
                    for sp in sec_pitches
                    if sp.get("type") == stype and sp.get("projected_p10_hz") and sp.get("projected_p90_hz")
                ]
                p90_list = [
                    float(sp["projected_p90_hz"])
                    for sp in sec_pitches
                    if sp.get("type") == stype and sp.get("projected_p90_hz")
                ]
                sec_p50 = sum(p50_list) / len(p50_list) if p50_list else 0.0
                sec_p90 = max(p90_list) if p90_list else 0.0
                m = match_ref_for_acoustic_features(
                    target_f0_p50_hz=sec_p50,
                    target_f0_p90_hz=sec_p90,
                    h1_h2_db=float(seff.get("h1_h2_db", 3.0)),
                    spectral_tilt_db_per_oct=float(seff.get("spectral_tilt_db_per_oct", -6.0)),
                    refs_profile=refs_prof,
                )
                if m.get("ref_key"):
                    rec_refs[stype] = str(m["ref_key"])
            if rec_refs:
                delta_info["recommended_ref_by_section"] = rec_refs
        if delta_info:
            merged["character_vs_song_delta"] = delta_info

    ctx.song_profile_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    _save_job_meta(ctx)
    log_banner("Stage 1c [歌曲全维度声学体检完成]")
    print(f"[OK] 体检报告已写入: {ctx.song_profile_path}")
    print(json.dumps(merged, ensure_ascii=False, indent=2))


def cmd_init_recipe(args: argparse.Namespace) -> None:
    _activate_config(args)
    tpl = build_recipe_template(character=args.character, engine=args.engine)
    out = Path(args.out) if args.out else (Path(args.job_dir) / "recipe.json")
    save_recipe(tpl, out)
    print(f"[OK] Recipe 模板已生成: {out}")


def cmd_profile_character(args: argparse.Namespace) -> None:
    _activate_config(args)
    char_dir = Path(args.char_dir) if args.char_dir else None
    ap = profile_character_audio(character=args.character, char_dir=char_dir, save=not args.dry_run)
    log_banner(f"角色声学建档完成: {args.character} ({'dry-run' if args.dry_run else '已写入 metadata.json'})")
    print(json.dumps(ap, ensure_ascii=False, indent=2))


def cmd_extract_refs(args: argparse.Namespace) -> None:
    _activate_config(args)
    char_dir = Path(args.char_dir) if args.char_dir else None
    res = extract_character_refs(
        character=args.character,
        input_dir=Path(args.input_dir),
        char_dir=char_dir,
        clip_sec=float(args.clip_sec),
        step_sec=float(args.step_sec),
        save=not args.dry_run,
    )
    log_banner(f"角色四象限参考干声提取完成: {args.character} ({'dry-run' if args.dry_run else '已导出并建档'})")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def _run_vocal_audits(
    ctx: JobContext,
    converted_wav: Path,
    source_wav: Path,
    auditor_names: List[str],
    character_profile: Optional[Dict[str, Any]] = None,
    pitch: int = 0,
    pitch_schedule: Optional[List[Dict[str, Any]]] = None,
    engine: Optional[str] = None,
    convert_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    reports: Dict[str, Any] = {}
    all_passed = True
    all_warnings: List[str] = []
    all_hints: List[Dict[str, Any]] = []
    eff_engine = engine or (str(convert_cfg.get("engine", "")) if isinstance(convert_cfg, dict) else "")
    for name in auditor_names:
        auditor = AUDITORS.create(name)
        rep = auditor.audit(
            ctx,
            {
                "converted_wav": converted_wav,
                "source_wav": source_wav,
                "character_profile": character_profile,
                "pitch": pitch,
                "pitch_schedule": pitch_schedule or [],
                "engine": eff_engine,
                "convert_cfg": convert_cfg or {},
            },
        )
        reports[name] = rep
        if not rep.get("passed", True):
            all_passed = False
        all_warnings.extend(rep.get("warnings", []))
        all_hints.extend(rep.get("repair_hints", []))

    summary = {"passed": all_passed, "warnings": all_warnings, "repair_hints": all_hints, "reports": reports}
    ctx.vocal_audit_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def cmd_convert(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)

    # v2.0 Manifest 批量抽卡路径
    if args.manifest:
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = load_manifest(manifest_path)
        orch = CoverHarnessOrchestrator(config=cfg, job_dir=manifest_path.parent)
        manifest = orch.run_convert(
            manifest,
            seeds_per_phrase=int(args.seeds),
            song_style=str(args.song_style),
        )
        print(
            json.dumps(
                {
                    "status": "completed",
                    "manifest_path": str(manifest_path),
                    "phrase_count": len(manifest.phrases),
                    "candidate_count": sum(len(p.candidates) for p in manifest.phrases),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not args.job_dir or not args.recipe:
        raise ValueError("convert 子命令必须提供 --manifest 或 (--job-dir 与 --recipe)")

    recipe = load_recipe(Path(args.recipe))
    validate_convert_recipe(recipe)
    character = recipe["character"]
    ctx = _make_ctx(Path(args.job_dir), character=character, song_title=recipe.get("song_title", ""), config=cfg)
    char_profile = load_character_profile(character)

    conv_cfg = recipe["convert"]
    engine_name = conv_cfg["engine"]
    converter = CONVERTERS.create(engine_name)

    sections: Optional[List[Dict[str, Any]]] = None
    if ctx.song_profile_path.is_file():
        prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
        sections = prof.get("structure", {}).get("sections")

    dereverb_blend = float(conv_cfg.get("dereverb_blend", 0.85))
    pre_gate_enabled = bool(conv_cfg.get("pre_gate_enabled", False))
    pre_gate_threshold = float(conv_cfg.get("pre_gate_threshold", 0.015))
    src_for_vc = ctx.job_dir / "clean_vocals_for_vc.wav"
    if (ctx.job_dir / "dereverb_raw.wav").is_file() or ctx.vocals_wav.is_file():
        build_blended_clean_vocals(
            ctx,
            dereverb_blend=dereverb_blend,
            out_wav=src_for_vc,
            pre_gate_enabled=pre_gate_enabled,
            pre_gate_threshold=pre_gate_threshold,
        )
    else:
        src_for_vc = ctx.clean_vocals_wav

    out_vocal = ctx.job_dir / "converted_vocals.wav"
    converter.convert(
        ctx=ctx,
        source_wav=src_for_vc,
        output_wav=out_vocal,
        character_profile=char_profile,
        convert_cfg=conv_cfg,
        sections=sections,
    )

    if conv_cfg.get("span_overrides"):
        apply_convert_span_overrides(
            ctx=ctx,
            source_wav=src_for_vc,
            base_converted_wav=out_vocal,
            character_profile=char_profile,
            convert_cfg=conv_cfg,
        )

    if conv_cfg.get("convert_harmony") and ctx.backing_vocals_wav.is_file() and ctx.backing_vocals_wav.stat().st_size > 10000:
        print("[*] 已启用和声轨同步转换 -> converted_harmony.wav")
        harm_cfg = {**conv_cfg, "section_overrides": {}, "span_overrides": []}
        converter.convert(
            ctx=ctx,
            source_wav=ctx.backing_vocals_wav,
            output_wav=ctx.job_dir / "converted_harmony.wav",
            character_profile=char_profile,
            convert_cfg=harm_cfg,
            sections=None,
        )

    auditor_names = recipe.get("audit", {}).get(
        "vocal_auditors",
        ["vocal_artifact_auditor", "vocal_roughness_auditor", "pitch_f0_auditor", "speaker_similarity_auditor"],
    )
    pitch_schedule = build_pitch_schedule(conv_cfg, sections=sections)
    audit_summary = _run_vocal_audits(
        ctx,
        out_vocal,
        src_for_vc,
        auditor_names,
        character_profile=char_profile,
        pitch=int(conv_cfg.get("pitch", 0)),
        pitch_schedule=pitch_schedule,
        engine=engine_name,
        convert_cfg=conv_cfg,
    )
    log_banner(f"Stage 2 干声质检结果: {'PASS' if audit_summary['passed'] else 'WARNING !'}")
    print(json.dumps(audit_summary, ensure_ascii=False, indent=2))


def _run_vocal_chain(
    ctx: JobContext,
    vocal_wav: Path,
    chain_cfg: List[Dict[str, Any]],
    step_offset: int = 0,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {"vocal_wav": vocal_wav}
    for idx, node_cfg in enumerate(chain_cfg):
        if not node_cfg.get("enabled", True):
            print(f"[*] [DSP 跳过] {node_cfg['node']} (enabled=False)")
            continue
        node = DSP_NODES.create(node_cfg["node"])
        state["_step_idx"] = step_offset + idx + 1
        state = node.process(ctx, state, node_cfg.get("params", {}))
    return state


def _merge_chain_overrides(
    base_chain: List[Dict[str, Any]],
    node_overrides: Dict[str, Any],
) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for item in base_chain:
        name = item["node"]
        ov = node_overrides.get(name)
        if isinstance(ov, dict):
            new_item = dict(item)
            if "enabled" in ov:
                new_item["enabled"] = ov["enabled"]
            base_p = dict(item.get("params") or {})
            ov_p = ov.get("params") if isinstance(ov.get("params"), dict) else {k: v for k, v in ov.items() if k != "enabled"}
            base_p.update(ov_p)
            new_item["params"] = base_p
            merged.append(new_item)
        else:
            merged.append(item)
    return merged


def _crossfade_vocal_sections(
    base_wav: Path,
    override_wavs: Dict[str, Path],
    sections: List[Dict[str, Any]],
    out_wav: Path,
    crossfade_sec: float = 1.5,
) -> Path:
    import numpy as np
    import soundfile as sf

    base_y, sr = sf.read(str(base_wav), dtype="float32")
    if base_y.ndim == 1:
        base_y = np.stack([base_y, base_y], axis=1)
    n = base_y.shape[0]
    res = base_y.copy()
    cf = max(1, int(round(sr * crossfade_sec)))

    loaded: Dict[str, Any] = {}
    for st, wp in override_wavs.items():
        y, _ = sf.read(str(wp), dtype="float32")
        if y.ndim == 1:
            y = np.stack([y, y], axis=1)
        if y.shape[0] < n:
            y = np.vstack([y, np.zeros((n - y.shape[0], y.shape[1]), dtype=np.float32)])
        loaded[st] = y[:n, : base_y.shape[1]]

    for sec in sections:
        st = sec.get("type")
        if st not in loaded:
            continue
        s0 = max(0, int(round(float(sec["start_sec"]) * sr)))
        s1 = min(n, int(round(float(sec["end_sec"]) * sr)))
        if s1 <= s0:
            continue
        mask = np.ones(s1 - s0, dtype=np.float32)
        f_len = min(cf, (s1 - s0) // 4)
        if f_len > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, f_len, dtype=np.float32)))
            if s0 > 0:
                mask[:f_len] = ramp
            if s1 < n:
                mask[-f_len:] = ramp[::-1]
        m = mask[:, None]
        res[s0:s1] = res[s0:s1] * (1.0 - m) + loaded[st][s0:s1] * m

    sf.write(str(out_wav), res.astype(np.float32), sr, subtype="FLOAT")
    return out_wav


def cmd_mix(args: argparse.Namespace) -> None:
    cfg = _activate_config(args)

    # v2.0 Manifest 48k24bit FLAC 母带交付路径
    if args.manifest:
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = load_manifest(manifest_path)
        orch = CoverHarnessOrchestrator(config=cfg, job_dir=manifest_path.parent)
        out_flac = Path(args.output).expanduser().resolve() if args.output else None
        summary = orch.run_mix(
            manifest,
            output_flac=out_flac,
            lossless_48k24=not bool(args.no_48k24),
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if not args.job_dir or not args.recipe:
        raise ValueError("mix 子命令必须提供 --manifest 或 (--job-dir 与 --recipe)")

    output_dir = cfg._resolve_path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recipe = load_recipe(Path(args.recipe))
    validate_mix_recipe(recipe)
    character = recipe["character"]
    ctx = _make_ctx(Path(args.job_dir), character=character, song_title=recipe.get("song_title", ""), config=cfg)

    mix_cfg = recipe["mix"]
    conv_cfg = recipe.get("convert", {})
    vocal_wav = ctx.job_dir / "converted_vocals.wav"
    if not vocal_wav.is_file():
        raise FileNotFoundError(f"未找到转换后干声: {vocal_wav}，请先运行 convert 阶段")

    harm_cfg = mix_cfg.get("harmony") or {}
    harm_source = str(harm_cfg.get("source", "auto")).lower()
    harmony_wav: Optional[Path] = None
    cand_conv_harm = ctx.job_dir / "converted_harmony.wav"

    if harm_source == "none":
        harmony_wav = None
        use_pure_inst = True
    elif harm_source == "converted":
        harmony_wav = cand_conv_harm if cand_conv_harm.is_file() else None
        use_pure_inst = True
    elif harm_source == "original":
        harmony_wav = ctx.backing_vocals_wav if ctx.backing_vocals_wav.is_file() else None
        use_pure_inst = True
    else:
        if conv_cfg.get("convert_harmony") and cand_conv_harm.is_file():
            harmony_wav = cand_conv_harm
        use_pure_inst = bool(mix_cfg.get("use_pure_instrumental", False)) or (harmony_wav is not None) or (
            abs(int(conv_cfg.get("pitch", 0))) >= 6
        )

    inst_wav = (
        ctx.instrumental_base_wav
        if (use_pure_inst and ctx.instrumental_base_wav.is_file())
        else (ctx.instrumental_wav if ctx.instrumental_wav.is_file() else ctx.instrumental_base_wav)
    )

    log_banner("Stage 3 [声明式 DSP 混音与母带导出]")

    base_chain_state = _run_vocal_chain(ctx, vocal_wav, mix_cfg["vocal_chain"], step_offset=0)
    base_vocal_out = Path(base_chain_state["vocal_wav"])
    base_dry_out: Optional[Path] = (
        Path(base_chain_state["dry_vocal_wav"]) if base_chain_state.get("dry_vocal_wav") else None
    )
    mix_overrides = mix_cfg.get("section_overrides") or {}
    sections: List[Dict[str, Any]] = []
    if mix_overrides and ctx.song_profile_path.is_file():
        prof = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
        sections = prof.get("structure", {}).get("sections", [])

    if mix_overrides and sections:
        active_types = {s.get("type") for s in sections}
        override_wavs: Dict[str, Path] = {}
        override_dry_wavs: Dict[str, Path] = {}
        offset = 20
        for st, node_ov in mix_overrides.items():
            if st not in active_types or not isinstance(node_ov, dict):
                continue
            print(f"[*] [分段混音覆盖: {st}]")
            ov_chain = _merge_chain_overrides(mix_cfg["vocal_chain"], node_ov)
            ov_state = _run_vocal_chain(ctx, vocal_wav, ov_chain, step_offset=offset)
            override_wavs[st] = Path(ov_state["vocal_wav"])
            if ov_state.get("dry_vocal_wav"):
                override_dry_wavs[st] = Path(ov_state["dry_vocal_wav"])
            offset += 20
        if override_wavs:
            blended_vocal = ctx.job_dir / "dsp_section_blended_vocal.wav"
            final_vocal = _crossfade_vocal_sections(base_vocal_out, override_wavs, sections, blended_vocal)
            if base_dry_out and override_dry_wavs:
                blended_dry = ctx.job_dir / "dsp_section_blended_dry_vocal.wav"
                final_dry_vocal: Optional[Path] = _crossfade_vocal_sections(
                    base_dry_out, override_dry_wavs, sections, blended_dry
                )
            else:
                final_dry_vocal = base_dry_out
            print(f"[*] [分段混音拼接] 已完成 {list(override_wavs.keys())} 1.5s 平滑交叉淡化")
        else:
            final_vocal = base_vocal_out
            final_dry_vocal = base_dry_out
    else:
        final_vocal = base_vocal_out
        final_dry_vocal = base_dry_out

    mix_span_overrides = mix_cfg.get("span_overrides") or []
    if mix_span_overrides:
        import soundfile as sf

        fv_y, fv_sr = sf.read(str(final_vocal), dtype="float32")
        fd_y = None
        if final_dry_vocal and Path(final_dry_vocal).is_file():
            fd_y, _ = sf.read(str(final_dry_vocal), dtype="float32")
        span_offset = 120
        for idx_sp, sp in enumerate(mix_span_overrides):
            if not isinstance(sp, dict) or not isinstance(sp.get("nodes"), dict):
                continue
            s_sec = float(sp["start_sec"])
            e_sec = float(sp["end_sec"])
            cf_sec = float(sp.get("crossfade_ms", 300.0)) / 1000.0
            print(f"[*] [局部混音覆盖 #{idx_sp + 1}] {s_sec:.2f}s~{e_sec:.2f}s (cf={cf_sec * 1000:.0f}ms)")
            sp_chain = _merge_chain_overrides(mix_cfg["vocal_chain"], sp["nodes"])
            sp_state = _run_vocal_chain(ctx, vocal_wav, sp_chain, step_offset=span_offset)
            span_offset += 20
            py, _ = sf.read(str(sp_state["vocal_wav"]), dtype="float32")
            fv_y = patch_audio_span(fv_y, py, fv_sr, s_sec, e_sec, crossfade_sec=cf_sec, patch_is_full_track=True)
            if fd_y is not None and sp_state.get("dry_vocal_wav") and Path(sp_state["dry_vocal_wav"]).is_file():
                pdy, _ = sf.read(str(sp_state["dry_vocal_wav"]), dtype="float32")
                fd_y = patch_audio_span(fd_y, pdy, fv_sr, s_sec, e_sec, crossfade_sec=cf_sec, patch_is_full_track=True)
        final_vocal = ctx.job_dir / "dsp_span_patched_vocal.wav"
        sf.write(str(final_vocal), fv_y.astype("float32"), fv_sr, subtype="FLOAT")
        if fd_y is not None:
            final_dry_vocal = ctx.job_dir / "dsp_span_patched_dry_vocal.wav"
            sf.write(str(final_dry_vocal), fd_y.astype("float32"), fv_sr, subtype="FLOAT")

    state: Dict[str, Any] = {
        "vocal_wav": final_vocal,
        "dry_vocal_wav": final_dry_vocal,
        "inst_wav": inst_wav,
        "harmony_wav": harmony_wav,
    }

    balance_cfg = dict(mix_cfg["balance"])
    inst_pitch = int(conv_cfg.get("inst_pitch", 0))
    if inst_pitch != 0:
        preserve_drums = bool(balance_cfg.get("preserve_drums", conv_cfg.get("preserve_drums", False)))
        pitch_backend = str(balance_cfg.get("inst_pitch_backend", conv_cfg.get("inst_pitch_backend", "pedalboard")))
        state = DSP_NODES.create("inst_pitch_shift").process(
            ctx,
            state,
            {"semitones": inst_pitch, "preserve_drums": preserve_drums, "backend": pitch_backend},
        )
        if (
            harm_source == "original"
            and harmony_wav is not None
            and bool(harm_cfg.get("pitch_shift_with_inst", True))
        ):
            import soundfile as sf
            from .dsp.mix_nodes import _pitch_shift_array

            h_shifted_path = ctx.job_dir / f"backing_vocals_pitch_{inst_pitch:+d}.wav"
            if not (h_shifted_path.is_file() and h_shifted_path.stat().st_size > 10000):
                hy_orig, hsr = sf.read(str(harmony_wav), dtype="float32")
                hy_sh = _pitch_shift_array(hy_orig, hsr, inst_pitch, backend=pitch_backend)
                sf.write(str(h_shifted_path), hy_sh, hsr, subtype="FLOAT")
            state["harmony_wav"] = h_shifted_path

    if harm_cfg:
        if "gain_db" in harm_cfg:
            balance_cfg["harmony_gain_db"] = float(harm_cfg["gain_db"])
        balance_cfg["harmony_cfg"] = harm_cfg

    if balance_cfg.get("vi_match_enabled", False):
        vi_params: Dict[str, Any] = {
            "brightness_offset_db": float(balance_cfg.get("vi_brightness_offset_db", 0.0)),
            "max_adj_db": float(balance_cfg.get("vi_max_adj_db", 3.5)),
        }
        if "vi_match_wet_reference" in balance_cfg:
            vi_params["match_wet_reference"] = bool(balance_cfg["vi_match_wet_reference"])
        if "vi_max_window_sec" in balance_cfg:
            vi_params["max_window_sec"] = float(balance_cfg["vi_max_window_sec"])
        state = DSP_NODES.create("section_vi_matcher").process(
            ctx,
            {**state, "_step_idx": 90},
            vi_params,
        )

    if str(balance_cfg.get("sidechain_mode", "")).lower() in ("multiband_ms", "erb_ms", "spectral_unmask"):
        state = DSP_NODES.create("spectral_pocket_mix").process(ctx, state, balance_cfg)
    else:
        state = DSP_NODES.create("sidechain_mix").process(ctx, state, balance_cfg)

    master_cfg = mix_cfg["master"]
    title_clean = sanitize_filename(recipe.get("song_title") or ctx.song_title)
    suffix = sanitize_filename(master_cfg.get("output_suffix", "")) if master_cfg.get("output_suffix") else ""
    out_name = f"{title_clean}_{character}" + (f"_{suffix}" if suffix else "") + ".mp3"
    state["output_mp3"] = Path(args.output).expanduser().resolve() if args.output else (output_dir / out_name)
    state = DSP_NODES.create("two_pass_loudnorm").process(ctx, state, master_cfg)

    output_mp3 = Path(state["output_mp3"])
    output_flac = state.get("output_flac")
    print(f"[OK] 成品导出完成: {output_mp3} ({output_mp3.stat().st_size / (1024*1024):.2f} MB)")
    if output_flac and Path(output_flac).is_file():
        print(f"[OK] 无损母带导出: {output_flac} ({Path(output_flac).stat().st_size / (1024*1024):.2f} MB)")

    auditor_names = recipe.get("audit", {}).get("mix_auditors", ["mix_reference_auditor"])
    mix_char_profile = None
    try:
        mix_char_profile = load_character_profile(character)
    except FileNotFoundError:
        mix_char_profile = None
    reports: Dict[str, Any] = {}
    all_passed = True
    all_warnings: List[str] = []
    all_hints: List[Dict[str, Any]] = []
    effective_harm_source = (
        harm_source
        if harm_source in ("none", "converted", "original")
        else ("converted" if harmony_wav is not None else ("none" if use_pure_inst else "embedded_in_inst"))
    )
    for name in auditor_names:
        auditor = AUDITORS.create(name)
        rep = auditor.audit(
            ctx,
            {
                "mix_path": output_mp3,
                "eval_wav": output_flac if (output_flac and Path(output_flac).is_file()) else None,
                "vocal_wav": state.get("vocal_wav"),
                "dry_vocal_wav": state.get("dry_vocal_wav"),
                "inst_wav": state.get("inst_wav"),
                "carved_inst_wav": state.get("carved_inst_wav"),
                "harmony_wav": state.get("harmony_wav")
                if effective_harm_source != "embedded_in_inst"
                else (ctx.backing_vocals_wav if ctx.backing_vocals_wav.is_file() else None),
                "harmony_source": effective_harm_source,
                "harmony_gain_db": float(balance_cfg.get("harmony_gain_db", -8.0))
                if effective_harm_source != "embedded_in_inst"
                else -2.5,
                "harmony_cfg": harm_cfg if isinstance(harm_cfg, dict) else {},
                "vocal_gain_db": float(balance_cfg.get("vocal_gain_db", 0.0)),
                "inst_gain_db": float(balance_cfg.get("inst_gain_db", 0.0)),
                "character_profile": mix_char_profile,
                "convert_cfg": conv_cfg if isinstance(conv_cfg, dict) else {},
                "engine": str(conv_cfg.get("engine", "")) if isinstance(conv_cfg, dict) else "",
            },
            params={"target_lufs": master_cfg.get("target_lufs", -14.0), "target_tp": master_cfg.get("target_tp", -1.0)},
        )
        reports[name] = rep
        if not rep.get("passed", True):
            all_passed = False
        all_warnings.extend(rep.get("warnings", []))
        all_hints.extend(rep.get("repair_hints", []))

    summary = {
        "passed": all_passed,
        "output_mp3": str(output_mp3),
        "output_flac": str(output_flac) if output_flac else None,
        "warnings": all_warnings,
        "repair_hints": all_hints,
        "reports": reports,
    }
    ctx.mix_audit_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log_banner(f"Stage 4 成品验收结果: {'PASS' if all_passed else 'WARNING !'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_audit(args: argparse.Namespace) -> None:
    """Stage 4 独立质检子命令：支持 --manifest 6 项排雷或旧版 prep/convert/mix/all 验收。"""
    cfg = _activate_config(args)

    if args.manifest:
        manifest_path = Path(args.manifest).expanduser().resolve()
        manifest = load_manifest(manifest_path)
        orch = CoverHarnessOrchestrator(config=cfg, job_dir=manifest_path.parent)
        manifest = orch.run_audit_and_heal(manifest)
        summary = {
            "status": "completed",
            "manifest_path": str(manifest_path),
            "phrases": [
                {
                    "phrase_id": p.phrase_id,
                    "candidate_count": len(p.candidates),
                    "passed_count": sum(1 for c in p.candidates if c.audit and c.audit.passed),
                }
                for p in manifest.phrases
            ],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if not args.job_dir:
        raise ValueError("audit 子命令必须提供 --manifest 或 --job-dir")

    recipe: Optional[Dict[str, Any]] = load_recipe(Path(args.recipe)) if args.recipe else None
    char_name = args.character or (recipe.get("character") if recipe else None)
    ctx = _make_ctx(Path(args.job_dir), character=char_name, config=cfg)
    char_profile = None
    if ctx.character:
        try:
            char_profile = load_character_profile(ctx.character)
        except FileNotFoundError:
            char_profile = None

    stage = str(args.stage).lower()
    results: Dict[str, Any] = {}

    if stage in ("prep", "all"):
        sep_rep = AUDITORS.create("separation_auditor").audit(ctx, {})
        (ctx.job_dir / "separation_audit.json").write_text(
            json.dumps(sep_rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        results["prep"] = sep_rep

    if stage in ("convert", "all"):
        conv_wav = ctx.job_dir / "converted_vocals.wav"
        src_wav = ctx.job_dir / "clean_vocals_for_vc.wav"
        if not src_wav.is_file():
            src_wav = ctx.clean_vocals_wav
        if not conv_wav.is_file():
            raise FileNotFoundError(f"未找到转换干声: {conv_wav}")
        vocal_auditors = (
            recipe.get("audit", {}).get("vocal_auditors")
            if recipe
            else ["vocal_artifact_auditor", "vocal_roughness_auditor", "pitch_f0_auditor", "speaker_similarity_auditor"]
        )
        pitch = int(recipe.get("convert", {}).get("pitch", 0)) if recipe else 0
        conv_cfg_a = recipe.get("convert", {}) if recipe else {}
        results["convert"] = _run_vocal_audits(
            ctx,
            conv_wav,
            src_wav,
            list(vocal_auditors),
            character_profile=char_profile,
            pitch=pitch,
            engine=str(conv_cfg_a.get("engine", "")) if isinstance(conv_cfg_a, dict) else None,
            convert_cfg=conv_cfg_a if isinstance(conv_cfg_a, dict) else None,
        )

    if stage in ("mix", "all"):
        mix_path: Optional[Path] = Path(args.mix_path).expanduser().resolve() if args.mix_path else None
        if mix_path is None and ctx.mix_audit_path.is_file():
            prev = json.loads(ctx.mix_audit_path.read_text(encoding="utf-8"))
            if prev.get("output_mp3") and Path(prev["output_mp3"]).is_file():
                mix_path = Path(prev["output_mp3"])
        if mix_path is None or not mix_path.is_file():
            raise FileNotFoundError("未找到待验收成品音频，请通过 --mix-path 指定输出 MP3/FLAC 路径")

        mix_auditors = (
            recipe.get("audit", {}).get("mix_auditors", ["mix_reference_auditor"])
            if recipe
            else ["mix_reference_auditor"]
        )
        master_cfg = (recipe.get("mix", {}).get("master") or {}) if recipe else {}
        balance_cfg = (recipe.get("mix", {}).get("balance") or {}) if recipe else {}
        reports: Dict[str, Any] = {}
        all_passed = True
        all_warnings: List[str] = []
        conv_cfg_m = (recipe.get("convert") or {}) if recipe else {}
        harm_cfg_m = (recipe.get("mix", {}).get("harmony") or {}) if recipe else {}
        harm_src_m = str(harm_cfg_m.get("source", "auto")).lower()
        harm_wav_m: Optional[Path] = None
        if harm_src_m == "original" and ctx.backing_vocals_wav.is_file():
            harm_wav_m = ctx.backing_vocals_wav
        elif harm_src_m == "converted" and (ctx.job_dir / "converted_harmony.wav").is_file():
            harm_wav_m = ctx.job_dir / "converted_harmony.wav"
        for name in mix_auditors:
            rep = AUDITORS.create(name).audit(
                ctx,
                {
                    "mix_path": mix_path,
                    "eval_wav": mix_path if mix_path.suffix.lower() in (".wav", ".flac") else None,
                    "harmony_wav": harm_wav_m,
                    "harmony_source": harm_src_m,
                    "harmony_gain_db": float(harm_cfg_m.get("gain_db", balance_cfg.get("harmony_gain_db", -8.0))),
                    "harmony_cfg": harm_cfg_m if isinstance(harm_cfg_m, dict) else {},
                    "vocal_gain_db": float(balance_cfg.get("vocal_gain_db", 0.0)),
                    "inst_gain_db": float(balance_cfg.get("inst_gain_db", 0.0)),
                    "character_profile": char_profile,
                    "convert_cfg": conv_cfg_m if isinstance(conv_cfg_m, dict) else {},
                    "engine": str(conv_cfg_m.get("engine", "")) if isinstance(conv_cfg_m, dict) else "",
                },
                params={
                    "target_lufs": master_cfg.get("target_lufs", -14.0),
                    "target_tp": master_cfg.get("target_tp", -1.0),
                },
            )
            reports[name] = rep
            if not rep.get("passed", True):
                all_passed = False
            all_warnings.extend(rep.get("warnings", []))
        mix_summary = {
            "passed": all_passed,
            "output_mp3": str(mix_path),
            "warnings": all_warnings,
            "reports": reports,
        }
        ctx.mix_audit_path.write_text(json.dumps(mix_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        results["mix"] = mix_summary

    log_banner(f"Stage 4 独立验收完成 (stage={stage})")
    print(json.dumps(results, ensure_ascii=False, indent=2))


def cmd_judge(args: argparse.Namespace) -> None:
    """Stage 4b 主观盲听裁判子命令：支持 auto | pack | commit 三种握手动作。"""
    cfg = _activate_config(args)
    manifest_path = _resolve_manifest_path(args)
    manifest = load_manifest(manifest_path)
    action = str(args.action).strip().lower()
    mode = str(args.mode or cfg.judge.mode or "subagent_handoff").strip().lower()
    job_dir = manifest_path.parent
    ctx = _make_ctx(job_dir, character=manifest.character_id, config=cfg)

    target_phrases = [manifest.get_phrase(args.phrase_id)] if args.phrase_id else list(manifest.phrases)
    target_phrases = [p for p in target_phrases if p is not None]
    if args.phrase_id and not target_phrases:
        raise ValueError(f"Manifest 中未找到乐句: {args.phrase_id}")

    if action == "auto":
        orch = CoverHarnessOrchestrator(config=cfg, job_dir=job_dir)
        res = orch.run_judge(manifest, judge_mode=mode, judge_params={"audio_format": args.audio_format})
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    judge = JUDGES.create("subagent_handoff" if action in ("pack", "commit") else mode)
    results: List[Dict[str, Any]] = []
    for phrase in target_phrases:
        eligible = [c for c in phrase.candidates if c.audit is None or c.audit.passed]
        if not eligible:
            continue
        if action == "pack":
            blind_dir = Path(args.blind_dir).expanduser().resolve() if args.blind_dir else None
            packed = judge.pack(
                ctx=ctx,
                phrase=phrase,
                candidates=eligible,
                audio_format=args.audio_format,
                blind_dir=blind_dir,
                bitrate=args.bitrate,
            )
            results.append(packed)
        elif action == "commit":
            key_path = (
                Path(args.key).expanduser().resolve()
                if args.key
                else (job_dir / "blind_keys" / f"{phrase.phrase_id}_blind_key.json").resolve()
            )
            verdict_path = (
                Path(args.verdict).expanduser().resolve()
                if args.verdict
                else (job_dir / "blind_handoff" / phrase.phrase_id / "verdict.json").resolve()
            )
            committed = judge.commit(key_path=key_path, verdict_path=verdict_path, phrase=phrase)
            results.append(committed)

    if action == "commit":
        save_manifest(manifest, manifest_path)

    print(
        json.dumps(
            {
                "status": "completed",
                "action": action,
                "manifest_path": str(manifest_path),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_train(args: argparse.Namespace) -> None:
    """Stage 0 全自动角色炼丹编排（wash | clean | belt | select-epoch）。"""
    from .core.trainer import wash_character_dataset

    cfg = _activate_config(args)
    action = str(args.action).strip().lower()
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (
        cfg._resolve_path(cfg.paths.models_dir) / args.character
    )

    if action == "wash":
        if not args.raw_dir:
            raise ValueError("train --action wash 必须提供 --raw-dir")
        res = wash_character_dataset(
            raw_dir=Path(args.raw_dir).expanduser().resolve(),
            out_dir=out_dir,
            target_sr=int(args.target_sr),
            min_dur_sec=float(args.min_dur_sec),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    # 其他训练动作需要 GPU 后端支持
    runtime_name = cfg.runtime.train_and_separate
    payload = {
        "status": "requires_runtime_backend",
        "action": action,
        "character": args.character,
        "runtime_backend": runtime_name,
        "output_dir": str(out_dir),
        "training_config": cfg.training.model_dump(),
        "message": (
            f"请通过 RUNTIME_BACKENDS.create('{runtime_name}').submit(...) "
            f"或调用 coverharness.core.trainer 对应函数注入 _train_fn / _eval_fn 执行 {action}。"
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_blind_pack(args: argparse.Namespace) -> None:
    _activate_config(args)
    res = pack_blind_audit_clips(
        job_dir=Path(args.job_dir),
        candidate_path=Path(args.candidate),
        baseline_path=Path(args.baseline) if args.baseline else None,
        orig_path=Path(args.orig) if args.orig else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        clip_sec=float(args.clip_sec),
        bitrate=str(args.bitrate),
        character=args.character,
        include_char_refs=not bool(args.no_char_refs),
    )
    log_banner(f"Stage 4b 盲听门禁匿名切片打包完成 (mode={res['mode']})")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coverharness",
        description="CoverHarness v2.0 全自动可插拔 AI 翻唱流水线",
    )
    parser.add_argument("--config", default=None, help="指定 coverharness.toml 配置文件路径")
    parser.add_argument("--profile", default=None, help="指定 profile_lite.toml / profile_pro.toml 预设档路径")
    sub = parser.add_subparsers(dest="command", required=True)

    # list-plugins
    p_list = sub.add_parser("list-plugins", help="列出全部 7 大注册表已注册插件与可用角色")
    p_list.set_defaults(func=cmd_list_plugins)

    # run (v2.0 full loop)
    p_run = sub.add_parser("run", help="运行全自动状态机闭环 (Stage 1→5，支持断点续跑)")
    p_run.add_argument("--source", nargs="+", default=None, help="首次运行时必填：音源 URL / 本地音频路径")
    p_run.add_argument("--character", default=None, help="首次运行时必填：目标角色 ID")
    p_run.add_argument("--job-dir", default=None, help="工作目录（包含 manifest.json 时自动续跑）")
    p_run.add_argument("--lyrics", default="", help="可选歌词文本")
    p_run.add_argument("--lyrics-file", default=None, help="可选歌词文件路径")
    p_run.add_argument("--lang", default="zh", choices=[c.value for c in LanguageCode], help="歌曲语种")
    p_run.add_argument("--separator", default="roformer_4stem", help="分轨插件名")
    p_run.add_argument("--global-pitch", type=int, default=0, help="全局移调半音数")
    p_run.add_argument("--formant-shift-ratio", type=float, default=1.0, help="源声共振峰补偿比")
    p_run.add_argument("--force-soulx", action="store_true", help="对非日语乐句强制启用 SoulX 洗白")
    p_run.add_argument("--seeds", type=int, default=2, help="每句每引擎抽卡 Seed 数")
    p_run.add_argument("--song-style", default="contrast", help="路由曲风 (contrast / rock_high_energy)")
    p_run.add_argument("--judge-mode", default=None, help="覆盖盲听裁判插件名 (subagent_handoff / api_audio / noop)")
    p_run.add_argument("--output", default=None, help="自定义输出 FLAC 母带路径")
    p_run.add_argument("--no-48k24", action="store_true", help="关闭 48kHz/24-bit FLAC 母带重采样")
    p_run.set_defaults(func=cmd_run)

    # prep
    p_prep = sub.add_parser("prep", help="Stage 1: 音源获取、四轨分离与可选切句 -> manifest.json")
    p_prep.add_argument("--source", required=True, nargs="+", help="URL / 抖音口令 / 本地音频路径")
    p_prep.add_argument("--job-dir", default=None, help="指定工作目录（省略则自动在 workspace/ 下创建）")
    p_prep.add_argument("--character", default=None, help="目标角色 ID（提供时自动生成 manifest.json）")
    p_prep.add_argument("--lyrics", default="", help="可选歌词文本")
    p_prep.add_argument("--lyrics-file", default=None, help="可选歌词文件路径")
    p_prep.add_argument("--lang", default="zh", choices=[c.value for c in LanguageCode], help="歌曲语种")
    p_prep.add_argument("--global-pitch", type=int, default=0, help="全局移调半音数")
    p_prep.add_argument("--separator", default="roformer_4stem", help="分轨插件名（默认 roformer_4stem）")
    p_prep.add_argument("--dereverb-blend", type=float, default=0.85, help="初始去混响融合比例")
    p_prep.add_argument("--dereverb-echo", action="store_true", help="启用去混响+去回声二合一 RoFormer 模型")
    p_prep.add_argument("--debleed-inst", action="store_true", help="对纯伴奏轨执行二次去原唱残留 (Debleed)")
    p_prep.add_argument("--extract-aspiration", action="store_true", help="剥离人声气口轨 aspiration.wav")
    p_prep.add_argument("--preview", action="store_true", help="仅截取 45s~75s 30秒片段")
    p_prep.set_defaults(func=cmd_prep)

    # guide
    p_guide = sub.add_parser("guide", help="Stage 2: 源声 44.1kHz 直通预处理（日语硬跳过 SoulX）")
    p_guide.add_argument("--manifest", default=None, help="manifest.json 路径")
    p_guide.add_argument("--job-dir", default=None, help="包含 manifest.json 的工作目录")
    p_guide.add_argument("--formant-shift-ratio", type=float, default=1.0, help="共振峰补偿比")
    p_guide.add_argument("--force-soulx", action="store_true", help="对非日语乐句强制调用 SoulX-Singer 洗白")
    p_guide.set_defaults(func=cmd_guide)

    # convert (supports v2.0 --manifest and legacy --recipe)
    p_conv = sub.add_parser("convert", help="Stage 3: 批量抽卡 (--manifest) 或按旧 recipe.json 转换")
    p_conv.add_argument("--manifest", default=None, help="v2.0 manifest.json 路径（批量抽卡）")
    p_conv.add_argument("--seeds", type=int, default=2, help="Manifest 模式下每句每引擎抽卡 Seed 数")
    p_conv.add_argument("--song-style", default="contrast", help="Manifest 模式曲风路由")
    p_conv.add_argument("--job-dir", default=None, help="旧版工作目录")
    p_conv.add_argument("--recipe", default=None, help="旧版 recipe.json 路径")
    p_conv.set_defaults(func=cmd_convert)

    # audit (supports v2.0 --manifest and legacy --stage)
    p_aud = sub.add_parser("audit", help="Stage 4a: 6 项硬排雷门禁 (--manifest 或旧版 --stage)")
    p_aud.add_argument("--manifest", default=None, help="v2.0 manifest.json 路径")
    p_aud.add_argument("--job-dir", default=None, help="工作目录")
    p_aud.add_argument("--stage", default="all", choices=["prep", "convert", "mix", "all"], help="旧版质检阶段")
    p_aud.add_argument("--recipe", default=None, help="可选 recipe.json 路径")
    p_aud.add_argument("--character", default=None, help="可选角色名")
    p_aud.add_argument("--mix-path", default=None, help="成品 MP3/FLAC 路径")
    p_aud.set_defaults(func=cmd_audit)

    # judge (v2.0 Subagent handoff)
    p_judge = sub.add_parser("judge", help="Stage 4b: 主观盲听优选裁判（auto / pack / commit）")
    p_judge.add_argument("--manifest", default=None, help="manifest.json 路径")
    p_judge.add_argument("--job-dir", default=None, help="包含 manifest.json 的工作目录")
    p_judge.add_argument("--action", default="auto", choices=["auto", "pack", "commit"], help="握手动作")
    p_judge.add_argument("--mode", default=None, help="裁判插件名 (subagent_handoff / api_audio / noop)")
    p_judge.add_argument("--phrase-id", default=None, help="仅处理指定 phrase_id")
    p_judge.add_argument("--blind-dir", default=None, help="pack 动作指定盲听目录")
    p_judge.add_argument("--key", default=None, help="commit 动作指定 blind_key.json 路径")
    p_judge.add_argument("--verdict", default=None, help="commit 动作指定 verdict.json 路径")
    p_judge.add_argument("--audio-format", default="mp3", choices=["mp3", "wav"], help="盲听导出格式")
    p_judge.add_argument("--bitrate", default="192k", help="盲听 MP3 统一码率")
    p_judge.set_defaults(func=cmd_judge)

    # mix (supports v2.0 --manifest and legacy --recipe)
    p_mix = sub.add_parser("mix", help="Stage 5: 48k24bit 母带交付 (--manifest) 或旧版 recipe.json 混音")
    p_mix.add_argument("--manifest", default=None, help="v2.0 manifest.json 路径")
    p_mix.add_argument("--no-48k24", action="store_true", help="Manifest 模式下关闭 48kHz/24-bit FLAC 重采样")
    p_mix.add_argument("--job-dir", default=None, help="旧版工作目录")
    p_mix.add_argument("--recipe", default=None, help="旧版 recipe.json 路径")
    p_mix.add_argument("--output", default=None, help="自定义输出 FLAC/MP3 路径")
    p_mix.set_defaults(func=cmd_mix)

    # train (Stage 0)
    p_train = sub.add_parser("train", help="Stage 0: 自动洗数据 / clean KLM 5.0→4.9 回退 / belt 微调 / 最优 epoch")
    p_train.add_argument("--character", required=True, help="目标角色 ID")
    p_train.add_argument(
        "--action",
        default="wash",
        choices=["wash", "clean", "belt", "select-epoch"],
        help="炼丹阶段动作",
    )
    p_train.add_argument("--raw-dir", default=None, help="原始干声目录（wash 动作必填）")
    p_train.add_argument("--output-dir", default=None, help="输出目录（默认 models/<character>）")
    p_train.add_argument("--target-sr", type=int, default=44100, help="清洗后统一采样率")
    p_train.add_argument("--min-dur-sec", type=float, default=1.5, help="最小保留切片时长（秒）")
    p_train.set_defaults(func=cmd_train)

    # Legacy compatibility subcommands
    p_an = sub.add_parser("analyze", help="[兼容] Stage 1c: 歌曲全维度声学体检 -> song_profile.json")
    p_an.add_argument("--job-dir", required=True, help="Stage 1 工作目录")
    p_an.add_argument("--character", default=None, help="目标角色名")
    p_an.add_argument("--analyzers", default="acoustic_profiler", help="逗号分隔的分析器插件列表")
    p_an.set_defaults(func=cmd_analyze)

    p_tpl = sub.add_parser("init-recipe", help="[兼容] 生成一份结构化 recipe.json 模板")
    p_tpl.add_argument("--character", required=True, help="目标角色名")
    p_tpl.add_argument("--engine", default="rvc_applio", help="转换引擎插件名")
    p_tpl.add_argument("--job-dir", default=".", help="输出目录")
    p_tpl.add_argument("--out", default=None, help="指定输出路径")
    p_tpl.set_defaults(func=cmd_init_recipe)

    p_pc = sub.add_parser("profile-character", help="[兼容] 扫描角色参考干声生成声学画像并写入 metadata.json")
    p_pc.add_argument("--character", required=True, help="目标角色名")
    p_pc.add_argument("--char-dir", default=None, help="可选自定义角色目录")
    p_pc.add_argument("--dry-run", action="store_true", help="仅打印建档结果，不写回 metadata.json")
    p_pc.set_defaults(func=cmd_profile_character)

    p_er = sub.add_parser("extract-refs", help="[兼容] 按四象限自动切分角色五档参考干声并建档")
    p_er.add_argument("--character", required=True, help="目标角色名")
    p_er.add_argument("--input-dir", required=True, help="已分离干声目录或纯人声音频目录")
    p_er.add_argument("--char-dir", default=None, help="可选自定义角色输出目录")
    p_er.add_argument("--clip-sec", type=float, default=10.0, help="单条参考干声时长（秒）")
    p_er.add_argument("--step-sec", type=float, default=2.0, help="滑窗扫描步长（秒）")
    p_er.add_argument("--dry-run", action="store_true", help="仅预览筛选结果，不写出文件")
    p_er.set_defaults(func=cmd_extract_refs)

    p_bp = sub.add_parser("blind-pack", help="[兼容] 导出零元数据脱敏盲听切片（支持单曲盲审与随机 A/B PK）")
    p_bp.add_argument("--job-dir", required=True, help="工作目录")
    p_bp.add_argument("--candidate", required=True, help="新生成的候选成品路径")
    p_bp.add_argument("--baseline", default=None, help="可选基线旧版成品路径")
    p_bp.add_argument("--orig", default=None, help="可选原曲参考音频路径")
    p_bp.add_argument("--out-dir", default=None, help="可选匿名切片输出目录")
    p_bp.add_argument("--clip-sec", type=float, default=22.0, help="单段盲听切片时长（秒）")
    p_bp.add_argument("--bitrate", default="192k", help="统一导出码率")
    p_bp.add_argument("--character", default=None, help="可选目标角色名")
    p_bp.add_argument("--no-char-refs", action="store_true", help="跳过导出角色本尊参考干声")
    p_bp.set_defaults(func=cmd_blind_pack)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
