#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/blind.py - 零成本独立 Subagent 盲听门禁匿名切片打包器

提供确定性、防作弊的音频盲听切片能力：
  - 模式一 (single)：新歌首版盲审，自动按 song_profile.json 切出主歌/过渡/高潮 3 段 22s 轻量 MP3 + 同时间戳原曲基准。
  - 模式二 (ab_blind)：对比旧版 (--baseline) 迭代调优，使用 SystemRandom 随机洗牌脱敏为 track_A / track_B，
    剥离全部 metadata 标签，谜底单独存放在 clips_dir 之外的私有 blind_audit_key.json，彻底阻断盲听作弊与确认偏误。
"""

import json
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .env import resolve_ffmpeg


def _probe_duration_sec(audio_path: Path, ffprobe_bin: str) -> float:
    try:
        out = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            text=True,
        ).strip()
        return max(0.0, float(out))
    except Exception:
        import soundfile as sf

        info = sf.info(str(audio_path))
        return info.frames / float(info.samplerate) if info.samplerate > 0 else 0.0


def select_blind_audit_windows(
    song_profile: Optional[Dict[str, Any]],
    total_dur: float,
    clip_sec: float = 22.0,
) -> List[Tuple[str, float, float]]:
    """根据 song_profile.json 结构自动定位 3 个听感高危切片（主歌、主→副过渡、终极高潮）。"""
    eff_dur = max(1.0, float(total_dur))
    eff_clip = min(float(clip_sec), max(2.0, eff_dur * 0.45))

    if eff_dur <= eff_clip * 1.4:
        return [("01_full", 0.0, round(min(eff_dur, eff_clip), 2))]

    max_start = max(0.0, eff_dur - eff_clip)
    sections = ((song_profile or {}).get("structure") or {}).get("sections") or []
    phrases = ((song_profile or {}).get("phrase_routing_map") or {}).get("phrases") or []

    # 1. 主歌轻唱段 (01_verse)
    verse_start = min(max_start, max(4.0, eff_dur * 0.06))
    sparse_vocal = [s for s in sections if s.get("type") == "sparse" and s.get("has_vocal")]
    if sparse_vocal:
        s0 = float(sparse_vocal[0]["start_sec"])
        e0 = float(sparse_vocal[0]["end_sec"])
        first_p = float(phrases[0]["start_sec"]) if phrases else s0
        verse_start = max(s0, first_p + 4.0) if (e0 - first_p > eff_clip + 6.0) else max(s0, first_p)
        verse_start = min(verse_start, max(0.0, e0 - eff_clip))
    elif phrases:
        verse_start = float(phrases[0]["start_sec"])
    verse_start = max(0.0, min(max_start, verse_start))

    # 2. 主→副歌起爆过渡段 (02_transition)
    trans_start = min(max_start, eff_dur * 0.30)
    dense_vocal = [s for s in sections if s.get("type") == "dense" and s.get("has_vocal")]
    if sparse_vocal and dense_vocal:
        first_dense_s = float(dense_vocal[0]["start_sec"])
        # 若主歌后半段已有副歌预热（如距离 dense 起点前 15-30s），覆盖进过渡起爆区
        trans_start = max(verse_start + eff_clip * 0.5, first_dense_s - eff_clip * 0.85)
    elif dense_vocal:
        trans_start = float(dense_vocal[0]["start_sec"])
    trans_start = max(0.0, min(max_start, trans_start))

    # 3. 终极高潮爆发段 (03_climax)
    climax_start = min(max_start, eff_dur * 0.65)
    if dense_vocal:
        # 优先选择后半段最长的满编高潮段 55% 处（通常是最高音爆发句）
        main_dense = max(dense_vocal, key=lambda s: float(s["end_sec"]) - float(s["start_sec"]))
        d0, d1 = float(main_dense["start_sec"]), float(main_dense["end_sec"])
        climax_start = d0 + max(0.0, (d1 - d0 - eff_clip) * 0.62)
    climax_start = max(0.0, min(max_start, climax_start))

    return [
        ("01_verse", round(verse_start, 2), round(eff_clip, 2)),
        ("02_transition", round(trans_start, 2), round(eff_clip, 2)),
        ("03_climax", round(climax_start, 2), round(eff_clip, 2)),
    ]


def _resolve_character_ref_clips(
    job_root: Path,
    character: Optional[str] = None,
    max_refs: int = 3,
) -> Tuple[Optional[str], List[Tuple[str, Path]]]:
    """自动识别当前任务的目标角色，并挑选最具代表性的本尊真实参考干声（soft / default / belt / high）。"""
    char_name = str(character).strip() if character else ""
    if not char_name:
        for meta_name in ("recipe.json", "job_meta.json"):
            mp = job_root / meta_name
            if mp.is_file():
                try:
                    data = json.loads(mp.read_text(encoding="utf-8-sig"))
                    if isinstance(data, dict) and data.get("character"):
                        char_name = str(data["character"]).strip()
                        break
                except Exception:
                    continue
    if not char_name:
        return None, []

    try:
        from .character import load_character_profile, resolve_seedvc_ref

        prof = load_character_profile(char_name)
    except Exception:
        return char_name, []

    refs_map = prof.get("refs") if isinstance(prof.get("refs"), dict) else {}
    picked: List[Tuple[str, Path]] = []
    seen = set()
    priority = ("soft", "default", "belt", "high", "mid")
    for rk in priority:
        if len(picked) >= max_refs:
            break
        if refs_map and rk not in refs_map and rk != "default":
            continue
        try:
            rp = resolve_seedvc_ref(prof, ref_key=rk)
            if rp.is_file() and str(rp.resolve()) not in seen:
                seen.add(str(rp.resolve()))
                picked.append((rk, rp.resolve()))
        except Exception:
            continue
    return char_name, picked


def pack_blind_audit_clips(
    job_dir: Path,
    candidate_path: Path,
    baseline_path: Optional[Path] = None,
    orig_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    clip_sec: float = 22.0,
    bitrate: str = "192k",
    character: Optional[str] = None,
    include_char_refs: bool = True,
) -> Dict[str, Any]:
    """
    导出匿名脱敏盲听切片（支持单曲盲审 single 与随机洗牌 A/B 盲听 PK ab_blind）。
    默认同时导出目标角色 2-3 档真实本尊参考干声 (char_ref_*.mp3)，支持「听感耐听度 + 本尊像度」双轨盲审。
    """
    job_root = Path(job_dir).expanduser().resolve()
    cand_p = Path(candidate_path).expanduser().resolve()
    if not cand_p.is_file():
        raise FileNotFoundError(f"候选成品音频不存在: {cand_p}")

    base_p: Optional[Path] = None
    if baseline_path is not None:
        base_p = Path(baseline_path).expanduser().resolve()
        if not base_p.is_file():
            raise FileNotFoundError(f"基线对比音频不存在: {base_p}")

    orig_p: Optional[Path] = None
    if orig_path is not None:
        orig_p = Path(orig_path).expanduser().resolve()
    elif (job_root / "01_input.wav").is_file():
        orig_p = (job_root / "01_input.wav").resolve()

    ffmpeg_bin, ffprobe_bin = resolve_ffmpeg()
    total_dur = _probe_duration_sec(cand_p, ffprobe_bin)
    if base_p is not None:
        total_dur = min(total_dur, _probe_duration_sec(base_p, ffprobe_bin))
    if orig_p is not None and orig_p.is_file():
        total_dur = min(total_dur, _probe_duration_sec(orig_p, ffprobe_bin))

    song_profile: Optional[Dict[str, Any]] = None
    sp_path = job_root / "song_profile.json"
    if sp_path.is_file():
        try:
            song_profile = json.loads(sp_path.read_text(encoding="utf-8-sig"))
        except Exception:
            song_profile = None

    windows = select_blind_audit_windows(song_profile, total_dur=total_dur, clip_sec=clip_sec)

    clips_dir = Path(out_dir).expanduser().resolve() if out_dir else (job_root / "blind_audit_clips")
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in clips_dir.glob("*.mp3"):
        old.unlink()

    sources: List[Tuple[str, Path]] = []
    if orig_p is not None and orig_p.is_file():
        sources.append(("orig", orig_p))

    mapping: Dict[str, str] = {}
    if base_p is None:
        mode = "single"
        sources.append(("candidate", cand_p))
        mapping = {"candidate": str(cand_p)}
    else:
        mode = "ab_blind"
        rng = random.SystemRandom()
        pair = [("candidate", cand_p), ("baseline", base_p)]
        rng.shuffle(pair)
        sources.append(("track_A", pair[0][1]))
        sources.append(("track_B", pair[1][1]))
        mapping = {
            "track_A": {"role": pair[0][0], "path": str(pair[0][1])},
            "track_B": {"role": pair[1][0], "path": str(pair[1][1])},
        }

    blind_clips: Dict[str, List[str]] = {}
    for tag, src_p in sources:
        tag_files: List[str] = []
        for cname, ss, dur in windows:
            dst = clips_dir / f"{tag}_{cname}.mp3"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ss:.2f}",
                    "-t",
                    f"{dur:.2f}",
                    "-i",
                    str(src_p),
                    "-map_metadata",
                    "-1",
                    "-b:a",
                    bitrate,
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    str(dst),
                ],
                check=True,
            )
            tag_files.append(str(dst))
        blind_clips[tag] = tag_files

    # 自动导出目标角色本尊参考干声 (char_ref_*.mp3)，供盲听评委贴脸核验声纹像度
    char_ref_clips: Dict[str, str] = {}
    resolved_char: Optional[str] = None
    if include_char_refs:
        resolved_char, char_refs = _resolve_character_ref_clips(job_root, character=character, max_refs=3)
        for rk, rp in char_refs:
            dst = clips_dir / f"char_ref_{rk}.mp3"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-t",
                    "12.0",
                    "-i",
                    str(rp),
                    "-map_metadata",
                    "-1",
                    "-b:a",
                    bitrate,
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    str(dst),
                ],
                check=True,
            )
            char_ref_clips[rk] = str(dst)

    # 谜底严格存放在 clips_dir 之外的父工作目录，确保盲听子代理不会误读谜底
    secret_key_path = job_root / "blind_audit_key.json"
    key_payload = {
        "mode": mode,
        "character": resolved_char,
        "clips_dir": str(clips_dir),
        "windows": [{"name": n, "start_sec": s, "duration_sec": d} for n, s, d in windows],
        "mapping": mapping,
    }
    secret_key_path.write_text(json.dumps(key_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "mode": mode,
        "character": resolved_char,
        "clips_dir": str(clips_dir),
        "secret_key_path": str(secret_key_path),
        "windows": key_payload["windows"],
        "blind_clips": blind_clips,
        "character_refs": char_ref_clips,
    }
