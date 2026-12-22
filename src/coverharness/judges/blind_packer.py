#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/judges/blind_packer.py - 防作弊 N-way 随机洗牌与去标签盲听打包器

兼容保留旧 blind.py 的整曲盲审窗口选择与切片导出能力，并新增 v2.0 单句级
N-way 随机洗牌打包（pack_phrase_candidates）与谜底反查提交（commit_blind_verdict）。
所有盲听谜底文件严格写入 blind_dir 之外，杜绝标签与元数据泄露。
"""

from __future__ import annotations

import json
import os
import random
import shutil
import string
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from ..schema.manifest import CandidateTake, PhraseSegment
from ..utils.audio import resolve_ffmpeg


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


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


def _resolve_usable_ffmpeg(ffmpeg_bin: Optional[str] = None) -> Optional[str]:
    if ffmpeg_bin:
        cand = str(ffmpeg_bin).strip()
        if Path(cand).is_file():
            return str(Path(cand).resolve())
        found = shutil.which(cand)
        if found:
            return found
        return None
    try:
        ff_bin, _fp_bin = resolve_ffmpeg()
        return ff_bin if (Path(ff_bin).is_file() or shutil.which(ff_bin)) else None
    except Exception:
        return None


def _export_clean_wav(src_path: Path, dst_path: Path) -> None:
    import soundfile as sf

    data, sr = sf.read(str(src_path), dtype="float32", always_2d=False)
    sf.write(str(dst_path), data, int(sr), format="WAV", subtype="FLOAT")


def _export_clean_mp3(src_path: Path, dst_path: Path, ffmpeg_bin: str, bitrate: str) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-map_metadata",
            "-1",
            "-vn",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-b:a",
            str(bitrate),
            str(dst_path),
        ],
        check=True,
    )


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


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
        trans_start = max(verse_start + eff_clip * 0.5, first_dense_s - eff_clip * 0.85)
    elif dense_vocal:
        trans_start = float(dense_vocal[0]["start_sec"])
    trans_start = max(0.0, min(max_start, trans_start))

    # 3. 终极高潮爆发段 (03_climax)
    climax_start = min(max_start, eff_dur * 0.65)
    if dense_vocal:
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
        for meta_name in ("manifest.json", "recipe.json", "job_meta.json"):
            mp = job_root / meta_name
            if mp.is_file():
                try:
                    data = json.loads(mp.read_text(encoding="utf-8-sig"))
                    if isinstance(data, dict):
                        val = data.get("character") or data.get("character_id")
                        if val:
                            char_name = str(val).strip()
                            break
                except Exception:
                    continue
    if not char_name:
        return None, []

    try:
        from ..schema.character import load_character_profile, resolve_seedvc_ref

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

    mapping: Dict[str, Any] = {}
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
    _atomic_write_json(secret_key_path, key_payload)

    return {
        "mode": mode,
        "character": resolved_char,
        "clips_dir": str(clips_dir),
        "secret_key_path": str(secret_key_path),
        "windows": key_payload["windows"],
        "blind_clips": blind_clips,
        "character_refs": char_ref_clips,
    }


def pack_phrase_candidates(
    job_dir: Path,
    phrase: PhraseSegment,
    candidates: List[CandidateTake],
    blind_dir: Optional[Path] = None,
    audio_format: Literal["mp3", "wav"] = "mp3",
    ffmpeg_bin: Optional[str] = None,
    bitrate: str = "192k",
) -> Dict[str, Any]:
    """
    单句级 N-way 防作弊随机洗牌与去标签打包器。
    使用 SystemRandom 打乱顺序并分配 track_A..track_Z，剥离一切音频 metadata；
    谜底严格写入 blind_dir 之外的 <job_dir>/blind_keys/<phrase_id>_blind_key.json。
    """
    if not candidates:
        raise ValueError(f"乐句 {phrase.phrase_id} 至少需要 1 条候选才能打包盲听")
    if len(candidates) > len(string.ascii_uppercase):
        raise ValueError(
            f"单句盲听最多支持 {len(string.ascii_uppercase)} 条候选（track_A..track_Z），收到 {len(candidates)} 条"
        )
    if audio_format not in ("mp3", "wav"):
        raise ValueError(f"不支持的 blind 音频格式: {audio_format!r}（仅支持 'mp3' 或 'wav'）")

    job_root = Path(job_dir).expanduser().resolve()
    target_blind_dir = (
        Path(blind_dir).expanduser().resolve()
        if blind_dir is not None
        else (job_root / "blind_handoff" / phrase.phrase_id).resolve()
    )
    key_path = (job_root / "blind_keys" / f"{phrase.phrase_id}_blind_key.json").resolve()
    if target_blind_dir == key_path.parent or _is_within(key_path, target_blind_dir):
        raise ValueError(
            f"安全违例：谜底文件 {key_path} 必须严格位于 blind_dir ({target_blind_dir}) 之外"
        )

    for cand in candidates:
        src_p = Path(cand.artifact.uri).expanduser().resolve()
        if not src_p.is_file():
            raise FileNotFoundError(f"候选音频文件不存在 ({cand.take_id}): {src_p}")

    shuffled = list(candidates)
    random.SystemRandom().shuffle(shuffled)

    usable_ffmpeg = _resolve_usable_ffmpeg(ffmpeg_bin) if audio_format == "mp3" else None
    actual_format: Literal["mp3", "wav"] = "mp3" if (audio_format == "mp3" and usable_ffmpeg is not None) else "wav"

    target_blind_dir.mkdir(parents=True, exist_ok=True)
    for old_ext in ("*.mp3", "*.wav"):
        for old_file in target_blind_dir.glob(old_ext):
            if old_file.name.startswith("track_"):
                old_file.unlink()

    tracks: Dict[str, str] = {}
    labels: List[str] = []
    mapping: Dict[str, Dict[str, Any]] = {}

    for idx, cand in enumerate(shuffled):
        label = f"track_{string.ascii_uppercase[idx]}"
        src_p = Path(cand.artifact.uri).expanduser().resolve()
        dst_p = (target_blind_dir / f"{label}.{actual_format}").resolve()
        if actual_format == "mp3" and usable_ffmpeg is not None:
            _export_clean_mp3(src_p, dst_p, ffmpeg_bin=usable_ffmpeg, bitrate=bitrate)
        else:
            _export_clean_wav(src_p, dst_p)

        labels.append(label)
        tracks[label] = str(dst_p)
        mapping[label] = {
            "take_id": cand.take_id,
            "engine": cand.engine,
            "seed": int(cand.seed),
        }

    key_payload = {
        "phrase_id": phrase.phrase_id,
        "blind_dir": str(target_blind_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mapping": mapping,
    }
    _atomic_write_json(key_path, key_payload)

    return {
        "phrase_id": phrase.phrase_id,
        "blind_dir": str(target_blind_dir),
        "key_path": str(key_path),
        "tracks": tracks,
        "labels": labels,
    }


def commit_blind_verdict(
    key_path: Path,
    verdict: Dict[str, Any],
    *,
    phrase: Optional[PhraseSegment] = None,
    judge_backend: Optional[Literal["subagent_handoff", "api_audio", "noop"]] = None,
) -> Dict[str, Any]:
    """
    校验匿名盲听裁决结果并通过 blind_key.json 反查真实 take_id。
    可选传入 phrase 与 judge_backend 以同步写回 selected_take_id / double_track_take_id 及 AuditScoreCard。
    """
    kp = Path(key_path).expanduser().resolve()
    if not kp.is_file():
        raise FileNotFoundError(f"盲听谜底文件不存在: {kp}")
    if not isinstance(verdict, dict):
        raise ValueError("verdict 必须为 JSON 对象字典")

    key_data = json.loads(kp.read_text(encoding="utf-8"))
    mapping = key_data.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"无效的 blind_key.json（缺少非空 mapping）: {kp}")

    selected_label = verdict.get("selected_label")
    if not isinstance(selected_label, str) or selected_label not in mapping:
        valid_labels = ", ".join(sorted(mapping.keys()))
        raise ValueError(
            f"非法的 selected_label={selected_label!r}。合法匿名标签: {valid_labels}"
        )
    selected_take_id = str(mapping[selected_label]["take_id"])

    double_track_take_id: Optional[str] = None
    double_label = verdict.get("double_track_label")
    if double_label is not None and double_label != "":
        if not isinstance(double_label, str) or double_label not in mapping:
            valid_labels = ", ".join(sorted(mapping.keys()))
            raise ValueError(
                f"非法的 double_track_label={double_label!r}。合法匿名标签: {valid_labels}"
            )
        double_track_take_id = str(mapping[double_label]["take_id"])

    raw_rankings = verdict.get("rankings")
    resolved_rankings: List[Dict[str, Any]] = []
    if raw_rankings is not None:
        if not isinstance(raw_rankings, list):
            raise ValueError("verdict.rankings 必须为列表")
        for idx, item in enumerate(raw_rankings):
            if not isinstance(item, dict):
                raise ValueError(f"verdict.rankings[{idx}] 必须为字典")
            lbl = item.get("label")
            if not isinstance(lbl, str) or lbl not in mapping:
                valid_labels = ", ".join(sorted(mapping.keys()))
                raise ValueError(
                    f"verdict.rankings[{idx}] 包含非法 label={lbl!r}。合法匿名标签: {valid_labels}"
                )
            rank_val = int(item["rank"]) if item.get("rank") is not None else (idx + 1)
            notes_val = str(item.get("notes", "")) if item.get("notes") is not None else ""
            resolved_rankings.append(
                {
                    "take_id": str(mapping[lbl]["take_id"]),
                    "rank": rank_val,
                    "notes": notes_val,
                }
            )

    if phrase is not None:
        phrase.selected_take_id = selected_take_id
        phrase.double_track_take_id = double_track_take_id
        rank_by_take = {entry["take_id"]: entry for entry in resolved_rankings}
        for cand in phrase.candidates:
            if cand.audit is None:
                continue
            entry = rank_by_take.get(cand.take_id)
            if entry is not None:
                cand.audit.judge_emotion_rank = entry["rank"]
                cand.audit.judge_emotion_notes = entry["notes"]
                if judge_backend is not None:
                    cand.audit.judge_backend = judge_backend
            elif cand.take_id == selected_take_id and judge_backend is not None:
                cand.audit.judge_backend = judge_backend
                if cand.audit.judge_emotion_rank is None:
                    cand.audit.judge_emotion_rank = 1

    return {
        "phrase_id": str(key_data["phrase_id"]),
        "selected_take_id": selected_take_id,
        "double_track_take_id": double_track_take_id,
        "rankings": resolved_rankings,
    }
