#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/schema/manifest.py - CoverHarness v2.0 单句级状态机与总档案契约
"""

from __future__ import annotations

import os
import tempfile
from enum import Enum
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class LanguageCode(str, Enum):
    ZH = "zh"
    YUE = "yue"
    EN = "en"
    JA = "ja"


class AudioArtifact(BaseModel):
    """统一音频文件记录，强制带上采样率和哈希防错。"""

    uri: Path
    sample_rate: int = Field(default=44100, description="中间流程统一 44100Hz")
    channels: Literal[1, 2] = 1
    duration_ms: int
    sha256: str
    integrated_lufs: Optional[float] = None


class AuditScoreCard(BaseModel):
    """双层裁判成绩单（第一关 6 项硬排雷 + 第二关盲听优选）。"""

    speaker_similarity: float
    f0_rmse_cents: float
    octave_jump_spans: int
    roughness_bad_spans: int
    sibilance_crest_db: float
    silence_leak_rms_db: float
    judge_backend: Optional[Literal["subagent_handoff", "api_audio", "noop"]] = None
    judge_emotion_rank: Optional[int] = None
    judge_emotion_notes: Optional[str] = None
    passed: bool


class CandidateTake(BaseModel):
    """抽卡生成的一条候选音频。"""

    take_id: str
    cache_key: str
    backend: Literal["local_4060", "colab_l4", "colab_a100", "ssh_remote"]
    engine: Literal["rvc_applio", "yingmusic_svc", "seed_vc", "ddsp_reflow"]
    sub_persona: Literal["clean", "belt"]
    seed: int
    params: Dict[str, float | int | str | bool]
    artifact: AudioArtifact
    audit: Optional[AuditScoreCard] = None


class PhraseSegment(BaseModel):
    """按自然换气切出来的一句歌词。"""

    phrase_id: str
    core_start_ms: int
    core_end_ms: int
    pad_left_ms: int = 2000
    pad_right_ms: int = 2000
    lang: LanguageCode
    lyrics: str
    section_role: Literal["sparse_verse", "pre_chorus", "dense_chorus", "bridge"]
    f0_p50_hz: float
    f0_p95_hz: float
    energy_rms_db: float
    source_slice: AudioArtifact
    guide_slice: Optional[AudioArtifact] = None
    candidates: List[CandidateTake] = Field(default_factory=list)
    selected_take_id: Optional[str] = None
    double_track_take_id: Optional[str] = None


class AttemptRecord(BaseModel):
    """修改记录本：越改越差时自动撤回。"""

    attempt_seq: int
    phrase_id: str
    action_reason: str
    prev_best_take_id: Optional[str]
    new_take_id: str
    score_delta: float
    rolled_back: bool = False


class SongManifest(BaseModel):
    """整首歌的总档案。"""

    schema_version: Literal["2.0"] = "2.0"
    job_id: str
    character_id: str
    global_pitch_shift_semitones: int
    stems: Dict[Literal["lead_dry", "harmony_dry", "instrumental"], AudioArtifact]
    phrases: List[PhraseSegment]
    attempt_ledger: List[AttemptRecord] = Field(default_factory=list)

    def get_phrase(self, phrase_id: str) -> Optional[PhraseSegment]:
        for phrase in self.phrases:
            if phrase.phrase_id == phrase_id:
                return phrase
        return None

    def get_take(self, phrase_id: str, take_id: str) -> Optional[CandidateTake]:
        phrase = self.get_phrase(phrase_id)
        if phrase is None:
            return None
        for take in phrase.candidates:
            if take.take_id == take_id:
                return take
        return None

    def next_attempt_seq(self) -> int:
        if not self.attempt_ledger:
            return 1
        return max(rec.attempt_seq for rec in self.attempt_ledger) + 1


def load_manifest(path: Path) -> SongManifest:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Manifest 文件不存在: {p}")
    return SongManifest.model_validate_json(p.read_text(encoding="utf-8"))


def save_manifest(manifest: SongManifest, path: Path) -> Path:
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump_json(indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return p
