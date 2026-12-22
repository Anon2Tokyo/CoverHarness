#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/judges/subagent_handoff.py - 面向 Antigravity / Claude Code 的独立 Subagent 盲听握手裁判
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from ..interfaces import JobContext, JudgePlugin
from ..registry import JUDGES
from ..schema.manifest import CandidateTake, PhraseSegment
from .blind_packer import _atomic_write_json, commit_blind_verdict, pack_phrase_candidates


@JUDGES.register("subagent_handoff")
class SubagentHandoffJudge(JudgePlugin):
    """独立上下文多模态 Subagent 匿名盲听文件握手裁判（默认推荐，不绑死任何 API）。"""

    plugin_name = "subagent_handoff"
    description = "独立上下文多模态 Subagent 匿名盲听文件握手裁判（pack → verdict.json → commit）"

    def pack(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        candidates: List[CandidateTake],
        audio_format: Literal["mp3", "wav"] = "mp3",
        blind_dir: Optional[Path] = None,
        bitrate: str = "192k",
    ) -> Dict[str, Any]:
        """仅打包通过硬排雷门禁的候选并生成不含谜底的 handoff_request.json。"""
        eligible = [c for c in candidates if c.audit is None or c.audit.passed]
        if not eligible:
            raise ValueError(f"乐句 {phrase.phrase_id} 没有通过硬排雷的合格候选可供盲听打包")

        packed = pack_phrase_candidates(
            job_dir=ctx.job_dir,
            phrase=phrase,
            candidates=eligible,
            blind_dir=blind_dir,
            audio_format=audio_format,
            ffmpeg_bin=ctx.ffmpeg_bin,
            bitrate=bitrate,
        )
        target_blind_dir = Path(packed["blind_dir"])
        verdict_path = target_blind_dir / "verdict.json"
        handoff_request_path = target_blind_dir / "handoff_request.json"

        # 严格脱敏：绝不写入 key_path / blind_keys / take_id / engine / seed
        request_payload = {
            "protocol": "coverharness.subagent_handoff.v2",
            "phrase_id": phrase.phrase_id,
            "labels": packed["labels"],
            "tracks": packed["tracks"],
            "evaluation_criteria": [
                "真假音过渡自然度（胸声/混声/头声衔接顺滑，无断裂或突兀换声）",
                "情绪感染力与张力（表达投入、动态起伏自然、高音有能量）",
                "句内连贯性与呼吸感（起音自然、咬字清晰、句尾衰减像真人棚录）",
            ],
            "verdict_path": str(verdict_path),
            "verdict_schema": {
                "selected_label": "必填，从 labels 中选出的最佳 1 号主唱轨标签，例如 'track_A'",
                "double_track_label": "可选，从 labels 中选出的 2 号副歌叠唱轨标签或 null",
                "rankings": [
                    {
                        "label": "匿名标签，例如 'track_A'",
                        "rank": "整数排名，1 为最优",
                        "notes": "针对真假音过渡/情绪/句内连贯性的简评",
                    }
                ],
            },
            "instructions": (
                "请在完全独立的上下文中逐一试听 tracks 中的匿名音频。"
                "严禁读取盲听目录以外的任何文件。"
                "评审完成后，按 verdict_schema 将结果以 UTF-8 JSON 写入 verdict_path。"
            ),
        }
        _atomic_write_json(handoff_request_path, request_payload)

        return {
            "phrase_id": packed["phrase_id"],
            "blind_dir": str(target_blind_dir),
            "key_path": packed["key_path"],
            "handoff_request_path": str(handoff_request_path),
            "verdict_path": str(verdict_path),
            "tracks": packed["tracks"],
            "labels": packed["labels"],
        }

    def commit(
        self,
        key_path: Path,
        verdict_path: Path,
        phrase: Optional[PhraseSegment] = None,
    ) -> Dict[str, Any]:
        """读取独立 Subagent 产出的 verdict.json 并反查真实 take_id。"""
        vp = Path(verdict_path).expanduser().resolve()
        if not vp.is_file():
            raise FileNotFoundError(f"未找到盲听裁决文件 verdict.json: {vp}")
        verdict_data = json.loads(vp.read_text(encoding="utf-8"))
        return commit_blind_verdict(
            key_path=key_path,
            verdict=verdict_data,
            phrase=phrase,
            judge_backend="subagent_handoff",
        )

    def judge_phrase(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        candidates: List[CandidateTake],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = params or {}
        job_root = Path(ctx.job_dir).expanduser().resolve()
        blind_dir = (
            Path(cfg["blind_dir"]).expanduser().resolve()
            if cfg.get("blind_dir")
            else (job_root / "blind_handoff" / phrase.phrase_id).resolve()
        )
        verdict_path = (
            Path(cfg["verdict_path"]).expanduser().resolve()
            if cfg.get("verdict_path")
            else (blind_dir / "verdict.json").resolve()
        )
        key_path = (
            Path(cfg["key_path"]).expanduser().resolve()
            if cfg.get("key_path")
            else (job_root / "blind_keys" / f"{phrase.phrase_id}_blind_key.json").resolve()
        )

        if verdict_path.is_file() and key_path.is_file():
            committed = self.commit(key_path=key_path, verdict_path=verdict_path, phrase=phrase)
            return {
                "status": "committed",
                "judge_backend": "subagent_handoff",
                **committed,
            }

        audio_format: Literal["mp3", "wav"] = cfg.get("audio_format", "mp3")
        bitrate = str(cfg.get("bitrate", "192k"))
        packed = self.pack(
            ctx=ctx,
            phrase=phrase,
            candidates=candidates,
            audio_format=audio_format,
            blind_dir=blind_dir,
            bitrate=bitrate,
        )
        return {
            "status": "pending_handoff",
            "judge_backend": "subagent_handoff",
            "blind_dir": packed["blind_dir"],
            "handoff_request_path": packed["handoff_request_path"],
            "verdict_path": packed["verdict_path"],
            "key_path": packed["key_path"],
        }
