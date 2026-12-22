#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/judges/api_audio_judge.py - 无人值守 CLI/CI 多模态 API 盲听裁判
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from ..interfaces import JobContext, JudgePlugin
from ..registry import JUDGES
from ..schema.manifest import CandidateTake, PhraseSegment
from .blind_packer import _atomic_write_json, commit_blind_verdict, pack_phrase_candidates

ApiJudgeFn = Callable[[Dict[str, Path], str], Dict[str, Any]]


def _build_blind_prompt(labels: List[str]) -> str:
    label_list = ", ".join(labels)
    return (
        "你是一位专业流行音乐人声制作人，请对以下匿名音频候选进行盲听评选。\n"
        f"候选标签: {label_list}\n"
        "评判维度:\n"
        "1. 真假音过渡自然度（胸声/混声/头声衔接是否顺滑）\n"
        "2. 情绪感染力与张力（情感表达是否抓人）\n"
        "3. 句内连贯性与呼吸感（起音、咬字、句尾是否自然像真人）\n\n"
        "请仅输出合法 JSON，格式如下：\n"
        "{\n"
        '  "selected_label": "track_A",\n'
        '  "double_track_label": "track_B",\n'
        '  "rankings": [\n'
        '    {"label": "track_A", "rank": 1, "notes": "简短评语"}\n'
        "  ]\n"
        "}"
    )


def _mime_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".mp3":
        return "audio/mpeg"
    if suffix == ".flac":
        return "audio/flac"
    return "audio/wav"


def _call_gemini_audio_api(
    tracks: Dict[str, Path],
    prompt: str,
    model: str,
    api_key_env: str,
) -> Dict[str, Any]:
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(
            f"ApiAudioJudge 未配置 API Key（环境变量 {api_key_env} 为空），"
            "且未注入 _api_fn Mock。请设置环境变量或改用 subagent_handoff / noop 裁判。"
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "未安装 google-genai SDK，无法调用 Gemini 多模态音频裁判。"
            "请运行 `pip install google-genai` 或改用 subagent_handoff / noop 裁判。"
        ) from exc

    client = genai.Client(api_key=api_key)
    contents: List[Any] = [prompt]
    for label, audio_path in tracks.items():
        contents.append(f"候选标签: {label}")
        contents.append(
            types.Part.from_bytes(
                data=audio_path.read_bytes(),
                mime_type=_mime_type_for_path(audio_path),
            )
        )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise RuntimeError("Gemini 多模态音频裁判返回空响应")
    parsed = json.loads(raw_text)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Gemini 多模态音频裁判返回值非 JSON 对象: {type(parsed).__name__}")
    return parsed


@JUDGES.register("api_audio")
class ApiAudioJudge(JudgePlugin):
    """无人值守多模态 API 盲听裁判（先匿名洗牌打包，支持 _api_fn 注入与 lazy google.genai）。"""

    plugin_name = "api_audio"
    description = "无人值守 CLI/CI 多模态 API 盲听裁判（支持 _api_fn Mock 注入，默认 lazy google.genai）"

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-pro",
        api_key_env: str = "GEMINI_API_KEY",
        audio_format: Literal["mp3", "wav"] = "wav",
        _api_fn: Optional[ApiJudgeFn] = None,
    ) -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.audio_format: Literal["mp3", "wav"] = audio_format
        self._api_fn = _api_fn

    def judge_phrase(
        self,
        ctx: JobContext,
        phrase: PhraseSegment,
        candidates: List[CandidateTake],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = params or {}
        eligible = [c for c in candidates if c.audit is None or c.audit.passed]
        if not eligible:
            raise ValueError(f"乐句 {phrase.phrase_id} 没有通过硬排雷的合格候选可供盲听评选")

        model = str(cfg.get("model", self.model))
        api_key_env = str(cfg.get("api_key_env", self.api_key_env))
        audio_format: Literal["mp3", "wav"] = cfg.get("audio_format", self.audio_format)
        bitrate = str(cfg.get("bitrate", "192k"))
        api_fn: Optional[ApiJudgeFn] = cfg.get("_api_fn", self._api_fn)
        blind_dir = Path(cfg["blind_dir"]).expanduser().resolve() if cfg.get("blind_dir") else None

        packed = pack_phrase_candidates(
            job_dir=ctx.job_dir,
            phrase=phrase,
            candidates=eligible,
            blind_dir=blind_dir,
            audio_format=audio_format,
            ffmpeg_bin=ctx.ffmpeg_bin,
            bitrate=bitrate,
        )
        track_paths: Dict[str, Path] = {lbl: Path(p) for lbl, p in packed["tracks"].items()}
        prompt = _build_blind_prompt(packed["labels"])

        if api_fn is not None:
            verdict = api_fn(track_paths, prompt)
        else:
            verdict = _call_gemini_audio_api(
                tracks=track_paths,
                prompt=prompt,
                model=model,
                api_key_env=api_key_env,
            )

        if not isinstance(verdict, dict):
            raise ValueError(f"API 裁判返回值必须为 dict，收到 {type(verdict).__name__}")

        verdict_path = Path(packed["blind_dir"]) / "verdict.json"
        _atomic_write_json(verdict_path, verdict)

        committed = commit_blind_verdict(
            key_path=Path(packed["key_path"]),
            verdict=verdict,
            phrase=phrase,
            judge_backend="api_audio",
        )
        return {
            "status": "committed",
            "judge_backend": "api_audio",
            "blind_dir": packed["blind_dir"],
            "verdict_path": str(verdict_path),
            "key_path": packed["key_path"],
            **committed,
        }
