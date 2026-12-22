#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/interfaces.py - 七大可插拔环节的统一抽象基类与任务上下文
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from .schema.config import CoverHarnessConfig


@dataclass
class JobContext:
    """跨阶段共享的任务工作区上下文（所有中间产物均落盘在 job_dir）。"""

    job_dir: Path
    ffmpeg_bin: str
    ffprobe_bin: str
    character: Optional[str] = None
    song_title: str = "untitled_track"
    metadata: Dict[str, Any] = field(default_factory=dict)
    config: Optional[CoverHarnessConfig] = None

    @property
    def manifest_path(self) -> Path:
        return self.job_dir / "manifest.json"

    @property
    def input_wav(self) -> Path:
        return self.job_dir / "01_input.wav"

    @property
    def vocals_all_wav(self) -> Path:
        return self.job_dir / "vocals_all.wav"

    @property
    def vocals_wav(self) -> Path:
        return self.job_dir / "vocals.wav"

    @property
    def backing_vocals_wav(self) -> Path:
        return self.job_dir / "backing_vocals.wav"

    @property
    def instrumental_base_wav(self) -> Path:
        return self.job_dir / "instrumental_base.wav"

    @property
    def instrumental_wav(self) -> Path:
        return self.job_dir / "instrumental.wav"

    @property
    def clean_vocals_wav(self) -> Path:
        return self.job_dir / "clean_vocals.wav"

    @property
    def reverb_tail_wav(self) -> Path:
        return self.job_dir / "reverb_tail.wav"

    @property
    def song_profile_path(self) -> Path:
        return self.job_dir / "song_profile.json"

    @property
    def vocal_audit_path(self) -> Path:
        return self.job_dir / "vocal_audit.json"

    @property
    def mix_audit_path(self) -> Path:
        return self.job_dir / "mix_audit.json"


class SeparatorPlugin(ABC):
    """分轨与去混响插件基类。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def separate(self, ctx: JobContext, params: Dict[str, Any]) -> Dict[str, Path]:
        """返回至少包含 clean_vocals, instrumental_base, instrumental, vocals 的路径字典。"""


class AnalyzerPlugin(ABC):
    """歌曲声学体检插件基类。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def analyze(
        self,
        ctx: JobContext,
        character_profile: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """返回结构化体检指标字典，用于合并写入 song_profile.json。"""


class ConverterPlugin(ABC):
    """AI 音色转换引擎插件基类（支持全曲或分段参数/参考音转换）。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def convert(
        self,
        ctx: JobContext,
        source_wav: Path,
        output_wav: Path,
        character_profile: Dict[str, Any],
        convert_cfg: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> Path:
        """执行音色转换并落盘至 output_wav。"""


class DspNodePlugin(ABC):
    """混音与母带处理节点基类（按 recipe.json 顺序声明式串联）。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def process(
        self,
        ctx: JobContext,
        inputs: Dict[str, Any],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """处理音频轨道并返回更新后的轨道路径字典。"""


class AuditorPlugin(ABC):
    """干声或成品自动质检插件基类。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """返回包含 passed(bool), warnings(list), metrics(dict) 的质检报告。"""


class RuntimeBackend(ABC):
    """算力执行后端插件基类（local_worker / colab_worker / ssh_worker）。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def is_available(self) -> bool:
        """检查当前算力后端是否可用。"""
        ...

    @abstractmethod
    def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
        """提交执行任务并返回结构化结果字典。"""
        ...

    @abstractmethod
    def release(self) -> None:
        """释放远端或本地独占算力资源（如 Colab unassign）。"""
        ...


class JudgePlugin(ABC):
    """主观盲听优选裁判插件基类（subagent_handoff / api_audio_judge / noop_judge）。"""

    plugin_name: str = ""
    description: str = ""

    @abstractmethod
    def judge_phrase(
        self,
        ctx: JobContext,
        phrase: Any,
        candidates: List[Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """对单句候选音频执行优选或发起盲听握手，返回结构化判决结果。"""
        ...
