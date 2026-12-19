#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pipeline - AI Agent 总控 + 全链路可插拔二次元 AI 翻唱流水线 (V2)
"""

from .env import init_environment

init_environment()

# 自动加载所有内置插件以完成 @register 注册
from . import analyzers, auditors, converters, dsp, separators  # noqa: E402, F401
from .registry import ANALYZERS, AUDITORS, CONVERTERS, DSP_NODES, SEPARATORS  # noqa: E402

__all__ = ["SEPARATORS", "ANALYZERS", "CONVERTERS", "DSP_NODES", "AUDITORS"]
