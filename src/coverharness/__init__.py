#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness - CoverHarness v2.0 全自动可插拔 AI 翻唱流水线

严格零 import 副作用：禁止在顶层调用 init_environment()、mkdir 或修改 os.environ。
"""

from . import auditors, analyzers, converters, dsp, judges, runtime, separators  # noqa: F401
from .registry import (
    ANALYZERS,
    AUDITORS,
    CONVERTERS,
    DSP_NODES,
    JUDGES,
    RUNTIME_BACKENDS,
    SEPARATORS,
    discover_all_entry_points,
)

discover_all_entry_points()

__all__ = [
    "RUNTIME_BACKENDS",
    "SEPARATORS",
    "ANALYZERS",
    "CONVERTERS",
    "DSP_NODES",
    "AUDITORS",
    "JUDGES",
]
