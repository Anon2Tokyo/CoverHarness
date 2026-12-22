#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CoverHarness v2.0 compute runtime backend plugins (Category 1)."""

from .colab_worker import ColabA100WorkerBackend, ColabL4WorkerBackend, ColabWorkerBackend
from .local_worker import (
    LocalWorkerAliasBackend,
    LocalWorkerBackend,
    batch_by_engine,
    configure_local_cuda,
)
from .ssh_worker import SshWorkerAliasBackend, SshWorkerBackend

__all__ = [
    "batch_by_engine",
    "configure_local_cuda",
    "LocalWorkerBackend",
    "LocalWorkerAliasBackend",
    "ColabWorkerBackend",
    "ColabL4WorkerBackend",
    "ColabA100WorkerBackend",
    "SshWorkerBackend",
    "SshWorkerAliasBackend",
]
