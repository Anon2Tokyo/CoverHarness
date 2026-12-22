#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/runtime/local_worker.py - 本地单卡（RTX 4060）算力执行后端

提供：
- configure_local_cuda(): 延迟导入 torch，锁定单进程显存上限并启用 TF32。
- batch_by_engine(): 按引擎分组，减少本地换模开销。
- LocalWorkerBackend: 切换引擎时 terminate/kill 旧子进程并清理 CUDA 缓存。
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Any, Callable, Dict, List, Optional

from ..interfaces import RuntimeBackend
from ..registry import RUNTIME_BACKENDS
from ..utils.audio import free_cuda_cache

logger = logging.getLogger(__name__)


def configure_local_cuda(memory_fraction: float = 0.85, allow_tf32: bool = True) -> bool:
    """
    配置本地 CUDA 显存上限与 TF32 加速。

    严格延迟导入 torch；若 torch 不可用或当前环境无可用 CUDA，安全返回 False。
    """
    frac = float(memory_fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"memory_fraction 必须在 (0.0, 1.0] 范围内，收到: {memory_fraction}")

    try:
        import torch  # lazy import
    except ImportError:
        logger.debug("torch 未安装，跳过本地 CUDA 配置。")
        return False

    try:
        if not torch.cuda.is_available():
            return False
        torch.cuda.set_per_process_memory_fraction(frac)
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        return True
    except Exception as exc:
        logger.warning("配置本地 CUDA 失败，已安全忽略: %s", exc)
        return False


def batch_by_engine(tasks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """按 task.get('engine', 'default') 保持顺序分组，便于同引擎连续批跑减少换模次数。"""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for task in tasks:
        raw_engine = task.get("engine", "default")
        engine = str(raw_engine) if raw_engine not in (None, "") else "default"
        grouped.setdefault(engine, []).append(task)
    return grouped


@RUNTIME_BACKENDS.register("local_4060")
class LocalWorkerBackend(RuntimeBackend):
    """本地单卡（RTX 4060 8GB）算力执行后端，支持显存红线锁死与换引擎杀进程清显存。"""

    description = "Local single-GPU backend with CUDA VRAM cap, engine batching, and subprocess isolation."

    def __init__(
        self,
        memory_fraction: float = 0.85,
        allow_tf32: bool = True,
        terminate_timeout: float = 5.0,
    ) -> None:
        self.memory_fraction = float(memory_fraction)
        self.allow_tf32 = bool(allow_tf32)
        self.terminate_timeout = float(terminate_timeout)
        self._active_engine: Optional[str] = None
        self._active_proc: Optional[subprocess.Popen[Any]] = None

    def is_available(self) -> bool:
        return True

    def _terminate_active_proc(self) -> None:
        proc = self._active_proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=self.terminate_timeout)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=self.terminate_timeout)
        finally:
            self._active_proc = None

    def switch_engine(self, engine: str) -> None:
        """切换到指定推理引擎；若旧引擎子进程仍在运行，先 terminate/kill 并清空 CUDA 缓存。"""
        target = str(engine) if engine not in (None, "") else "default"
        engine_changed = self._active_engine is not None and self._active_engine != target
        if engine_changed or (self._active_engine is None and self._active_proc is not None):
            self._terminate_active_proc()
            free_cuda_cache()
        self._active_engine = target

    def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
        """
        提交本地任务。

        支持两种任务形式：
        1. job_spec['callable']: 同步调用本地 Python 函数（可选 args / kwargs）。
        2. job_spec['cmd']: 子进程执行命令列表（切换引擎前自动终止旧子进程并清显存）。
        """
        raw_engine = job_spec.get("engine", "default")
        engine = str(raw_engine) if raw_engine not in (None, "") else "default"
        self.switch_engine(engine)

        skip_cuda_init = bool(job_spec.get("skip_cuda_init", False))
        memory_fraction = float(job_spec.get("memory_fraction", self.memory_fraction))
        allow_tf32 = bool(job_spec.get("allow_tf32", self.allow_tf32))
        cuda_configured = (
            False if skip_cuda_init else configure_local_cuda(memory_fraction=memory_fraction, allow_tf32=allow_tf32)
        )

        backend_name = self.plugin_name or "local_4060"

        if "callable" in job_spec and job_spec["callable"] is not None:
            fn: Callable[..., Any] = job_spec["callable"]
            args = tuple(job_spec.get("args") or ())
            kwargs = dict(job_spec.get("kwargs") or {})
            result = fn(*args, **kwargs)
            return {
                "ok": True,
                "backend": backend_name,
                "effective_backend": backend_name,
                "fallback_used": False,
                "engine": engine,
                "cuda_configured": cuda_configured,
                "result": result,
            }

        cmd_raw = job_spec.get("cmd")
        if cmd_raw:
            cmd = [str(part) for part in cmd_raw]
            env = os.environ.copy()
            extra_env = job_spec.get("env")
            if extra_env:
                for key, val in extra_env.items():
                    env[str(key)] = str(val)
            cwd = str(job_spec["cwd"]) if job_spec.get("cwd") else None
            timeout = job_spec.get("timeout")
            check = bool(job_spec.get("check", True))

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                cwd=cwd,
                encoding="utf-8",
                errors="replace",
            )
            self._active_proc = proc
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.wait(timeout=self.terminate_timeout)
                if self._active_proc is proc:
                    self._active_proc = None
                raise RuntimeError(f"本地任务超时 ({timeout}s): {' '.join(cmd)}") from exc

            rc = proc.returncode
            if self._active_proc is proc:
                self._active_proc = None

            if check and rc != 0:
                raise RuntimeError(
                    f"本地子进程执行失败 (rc={rc}): {' '.join(cmd)}\n{(stderr or stdout or '').strip()}"
                )

            return {
                "ok": rc == 0,
                "backend": backend_name,
                "effective_backend": backend_name,
                "fallback_used": False,
                "engine": engine,
                "cuda_configured": cuda_configured,
                "returncode": rc,
                "stdout": stdout,
                "stderr": stderr,
            }

        raise ValueError("LocalWorkerBackend.submit() 需要 job_spec['callable'] 或 job_spec['cmd']")

    def release(self) -> None:
        """终止残留子进程、清空引擎状态并释放 CUDA 缓存。"""
        self._terminate_active_proc()
        self._active_engine = None
        free_cuda_cache()


@RUNTIME_BACKENDS.register("local_worker")
class LocalWorkerAliasBackend(LocalWorkerBackend):
    """local_4060 的通用别名注册类（独立子类避免 plugin_name 覆盖冲突）。"""

    description = "Alias for local_4060 single-GPU local runtime backend."
