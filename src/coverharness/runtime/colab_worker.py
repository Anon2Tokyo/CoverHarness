#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/runtime/colab_worker.py - Google Colab (L4 / A100) 与 Google Drive CLI 后端

严格遵循 tool.md 调用约定：
- gdrive readonly quota / gdrive mutate upload <local> --parent <id> / gdrive readonly download <id> --out <local>
- colab new / colab drivemount / colab upload / colab run / colab download / colab stop
并在 submit() 的 finally 块中无条件调用 release() 执行 colab stop，杜绝挂机烧 CCU。
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from ..interfaces import RuntimeBackend
from ..registry import RUNTIME_BACKENDS
from .local_worker import LocalWorkerBackend

if TYPE_CHECKING:
    from ..schema.config import CoverHarnessConfig

logger = logging.getLogger(__name__)

CliRunner = Callable[[List[str], Dict[str, str]], subprocess.CompletedProcess]


def _default_cli_runner(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
        errors="replace",
    )


def _normalize_transfer_item(
    item: Any,
    *,
    direction: str,
    default_target: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    if isinstance(item, dict):
        if direction == "download":
            src = item.get("remote")
            dst = item.get("local")
        else:
            src = item.get("local")
            dst = item.get("remote")
        if src is None:
            raise ValueError(f"无效的 {direction} 传输项字典: {item}")
        return str(src), (str(dst) if dst is not None else default_target)
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0]), str(item[1])
    return str(item), default_target


@RUNTIME_BACKENDS.register("colab_worker")
class ColabWorkerBackend(RuntimeBackend):
    """基于 gdrive + colab CLI 的云端 GPU 算力后端（跑完强制 colab stop）。"""

    description = "Google Colab GPU backend via gdrive/colab CLI with mandatory auto-stop and local fallback."
    default_gpu_type: str = "L4"

    def __init__(
        self,
        gpu_type: Optional[str] = None,
        config: Optional[CoverHarnessConfig] = None,
        proxy_url: Optional[str] = None,
        drive_root: Optional[str] = None,
        colab_bin: str = "colab",
        gdrive_bin: str = "gdrive",
        _runner: Optional[CliRunner] = None,
    ) -> None:
        self._config = config
        self.gpu_type = str(gpu_type or self.default_gpu_type)
        self._explicit_proxy_url = proxy_url
        self._explicit_drive_root = drive_root
        self.colab_bin = colab_bin
        self.gdrive_bin = gdrive_bin
        self._runner: CliRunner = _runner or _default_cli_runner
        self._session_active = False

    def _resolve_proxy_url(self) -> Optional[str]:
        if self._explicit_proxy_url is not None:
            return self._explicit_proxy_url or None
        if self._config is not None:
            return self._config.runtime.proxy_url or None
        try:
            from ..schema.config import get_config

            return get_config().runtime.proxy_url or None
        except Exception:
            return None

    def _resolve_drive_root(self) -> str:
        if self._explicit_drive_root:
            return self._explicit_drive_root
        if self._config is not None:
            return self._config.runtime.colab_drive_root
        try:
            from ..schema.config import get_config

            return get_config().runtime.colab_drive_root
        except Exception:
            return "/content/drive/MyDrive/CoverHarness"

    def _build_env(self, extra_env: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
        env = os.environ.copy()
        proxy_url = self._resolve_proxy_url()
        if proxy_url:
            env["HTTP_PROXY"] = proxy_url
            env["HTTPS_PROXY"] = proxy_url
        if extra_env:
            for key, val in extra_env.items():
                env[str(key)] = str(val)
        return env

    def _run_cmd(
        self,
        cmd: List[str],
        *,
        check: bool = True,
        extra_env: Optional[Dict[str, Any]] = None,
    ) -> subprocess.CompletedProcess:
        env = self._build_env(extra_env)
        res = self._runner(cmd, env)
        if check and res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"云端 CLI 执行失败 (rc={res.returncode}): {' '.join(cmd)}\n{detail}")
        return res

    def is_available(self) -> bool:
        return bool(shutil.which(self.colab_bin))

    def gdrive_quota(self, extra_env: Optional[Dict[str, Any]] = None) -> subprocess.CompletedProcess:
        return self._run_cmd([self.gdrive_bin, "readonly", "quota"], extra_env=extra_env)

    def gdrive_upload(
        self,
        local_path: str | Path,
        parent_id: str,
        mime_type: Optional[str] = None,
        extra_env: Optional[Dict[str, Any]] = None,
    ) -> subprocess.CompletedProcess:
        local_str = str(local_path)
        cmd = [self.gdrive_bin, "mutate", "upload", local_str, "--parent", str(parent_id)]
        effective_mime = mime_type
        if effective_mime is None and local_str.lower().endswith(".ipynb"):
            effective_mime = "application/vnd.google.colaboratory"
        if effective_mime:
            cmd.extend(["--mime-type", effective_mime])
        return self._run_cmd(cmd, extra_env=extra_env)

    def gdrive_download(
        self,
        file_id: str,
        out_path: str | Path,
        extra_env: Optional[Dict[str, Any]] = None,
    ) -> subprocess.CompletedProcess:
        return self._run_cmd(
            [self.gdrive_bin, "readonly", "download", str(file_id), "--out", str(out_path)],
            extra_env=extra_env,
        )

    def gdrive_mkdir(
        self,
        name: str,
        parent_id: Optional[str] = None,
        extra_env: Optional[Dict[str, Any]] = None,
    ) -> subprocess.CompletedProcess:
        cmd = [self.gdrive_bin, "mutate", "mkdir", str(name)]
        if parent_id:
            cmd.extend(["--parent", str(parent_id)])
        return self._run_cmd(cmd, extra_env=extra_env)

    def gdrive_ls(
        self,
        folder_id: Optional[str] = None,
        max_results: int = 100,
        as_json: bool = True,
        extra_env: Optional[Dict[str, Any]] = None,
    ) -> subprocess.CompletedProcess:
        cmd = [self.gdrive_bin, "readonly", "ls"]
        if folder_id:
            cmd.append(str(folder_id))
        if max_results > 0:
            cmd.extend(["--max", str(int(max_results))])
        if as_json:
            cmd.append("--json")
        return self._run_cmd(cmd, extra_env=extra_env)

    def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
        """
        提交云端 Colab 任务。

        若 colab CLI 不可用且 job_spec.get('fallback_to_local', True) 为 True，
        优雅降级至 LocalWorkerBackend 并标记 fallback_used=True。
        正常云端流程严格在 finally 中调用 self.release()（执行 colab stop）。
        """
        requested_backend = self.plugin_name or "colab_worker"
        if not self.is_available():
            if job_spec.get("fallback_to_local", True):
                local_worker = LocalWorkerBackend()
                local_result = local_worker.submit(job_spec)
                local_result["fallback_used"] = True
                local_result["effective_backend"] = "local_4060"
                local_result["requested_backend"] = requested_backend
                return local_result
            raise RuntimeError(
                f"Colab CLI '{self.colab_bin}' 不可用，且 job_spec['fallback_to_local'] 为 False。"
            )

        gpu_type = str(job_spec.get("gpu_type") or self.gpu_type)
        drive_root = str(job_spec.get("drive_root") or self._resolve_drive_root())
        mount_drive = bool(job_spec.get("mount_drive", True))
        session_name = str(job_spec.get("session") or "").strip() or None
        high_mem = bool(job_spec.get("high_mem", False))
        timeout = job_spec.get("timeout")
        ephemeral_run = bool(job_spec.get("ephemeral_run", False))
        extra_env = job_spec.get("env")
        executed_commands: List[List[str]] = []
        last_stdout = ""
        last_stderr = ""
        self._active_session_name = session_name

        def _session_flags() -> List[str]:
            return ["-s", session_name] if session_name else []

        def _exec(cmd: List[str]) -> subprocess.CompletedProcess:
            nonlocal last_stdout, last_stderr
            executed_commands.append(list(cmd))
            res = self._run_cmd(cmd, check=True, extra_env=extra_env)
            last_stdout = res.stdout or ""
            last_stderr = res.stderr or ""
            return res

        try:
            # 1. 可选：通过 gdrive 上传素材或权重
            for up in job_spec.get("gdrive_uploads") or []:
                local_p = up["local"]
                parent_id = up["parent"]
                mime = up.get("mime_type")
                cmd = [self.gdrive_bin, "mutate", "upload", str(local_p), "--parent", str(parent_id)]
                if mime is None and str(local_p).lower().endswith(".ipynb"):
                    mime = "application/vnd.google.colaboratory"
                if mime:
                    cmd.extend(["--mime-type", mime])
                _exec(cmd)

            # 2a. colab 0.8.0 一次性脚本模式（自带创建并释放 VM）
            if ephemeral_run and job_spec.get("script"):
                run_cmd = [self.colab_bin, "run", "--gpu", gpu_type]
                if high_mem:
                    run_cmd.append("--high-mem")
                if timeout is not None:
                    run_cmd.extend(["--timeout", str(timeout)])
                run_cmd.append(str(job_spec["script"]))
                run_cmd.extend(str(arg) for arg in (job_spec.get("script_args") or []))
                _exec(run_cmd)
            else:
                # 2b. 创建/连接 Colab GPU 会话并可选挂载 Google Drive
                new_cmd = [self.colab_bin, "new", "--gpu", gpu_type]
                if session_name:
                    new_cmd.extend(["-s", session_name])
                if high_mem:
                    new_cmd.append("--high-mem")
                _exec(new_cmd)
                self._session_active = True

                if mount_drive:
                    _exec([self.colab_bin, "drivemount", *_session_flags()])

                # 3. 上传输入并执行脚本
                for item in job_spec.get("uploads") or []:
                    local_src, remote_dst = _normalize_transfer_item(item, direction="upload")
                    cmd = [self.colab_bin, "upload", *_session_flags(), local_src]
                    if remote_dst:
                        cmd.append(remote_dst)
                    _exec(cmd)

                exec_file = job_spec.get("exec_file")
                script = job_spec.get("script")
                if exec_file:
                    exec_cmd = [self.colab_bin, "exec", *_session_flags(), "-f", str(exec_file)]
                    if timeout is not None:
                        exec_cmd.extend(["--timeout", str(timeout)])
                    _exec(exec_cmd)
                elif script:
                    run_cmd = [self.colab_bin, "run", str(script)]
                    run_cmd.extend(str(arg) for arg in (job_spec.get("script_args") or []))
                    _exec(run_cmd)
                elif job_spec.get("exec_code"):
                    exec_cmd = [self.colab_bin, "exec", *_session_flags()]
                    if timeout is not None:
                        exec_cmd.extend(["--timeout", str(timeout)])
                    exec_cmd.append(str(job_spec["exec_code"]))
                    _exec(exec_cmd)

                # 4. 下载远端产物与可选 gdrive 回传
                for item in job_spec.get("downloads") or []:
                    remote_src, local_dst = _normalize_transfer_item(item, direction="download")
                    cmd = [self.colab_bin, "download", *_session_flags(), remote_src]
                    if local_dst:
                        cmd.append(local_dst)
                    _exec(cmd)

            for dl in job_spec.get("gdrive_downloads") or []:
                _exec([self.gdrive_bin, "readonly", "download", str(dl["file_id"]), "--out", str(dl["out"])])

            return {
                "ok": True,
                "backend": requested_backend,
                "effective_backend": requested_backend,
                "fallback_used": False,
                "gpu_type": gpu_type,
                "session": session_name,
                "drive_root": drive_root,
                "commands": executed_commands,
                "stdout": last_stdout,
                "stderr": last_stderr,
                "released": True,
            }
        finally:
            # 5. 强制释放云端运行时，绝不因异常漏关 GPU
            if not ephemeral_run:
                self.release(session=session_name)

    def release(self, session: Optional[str] = None) -> None:
        """执行 colab stop 释放运行时，安全忽略释放阶段的次要异常。"""
        target_session = session or getattr(self, "_active_session_name", None)
        cmd = [self.colab_bin, "stop"]
        if target_session:
            cmd.extend(["-s", str(target_session)])
        try:
            self._run_cmd(cmd, check=False)
        except Exception as exc:
            logger.warning("释放 Colab 会话失败（已安全忽略）: %s", exc)
        finally:
            self._session_active = False
            self._active_session_name = None


@RUNTIME_BACKENDS.register("colab_l4")
class ColabL4WorkerBackend(ColabWorkerBackend):
    """Google Colab L4 (24GB) 预设后端，适合整段狂抽多 Seed 候选。"""

    description = "Google Colab L4 (24GB) backend for batch multi-seed conversion."
    default_gpu_type = "L4"


@RUNTIME_BACKENDS.register("colab_a100")
class ColabA100WorkerBackend(ColabWorkerBackend):
    """Google Colab A100 (40GB/80GB) 预设后端，适合角色精训与多模型融合分离。"""

    description = "Google Colab A100 (40GB/80GB) backend for training and ensemble separation."
    default_gpu_type = "A100"
