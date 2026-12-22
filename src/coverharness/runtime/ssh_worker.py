#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/runtime/ssh_worker.py - 通用 SSH/SCP 远程 GPU 算力后端（AutoDL / RunPod / Linux）
"""

from __future__ import annotations

import logging
import os
import posixpath
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from ..interfaces import RuntimeBackend
from ..registry import RUNTIME_BACKENDS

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


def _normalize_upload(item: Any, remote_dir: str) -> Tuple[str, str]:
    if isinstance(item, dict):
        local = str(item["local"])
        remote = str(item.get("remote") or posixpath.join(remote_dir, Path(local).name))
        return local, remote
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0]), str(item[1])
    local = str(item)
    return local, posixpath.join(remote_dir, Path(local).name)


def _normalize_download(item: Any) -> Tuple[str, str]:
    if isinstance(item, dict):
        return str(item["remote"]), str(item["local"])
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return str(item[0]), str(item[1])
    remote = str(item)
    return remote, Path(remote).name


@RUNTIME_BACKENDS.register("ssh_remote")
class SshWorkerBackend(RuntimeBackend):
    """基于 scp -> ssh -> scp 的通用远程 Linux/AutoDL/RunPod 算力后端。"""

    description = "Generic SSH/SCP remote GPU backend for AutoDL, RunPod, or Linux servers."

    def __init__(
        self,
        host: Optional[str] = None,
        port: int = 22,
        user: str = "root",
        key_path: Optional[str] = None,
        remote_dir: str = "/root/coverharness",
        proxy_url: Optional[str] = None,
        config: Optional[CoverHarnessConfig] = None,
        ssh_bin: str = "ssh",
        scp_bin: str = "scp",
        _runner: Optional[CliRunner] = None,
    ) -> None:
        self._config = config
        cfg_rt = config.runtime if config is not None else None
        self.host = host if host is not None else (cfg_rt.ssh_host if cfg_rt else None)
        self.port = int(port if (port != 22 or cfg_rt is None) else cfg_rt.ssh_port)
        self.user = user if (user != "root" or cfg_rt is None or not cfg_rt.ssh_user) else cfg_rt.ssh_user
        self.key_path = key_path if key_path is not None else (cfg_rt.ssh_key_path if cfg_rt else None)
        self.remote_dir = (
            remote_dir if (remote_dir != "/root/coverharness" or cfg_rt is None) else cfg_rt.ssh_remote_dir
        )
        self._explicit_proxy_url = proxy_url
        self.ssh_bin = ssh_bin
        self.scp_bin = scp_bin
        self._runner: CliRunner = _runner or _default_cli_runner
        self._tracked_sessions: List[str] = []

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
            raise RuntimeError(f"SSH/SCP 命令执行失败 (rc={res.returncode}): {' '.join(cmd)}\n{detail}")
        return res

    def is_available(self) -> bool:
        return bool(self.host and str(self.host).strip() and shutil.which(self.ssh_bin))

    def _build_ssh_cmd(
        self,
        remote_command: str,
        *,
        host: str,
        port: int,
        user: str,
        key_path: Optional[str],
    ) -> List[str]:
        cmd = [self.ssh_bin, "-p", str(port)]
        if key_path:
            cmd.extend(["-i", str(key_path)])
        cmd.extend(["-o", "StrictHostKeyChecking=accept-new", f"{user}@{host}", remote_command])
        return cmd

    def _build_scp_cmd(
        self,
        src: str,
        dst: str,
        *,
        port: int,
        key_path: Optional[str],
    ) -> List[str]:
        cmd = [self.scp_bin, "-P", str(port)]
        if key_path:
            cmd.extend(["-i", str(key_path)])
        cmd.extend(["-o", "StrictHostKeyChecking=accept-new", src, dst])
        return cmd

    def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
        """构造并执行 scp 上传 -> ssh 远程执行 -> scp 回传 -> 可选远端清理。"""
        host = str(job_spec.get("host") or self.host or "").strip()
        if not host:
            raise RuntimeError("SshWorkerBackend 未配置目标 host。")
        if not shutil.which(self.ssh_bin):
            raise RuntimeError(f"SSH 可执行文件 '{self.ssh_bin}' 不可用。")

        port = int(job_spec.get("port", self.port))
        user = str(job_spec.get("user") or self.user)
        key_path = job_spec.get("key_path", self.key_path)
        remote_dir = str(job_spec.get("remote_dir") or self.remote_dir)
        cleanup_remote = bool(job_spec.get("cleanup_remote", False))
        temp_remote_dir = job_spec.get("temp_remote_dir")
        extra_env = job_spec.get("env")
        executed_commands: List[List[str]] = []
        last_stdout = ""
        last_stderr = ""
        backend_name = self.plugin_name or "ssh_remote"

        session_tag = f"{user}@{host}:{port}:{remote_dir}"
        self._tracked_sessions.append(session_tag)

        def _exec(cmd: List[str], *, check: bool = True) -> subprocess.CompletedProcess:
            nonlocal last_stdout, last_stderr
            executed_commands.append(list(cmd))
            res = self._run_cmd(cmd, check=check, extra_env=extra_env)
            last_stdout = res.stdout or ""
            last_stderr = res.stderr or ""
            return res

        try:
            # 1. SCP 上传输入文件
            for item in job_spec.get("uploads") or []:
                local_src, remote_dst = _normalize_upload(item, remote_dir)
                _exec(
                    self._build_scp_cmd(
                        local_src,
                        f"{user}@{host}:{remote_dst}",
                        port=port,
                        key_path=key_path,
                    )
                )

            # 2. SSH 执行远程命令
            raw_cmd = job_spec.get("remote_cmd") or job_spec.get("cmd")
            if raw_cmd:
                if isinstance(raw_cmd, (list, tuple)):
                    cmd_str = shlex.join(str(part) for part in raw_cmd)
                else:
                    cmd_str = str(raw_cmd)
                if job_spec.get("use_remote_dir", True) and remote_dir:
                    cmd_str = f"cd {shlex.quote(remote_dir)} && {cmd_str}"
                _exec(self._build_ssh_cmd(cmd_str, host=host, port=port, user=user, key_path=key_path))

            # 3. SCP 回传产物
            for item in job_spec.get("downloads") or []:
                remote_src, local_dst = _normalize_download(item)
                _exec(
                    self._build_scp_cmd(
                        f"{user}@{host}:{remote_src}",
                        local_dst,
                        port=port,
                        key_path=key_path,
                    )
                )

            return {
                "ok": True,
                "backend": backend_name,
                "effective_backend": backend_name,
                "fallback_used": False,
                "host": host,
                "port": port,
                "user": user,
                "remote_dir": remote_dir,
                "commands": executed_commands,
                "stdout": last_stdout,
                "stderr": last_stderr,
            }
        finally:
            if cleanup_remote:
                target_to_clean = str(temp_remote_dir or remote_dir).strip()
                if target_to_clean and target_to_clean not in ("/", "/root", "/home", "."):
                    try:
                        _exec(
                            self._build_ssh_cmd(
                                f"rm -rf {shlex.quote(target_to_clean)}",
                                host=host,
                                port=port,
                                user=user,
                                key_path=key_path,
                            ),
                            check=False,
                        )
                    except Exception as exc:
                        logger.warning("清理远端临时目录失败（已安全忽略）: %s", exc)
            self.release()

    def release(self) -> None:
        """清理本地追踪的临时会话状态（兼容无状态 SSH 连接）。"""
        self._tracked_sessions.clear()


@RUNTIME_BACKENDS.register("ssh_worker")
class SshWorkerAliasBackend(SshWorkerBackend):
    """ssh_remote 的通用别名注册类（独立子类避免 plugin_name 覆盖冲突）。"""

    description = "Alias for ssh_remote SSH/SCP GPU runtime backend."
