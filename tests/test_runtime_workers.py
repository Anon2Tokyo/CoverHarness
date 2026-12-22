"""Pure-CPU, fully mocked unit tests for Category 1 runtime backends and Colab notebook (task2)."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from coverharness.registry import RUNTIME_BACKENDS
from coverharness.runtime import (
    ColabA100WorkerBackend,
    ColabL4WorkerBackend,
    ColabWorkerBackend,
    LocalWorkerAliasBackend,
    LocalWorkerBackend,
    SshWorkerAliasBackend,
    SshWorkerBackend,
    batch_by_engine,
    configure_local_cuda,
)
from coverharness.schema.config import CoverHarnessConfig, RuntimeConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_runtime_import_does_not_load_torch():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, coverharness.runtime; assert 'torch' not in sys.modules, 'torch imported eagerly!'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"torch 被意外提前导入: {proc.stderr or proc.stdout}"


def test_runtime_backends_all_registered_with_distinct_plugin_names():
    expected = {
        "local_4060",
        "local_worker",
        "colab_l4",
        "colab_a100",
        "colab_worker",
        "ssh_remote",
        "ssh_worker",
    }
    assert expected.issubset(set(RUNTIME_BACKENDS.names()))

    assert RUNTIME_BACKENDS.get("local_4060") is LocalWorkerBackend
    assert RUNTIME_BACKENDS.get("local_worker") is LocalWorkerAliasBackend
    assert RUNTIME_BACKENDS.get("colab_worker") is ColabWorkerBackend
    assert RUNTIME_BACKENDS.get("colab_l4") is ColabL4WorkerBackend
    assert RUNTIME_BACKENDS.get("colab_a100") is ColabA100WorkerBackend
    assert RUNTIME_BACKENDS.get("ssh_remote") is SshWorkerBackend
    assert RUNTIME_BACKENDS.get("ssh_worker") is SshWorkerAliasBackend

    assert LocalWorkerBackend.plugin_name == "local_4060"
    assert LocalWorkerAliasBackend.plugin_name == "local_worker"
    assert ColabL4WorkerBackend().gpu_type == "L4"
    assert ColabA100WorkerBackend().gpu_type == "A100"
    assert ColabWorkerBackend().gpu_type == "L4"
    assert SshWorkerBackend.plugin_name == "ssh_remote"
    assert SshWorkerAliasBackend.plugin_name == "ssh_worker"


def test_batch_by_engine_groups_preserving_order():
    tasks = [
        {"id": "p1", "engine": "rvc_applio"},
        {"id": "p2", "engine": "yingmusic_svc"},
        {"id": "p3", "engine": "rvc_applio"},
        {"id": "p4"},
        {"id": "p5", "engine": None},
    ]
    grouped = batch_by_engine(tasks)
    assert list(grouped.keys()) == ["rvc_applio", "yingmusic_svc", "default"]
    assert [t["id"] for t in grouped["rvc_applio"]] == ["p1", "p3"]
    assert [t["id"] for t in grouped["yingmusic_svc"]] == ["p2"]
    assert [t["id"] for t in grouped["default"]] == ["p4", "p5"]


def test_configure_local_cuda_with_and_without_cuda(monkeypatch: pytest.MonkeyPatch):
    # Case 1: CUDA available
    fake_cuda = MagicMock()
    fake_cuda.is_available.return_value = True
    fake_matmul = SimpleNamespace(allow_tf32=False)
    fake_torch = SimpleNamespace(
        cuda=fake_cuda,
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=fake_matmul)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert configure_local_cuda(memory_fraction=0.85, allow_tf32=True) is True
    fake_cuda.set_per_process_memory_fraction.assert_called_once_with(0.85)
    assert fake_matmul.allow_tf32 is True

    # Case 2: CUDA unavailable
    fake_cuda_off = MagicMock()
    fake_cuda_off.is_available.return_value = False
    fake_torch_off = SimpleNamespace(cuda=fake_cuda_off)
    monkeypatch.setitem(sys.modules, "torch", fake_torch_off)

    assert configure_local_cuda() is False
    fake_cuda_off.set_per_process_memory_fraction.assert_not_called()

    # Case 3: torch missing (ImportError)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    real_import = builtins.__import__

    def _block_torch(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch":
            raise ImportError("torch not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_torch)
    assert configure_local_cuda() is False


def test_configure_local_cuda_rejects_invalid_fraction():
    with pytest.raises(ValueError):
        configure_local_cuda(memory_fraction=0.0)
    with pytest.raises(ValueError):
        configure_local_cuda(memory_fraction=1.2)


def test_local_worker_switch_engine_terminates_old_proc_and_kills_on_timeout(monkeypatch: pytest.MonkeyPatch):
    cache_calls: List[str] = []
    monkeypatch.setattr("coverharness.runtime.local_worker.free_cuda_cache", lambda: cache_calls.append("freed"))

    worker = LocalWorkerBackend(terminate_timeout=0.5)
    assert worker.is_available() is True

    # 1. Normal terminate on engine switch
    proc1 = MagicMock()
    proc1.poll.return_value = None
    worker._active_engine = "rvc_applio"
    worker._active_proc = proc1

    worker.switch_engine("yingmusic_svc")
    proc1.terminate.assert_called_once()
    proc1.wait.assert_called_once_with(timeout=0.5)
    proc1.kill.assert_not_called()
    assert worker._active_proc is None
    assert worker._active_engine == "yingmusic_svc"
    assert len(cache_calls) == 1

    # 2. Timeout triggers kill()
    proc2 = MagicMock()
    proc2.poll.return_value = None
    proc2.wait.side_effect = [subprocess.TimeoutExpired(cmd="fake", timeout=0.5), 0]
    worker._active_proc = proc2

    worker.switch_engine("seed_vc")
    proc2.terminate.assert_called_once()
    proc2.kill.assert_called_once()
    assert proc2.wait.call_count == 2
    assert len(cache_calls) == 2

    # 3. release() terminates any remaining active process
    proc3 = MagicMock()
    proc3.poll.return_value = None
    worker._active_proc = proc3
    worker.release()
    proc3.terminate.assert_called_once()
    assert worker._active_engine is None
    assert len(cache_calls) == 3


def test_local_worker_submit_callable_and_cmd(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("coverharness.runtime.local_worker.configure_local_cuda", lambda **_: True)
    worker = LocalWorkerBackend()

    res_fn = worker.submit(
        {
            "engine": "rvc_applio",
            "callable": lambda a, b=0: a + b,
            "args": (2,),
            "kwargs": {"b": 5},
        }
    )
    assert res_fn["ok"] is True
    assert res_fn["result"] == 7
    assert res_fn["effective_backend"] == "local_4060"
    assert res_fn["fallback_used"] is False
    assert res_fn["cuda_configured"] is True

    res_cmd = worker.submit(
        {
            "engine": "default",
            "skip_cuda_init": True,
            "cmd": [sys.executable, "-c", "print('hello-local')"],
        }
    )
    assert res_cmd["ok"] is True
    assert res_cmd["cuda_configured"] is False
    assert "hello-local" in res_cmd["stdout"]

    with pytest.raises(ValueError):
        worker.submit({"skip_cuda_init": True})


def test_colab_worker_happy_path_proxy_and_auto_stop(monkeypatch: pytest.MonkeyPatch):
    calls: List[Dict[str, Any]] = []

    def _mock_runner(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
        calls.append({"cmd": cmd, "env": env})
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr("coverharness.runtime.colab_worker.shutil.which", lambda name: f"/bin/{name}")
    cfg = CoverHarnessConfig(runtime=RuntimeConfig(proxy_url="http://127.0.0.1:7897"))
    worker = ColabA100WorkerBackend(config=cfg, _runner=_mock_runner)

    assert worker.is_available() is True
    result = worker.submit(
        {
            "gdrive_uploads": [{"local": "notebooks/colab_worker.ipynb", "parent": "FOLDER_123"}],
            "mount_drive": True,
            "uploads": [{"local": "local_in.wav", "remote": "/content/in.wav"}],
            "script": "run_batch.py",
            "script_args": ["--seeds", "8"],
            "downloads": [{"remote": "/content/out.wav", "local": "local_out.wav"}],
            "gdrive_downloads": [{"file_id": "FILE_999", "out": "weights.pth"}],
        }
    )

    assert result["ok"] is True
    assert result["gpu_type"] == "A100"
    assert result["effective_backend"] == "colab_a100"
    assert result["fallback_used"] is False
    assert result["released"] is True

    cmds = [c["cmd"] for c in calls]
    assert cmds[0] == [
        "gdrive",
        "mutate",
        "upload",
        "notebooks/colab_worker.ipynb",
        "--parent",
        "FOLDER_123",
        "--mime-type",
        "application/vnd.google.colaboratory",
    ]
    assert cmds[1] == ["colab", "new", "--gpu", "A100"]
    assert cmds[2] == ["colab", "drivemount"]
    assert cmds[3] == ["colab", "upload", "local_in.wav", "/content/in.wav"]
    assert cmds[4] == ["colab", "run", "run_batch.py", "--seeds", "8"]
    assert cmds[5] == ["colab", "download", "/content/out.wav", "local_out.wav"]
    assert cmds[6] == ["gdrive", "readonly", "download", "FILE_999", "--out", "weights.pth"]
    assert cmds[-1] == ["colab", "stop"]

    for entry in calls:
        assert entry["env"]["HTTP_PROXY"] == "http://127.0.0.1:7897"
        assert entry["env"]["HTTPS_PROXY"] == "http://127.0.0.1:7897"

    # Also verify gdrive_quota helper
    worker.gdrive_quota()
    assert calls[-1]["cmd"] == ["gdrive", "readonly", "quota"]


def test_colab_worker_session_exec_file_and_ephemeral_run(monkeypatch: pytest.MonkeyPatch):
    calls: List[List[str]] = []

    def _mock_runner(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="CH_TRAIN_RESULT:{\"status\":\"completed\"}", stderr="")

    monkeypatch.setattr("coverharness.runtime.colab_worker.shutil.which", lambda name: f"/bin/{name}")
    worker = ColabA100WorkerBackend(_runner=_mock_runner)

    # 1. Persistent session mode (colab 0.8.0: new -s -> drivemount -s -> exec -s -f -> stop -s)
    res_s = worker.submit(
        {
            "session": "ch_train_nina",
            "mount_drive": True,
            "exec_file": "train.py",
            "timeout": 0,
        }
    )
    assert res_s["ok"] is True
    assert res_s["session"] == "ch_train_nina"
    assert calls == [
        ["colab", "new", "--gpu", "A100", "-s", "ch_train_nina"],
        ["colab", "drivemount", "-s", "ch_train_nina"],
        ["colab", "exec", "-s", "ch_train_nina", "-f", "train.py", "--timeout", "0"],
        ["colab", "stop", "-s", "ch_train_nina"],
    ]

    # 2. Ephemeral run mode (colab 0.8.0: colab run --gpu A100 --timeout 0 script.py)
    calls.clear()
    res_e = worker.submit({"ephemeral_run": True, "script": "once.py", "timeout": 0})
    assert res_e["ok"] is True
    assert calls == [["colab", "run", "--gpu", "A100", "--timeout", "0", "once.py"]]


def test_colab_worker_always_stops_on_remote_exception(monkeypatch: pytest.MonkeyPatch):
    cmds: List[List[str]] = []

    def _failing_runner(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
        cmds.append(cmd)
        if cmd[:2] == ["colab", "run"]:
            raise RuntimeError("remote CUDA OOM during colab run")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("coverharness.runtime.colab_worker.shutil.which", lambda name: f"/bin/{name}")
    worker = ColabL4WorkerBackend(_runner=_failing_runner)

    with pytest.raises(RuntimeError, match="remote CUDA OOM"):
        worker.submit({"script": "boom.py"})

    assert ["colab", "new", "--gpu", "L4"] in cmds
    assert cmds[-1] == ["colab", "stop"], "远程异常时 finally 仍必须调用 colab stop！"
    assert worker._session_active is False


def test_colab_worker_fallback_to_local_when_unavailable(monkeypatch: pytest.MonkeyPatch):
    called_runner = False

    def _never_called(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
        nonlocal called_runner
        called_runner = True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("coverharness.runtime.colab_worker.shutil.which", lambda _: None)
    monkeypatch.setattr("coverharness.runtime.local_worker.configure_local_cuda", lambda **_: False)

    worker = ColabL4WorkerBackend(_runner=_never_called)
    assert worker.is_available() is False

    res = worker.submit(
        {
            "fallback_to_local": True,
            "callable": lambda: "local-done",
        }
    )
    assert res["ok"] is True
    assert res["result"] == "local-done"
    assert res["fallback_used"] is True
    assert res["effective_backend"] == "local_4060"
    assert res["requested_backend"] == "colab_l4"
    assert called_runner is False

    with pytest.raises(RuntimeError, match="不可用"):
        worker.submit({"fallback_to_local": False, "script": "task.py"})


def test_ssh_worker_scp_ssh_scp_and_cleanup(monkeypatch: pytest.MonkeyPatch):
    calls: List[Dict[str, Any]] = []

    def _mock_runner(cmd: List[str], env: Dict[str, str]) -> subprocess.CompletedProcess:
        calls.append({"cmd": cmd, "env": env})
        return subprocess.CompletedProcess(cmd, 0, stdout="remote-ok", stderr="")

    monkeypatch.setattr("coverharness.runtime.ssh_worker.shutil.which", lambda name: f"/usr/bin/{name}")
    worker = SshWorkerBackend(
        host="gpu.example.com",
        port=2222,
        user="ubuntu",
        key_path="/keys/id_ed25519",
        remote_dir="/tmp/ch_job_01",
        proxy_url="http://127.0.0.1:7897",
        _runner=_mock_runner,
    )
    assert worker.is_available() is True

    res = worker.submit(
        {
            "uploads": [{"local": "in.wav", "remote": "/tmp/ch_job_01/in.wav"}],
            "remote_cmd": ["coverharness", "convert", "--job-dir", "/tmp/ch_job_01"],
            "downloads": [{"remote": "/tmp/ch_job_01/out.wav", "local": "out.wav"}],
            "cleanup_remote": True,
        }
    )

    assert res["ok"] is True
    assert res["effective_backend"] == "ssh_remote"
    assert worker._tracked_sessions == []

    cmds = [c["cmd"] for c in calls]
    assert len(cmds) == 4
    assert cmds[0] == [
        "scp",
        "-P",
        "2222",
        "-i",
        "/keys/id_ed25519",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "in.wav",
        "ubuntu@gpu.example.com:/tmp/ch_job_01/in.wav",
    ]
    assert cmds[1][:7] == [
        "ssh",
        "-p",
        "2222",
        "-i",
        "/keys/id_ed25519",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    assert cmds[1][7] == "ubuntu@gpu.example.com"
    assert "cd /tmp/ch_job_01 && coverharness convert --job-dir /tmp/ch_job_01" == cmds[1][8]
    assert cmds[2] == [
        "scp",
        "-P",
        "2222",
        "-i",
        "/keys/id_ed25519",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "ubuntu@gpu.example.com:/tmp/ch_job_01/out.wav",
        "out.wav",
    ]
    assert cmds[3][0] == "ssh"
    assert cmds[3][-1] == "rm -rf /tmp/ch_job_01"
    assert calls[0]["env"]["HTTP_PROXY"] == "http://127.0.0.1:7897"

    # Unavailable without host or without ssh binary
    assert SshWorkerBackend(host=None).is_available() is False
    monkeypatch.setattr("coverharness.runtime.ssh_worker.shutil.which", lambda _: None)
    assert worker.is_available() is False


def test_colab_worker_notebook_valid_nbformat_v45():
    nb_path = REPO_ROOT / "notebooks" / "colab_worker.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))

    assert data["nbformat"] == 4
    assert data["nbformat_minor"] == 5
    cells = data["cells"]
    assert len(cells) >= 4
    assert cells[0]["cell_type"] == "markdown"

    joined = "\n".join("".join(cell.get("source", [])) for cell in cells)
    assert "drive.mount" in joined
    assert "JOB_DIR" in joined
    assert "DRIVE_ROOT" in joined
    assert "STAGE" in joined
    assert "try:" in joined
    assert "finally:" in joined
    assert "runtime.unassign()" in joined
