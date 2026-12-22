# task2.md — 第 1 类插件：算力执行后端（`runtime/*`）与 Colab Notebook

## 1. 目标与边界

### 目标
- 实现第 1 类插件 `RUNTIME_BACKENDS` 的三大后端：`local_worker.py`（本地 4060 显存保护与子进程切换清显存）、`colab_worker.py`（对接 `tool.md` 中的 `gdrive` 与 `colab` CLI，严格 `try...finally: release()` 自动释放运行时）、`ssh_worker.py`（通用 AutoDL/RunPod 远程执行器）。
- 完善 `notebooks/colab_worker.ipynb`（合法 nbformat v4 JSON，挂载 Google Drive、执行批处理任务、`finally` 自动 `unassign()`）。
- 所有外部 CLI（`colab`/`gdrive`/`ssh`/`scp`）和 `torch` 均使用 lazy import 与可 Mock 调用，绝不触发真实云端任务或 GPU 推理。

### 边界
- **范围内**：`src/coverharness/runtime/__init__.py`、`local_worker.py`、`colab_worker.py`、`ssh_worker.py`、`notebooks/colab_worker.ipynb`、`tests/test_runtime_workers.py`。
- **范围外**：不实际调用云端 `colab new` / `gdrive mutate`，全部单测用 `unittest.mock` 隔离。

---

## 2. 涉及文件
- 完善 `src/coverharness/runtime/__init__.py`
- 新建 `src/coverharness/runtime/local_worker.py`
- 新建 `src/coverharness/runtime/colab_worker.py`
- 新建 `src/coverharness/runtime/ssh_worker.py`
- 完善 `notebooks/colab_worker.ipynb`
- 新建 `tests/test_runtime_workers.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/runtime/local_worker.py`
- 注册名：`@RUNTIME_BACKENDS.register("local_4060")`，并导出别名注册 `"local_worker"`（可通过 `RUNTIME_BACKENDS.register("local_worker")(LocalWorkerBackend)` 或独立子类注册，保证无覆盖冲突）。
- 函数 `configure_local_cuda(memory_fraction: float = 0.85, allow_tf32: bool = True) -> bool`：
  - **lazy import** `torch`；若 `torch` 不可用或 `not torch.cuda.is_available()`，安全返回 `False` 不抛错。
  - 若 CUDA 可用：调用 `torch.cuda.set_per_process_memory_fraction(memory_fraction)` 并设置 `torch.backends.cuda.matmul.allow_tf32 = allow_tf32`，返回 `True`。
- 函数 `batch_by_engine(tasks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]`：
  - 按 `task.get("engine", "default")` 分组，确保同引擎任务连续批跑减少换模次数。
- 类 `LocalWorkerBackend(RuntimeBackend)`:
  - `is_available() -> bool`: 恒返回 `True`。
  - 维护 `self._active_engine: Optional[str]` 与 `self._active_proc: Optional[subprocess.Popen]`。
  - `switch_engine(engine: str) -> None`：若切换了不同引擎且 `_active_proc` 仍在运行，调用 `terminate()` -> `wait(timeout=...)`（超时则 `kill()`）并调用 `free_cuda_cache()`。
  - `submit(job_spec: Dict[str, Any]) -> Dict[str, Any]`：
    - 支持两种任务形式：(a) `job_spec["callable"]` 本地同步执行；(b) `job_spec["cmd"]` 子进程执行（切换引擎前先 `switch_engine`）。
    - 执行前调用 `configure_local_cuda(memory_fraction=...)`（可通过 `job_spec.get("skip_cuda_init")` 控制）。
  - `release() -> None`：终止残留 `_active_proc` 并调用 `free_cuda_cache()`。

### 3.2 `src/coverharness/runtime/colab_worker.py`
- 注册名：`colab_l4`、`colab_a100`、`colab_worker`（继承自 `ColabWorkerBackend`，预设 `gpu_type` 分别为 `"L4"` / `"A100"` / 默认 `"L4"`）。
- 严格遵循 `tool.md` 的 CLI 调用约定：
  - `gdrive readonly quota` / `gdrive mutate upload <local> --parent <id>` / `gdrive readonly download <id> --out <local>`
  - `colab new` / `colab drivemount` / `colab upload` / `colab run` / `colab download` / `colab stop`
- 构造子进程环境变量时，若 `config.runtime.proxy_url` 非空，自动注入 `HTTP_PROXY` 与 `HTTPS_PROXY`。
- 可注入 `_runner: Optional[Callable[[List[str], Dict[str, str]], subprocess.CompletedProcess]] = None` 以便单测纯 Mock 隔离。
- `is_available() -> bool`：通过 `shutil.which("colab")`（或自定义 `colab_bin`）判定可用性。
- `submit(job_spec: Dict[str, Any]) -> Dict[str, Any]`：
  - 若不可用且 `job_spec.get("fallback_to_local", True)` 为 True，优雅委托 `LocalWorkerBackend().submit(job_spec)` 并在结果中标记 `fallback_used: True, effective_backend: "local_4060"`。
  - 正常云端流程：
    1. （可选）通过 `gdrive` 上传输入素材/同步权重；
    2. 创建/连接会话（`colab new`）并可选 `colab drivemount`；
    3. `colab upload` + `colab run <script>`；
    4. `colab download` 拉回产物；
    5. **强制在 `finally:` 块中调用 `self.release()`（执行 `colab stop`）**，即使中间步骤抛出异常也绝不漏关 GPU！
- `release() -> None`：若存在活跃会话（或无条件 `colab stop`），安全执行并忽略释放阶段的次要异常。

### 3.3 `src/coverharness/runtime/ssh_worker.py`
- 注册名：`ssh_remote`、`ssh_worker`。
- 支持配置 `host`, `port=22`, `user="root"`, `key_path`, `remote_dir="/root/coverharness"`, `proxy_url`。
- 可注入 `_runner` 以便 Mock；`is_available()` 检查 `host` 非空且 `shutil.which("ssh")` 存在。
- `submit(job_spec)`：构造 `scp` 上传 -> `ssh` 远程执行 -> `scp` 回传产物 -> 可选远端临时目录清理。
- `release()`：清理本地追踪的临时会话状态（兼容无状态 SSH 连接）。

### 3.4 `notebooks/colab_worker.ipynb`
- 必须是合法的 Jupyter nbformat v4.5 JSON 文件。
- 包含以下有序 cells：
  1. Markdown 说明 cell（用途、Drive 挂载路径、自动释放警告）
  2. Google Drive 挂载 cell（`from google.colab import drive; drive.mount('/content/drive')`）
  3. 环境变量与任务参数 cell（`JOB_DIR`, `DRIVE_ROOT`, `STAGE`）
  4. `try ... finally` 执行与自动释放 cell（执行 `coverharness` 批处理命令，并在 `finally:` 调用 `from google.colab import runtime; runtime.unassign()`）。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. `RUNTIME_BACKENDS.names()` 包含 `local_4060`, `local_worker`, `colab_l4`, `colab_a100`, `colab_worker`, `ssh_remote`, `ssh_worker`。
2. `LocalWorkerBackend`：`batch_by_engine` 正确分组；切换引擎时旧进程必被 `terminate()`；`configure_local_cuda` 在 Mock CUDA 可用时调用 `set_per_process_memory_fraction(0.85)` 和 `allow_tf32=True`，无 CUDA 时安全返回 `False`。
3. `ColabWorkerBackend`：
   - Mock 正常执行时，命令序列包含代理环境变量、上传/执行/下载，并且结尾一定调用 `colab stop`。
   - **关键防坑测试**：Mock 远程执行抛出 `RuntimeError` 时，`finally` 依然必须触发 `colab stop`！
   - `colab` 不可用时，`fallback_to_local=True` 自动降级本地执行并标记 `fallback_used=True`。
4. `SshWorkerBackend`：Mock 验证 `scp`/`ssh`/`scp` 完整命令构建与端口/密钥参数传递。
5. `notebooks/colab_worker.ipynb` 可被 `json.loads` 解析，包含 `nbformat == 4`、`drive.mount`、`runtime.unassign()` 与 `finally`。
6. `sys.modules` 导入 `coverharness.runtime` 后不包含 `torch`。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_runtime_workers.py tests/test_harness_core.py
```
