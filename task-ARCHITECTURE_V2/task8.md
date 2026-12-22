# task8.md — 全自动控制面、v2.0 CLI、配置模板/文档收尾与旧代码/测试彻底迁移

## 1. 目标与边界

### 目标
- 实现全自动状态机控制面 `src/coverharness/core/orchestrator.py`（围绕 `SongManifest` / `manifest.json` 运转，打通 Stage 1–5、SHA256 缓存秒跳、坏句自动重修与回滚、`subagent_handoff` 优雅暂停与断点续跑）。
- 升级 `src/coverharness/cli.py`，提供完整 v2.0 子命令（`run | prep | guide | convert | audit | judge | mix | train | list-plugins`）并保留旧兼容子命令（`analyze | init-recipe | profile-character | extract-refs | blind-pack`），确保全部 `--help` 零重依赖秒开无 import 错误。
- 改造 `src/coverharness/__init__.py` 为**零 import 副作用**，自动加载 7 大插件包并执行 `discover_all_entry_points()`。
- 完善 `profiles/profile_lite.toml`、`profiles/profile_pro.toml`、`docs/plugin_development.md`、`README.md`。
- 确认仓库内零残留引用后，删除旧冗余模块：`env.py`, `f0.py`, `character.py`, `recipe.py`, `blind.py`, `converters/rvc_v2.py`。
- 迁移 `tests/test_harness_core.py` 中所有旧模块导入至 `schema.*` / `utils.*` / `judges.*` / `converters.rvc_applio`（**严禁删除任何原有测试用例**）。
- 新增 `tests/test_orchestrator_and_cli.py` 端到端 Mock 闭环测试。
- 执行 `pip install -e . --no-deps --no-build-isolation` 刷新 editable 元数据（禁止下载任何依赖）。

### 边界
- **范围内**：全量收口整合、旧文件清理、测试迁移、文档与配置模板完善、CLI `--help` 全量验证。
- **范围外**：不下载任何模型权重、不触发真实 GPU/Colab/API 调用。

---

## 2. 涉及文件
- 新建 `src/coverharness/core/orchestrator.py`
- 修改 `src/coverharness/cli.py`
- 修改 `src/coverharness/__init__.py`
- 完善 `profiles/profile_lite.toml`
- 完善 `profiles/profile_pro.toml`
- 完善 `docs/plugin_development.md`
- 更新 `README.md`
- 删除（确认零引用后）：
  - `src/coverharness/env.py`
  - `src/coverharness/f0.py`
  - `src/coverharness/character.py`
  - `src/coverharness/recipe.py`
  - `src/coverharness/blind.py`
  - `src/coverharness/converters/rvc_v2.py`
- 修改 `tests/test_harness_core.py`（仅迁移旧导入路径，保留全部测试函数！）
- 新建 `tests/test_orchestrator_and_cli.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/core/orchestrator.py`
类 `CoverHarnessOrchestrator`:
- `__init__(self, config: CoverHarnessConfig, job_dir: Path, cache: Optional[ContentAddressableCache] = None, ledger: Optional[AttemptLedgerManager] = None)`
- 核心阶段方法（全部支持可注入回调/Mock 以便纯 CPU 端到端测试）：
  1. `run_prep(self, source: str, character_id: str, lyrics: str = "", separator_name: str = "roformer_4stem", lang: LanguageCode = LanguageCode.ZH, global_pitch: int = 0) -> SongManifest`：分离四轨 + 运行 `lyric_aligner` + `acoustic_profiler` -> 落盘 `manifest.json`。
  2. `run_guide(self, manifest: SongManifest, formant_shift_ratio: float = 1.0, force_soulx: bool = False) -> SongManifest`：Stage 2 对每句运行 `preprocess_source_phrase`（默认 44.1k 直通，日语硬跳过 SoulX）。
  3. `run_convert(self, manifest: SongManifest, seeds_per_phrase: int = 2, song_style: str = "contrast", character_profile: Optional[Dict[str, Any]] = None, converter_override: Optional[Callable] = None) -> SongManifest`：
     - 每句每种子先查 `ContentAddressableCache`；命中则 0 秒复用音频产物并记入 `candidates`；
     - 未命中则根据 `phrase_router.plan_phrase_conversion` 路由并生成 `CandidateTake`，写入缓存并保存 `manifest.json`。
  4. `run_audit_and_heal(self, manifest: SongManifest, auditor_fn: Optional[Callable] = None, heal_fn: Optional[Callable] = None) -> SongManifest`：
     - 对无 `audit` 的候选执行 6 项硬排雷聚合得到 `AuditScoreCard`；
     - 若某句 0 条过关，查阅 `AttemptLedgerManager` + `diagnose_and_prescribe` 仅重修该句（最多 3 轮，连续 2 次劣化自动回滚），保存 `manifest.json`。
  5. `run_judge(self, manifest: SongManifest, judge_mode: Optional[str] = None, judge_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]`：
     - 使用配置的 `JUDGES` 插件对每个已有合格候选但尚未定稿的乐句进行盲选；
     - 若任一句返回 `status == "pending_handoff"`，保存 `manifest.json` 并返回 `{"status": "awaiting_subagent_handoff", "pending_phrases": [...], "manifest_path": ...}`；
     - 全部完成后写回 `selected_take_id` / `double_track_take_id`，保存 `manifest.json` 并返回 `{"status": "completed", ...}`。
  6. `run_mix(self, manifest: SongManifest, output_flac: Optional[Path] = None, lossless_48k24: bool = True) -> Dict[str, Any]`：
     - 取出各句 `selected_take_id` 对应波形，调用 `stitch_phrases_with_crossfade(..., apply_ltas_between_engines=True)`；
     - 若 `dense_chorus` 存在 `double_track_take_id`，挂载 `hetero_double_track` 节点；
     - 串联核心 DSP 节点与 `TwoPassLoudnormNode(lossless_master_48k24=lossless_48k24)` 输出母带并运行 `mix_reference_auditor`。
  7. `run_all(...) -> Dict[str, Any]`：串联 Stage 1→5，遇到 `awaiting_subagent_handoff` 立即优雅返回暂停信息，下次带 `verdict.json` 重跑自动续跑！

### 3.2 `src/coverharness/cli.py`
- 顶层支持全局参数 `--config` 与 `--profile`（仅在命令执行时 `load_config` + `apply_runtime_env`，**解析 `--help` 与 `import coverharness.cli` 绝无副作用**）。
- v2.0 子命令：
  - `run`（全自动状态机入口，支持断点续跑）
  - `prep`（分离 + 乐句切分 + `manifest.json`）
  - `guide`（Stage 2 源声预处理）
  - `convert`（保留旧 `--recipe` 流程兼容，同时支持 `--manifest` 批量抽卡）
  - `audit`（6 项硬排雷门禁）
  - `judge`（含 `--action auto|pack|commit`，支持 Subagent 文件握手）
  - `mix`（保留旧 `--recipe` 流程兼容，同时支持 `--manifest` 48k24bit 母带交付）
  - `train`（Stage 0 自动洗数据 / clean KLM 5.0→4.9 回退 / belt YingMusic 微调 / 最优 epoch 选择）
  - `list-plugins`（列出全部 7 大注册表与角色）
- 保留旧兼容子命令：`analyze`, `init-recipe`, `profile-character`, `extract-refs`, `blind-pack`。

### 3.3 `src/coverharness/__init__.py`
- **禁止**在 `__init__.py` 调用 `init_environment()`、`mkdir` 或设置 `os.environ`！
- 导入全部 7 个内置插件子包：`runtime`, `separators`, `analyzers`, `converters`, `dsp`, `auditors`, `judges`。
- 调用 `discover_all_entry_points()`。
- `__all__ = ["RUNTIME_BACKENDS", "SEPARATORS", "ANALYZERS", "CONVERTERS", "DSP_NODES", "AUDITORS", "JUDGES"]`。

### 3.4 配置模板与文档
- `profiles/profile_lite.toml`：纯本地 8GB 单机版（全 `local_4060`、`judge.mode = "noop"`、零云端/零 API）。
- `profiles/profile_pro.toml`：完整对齐 `ARCHITECTURE_V2.md`（`train_and_separate = "colab_a100"`, `batch_convert = "colab_l4"`, `quick_heal_and_mix = "local_4060"`, `judge.mode = "subagent_handoff"`, `clean_primary = "refinegan_klm50_44k"`, `clean_fallback = "hifigan_klm49_48k"`）。
- `docs/plugin_development.md`：说明 7 大注册表 ABC、`entry_points` 声明示例、开发与纯 CPU 测试规范。
- `README.md`：更新 CoverHarness v2.0 概览、7 大插件、6 步闭环、Lite/Pro 快速上手。

### 3.5 旧文件清理与 `tests/test_harness_core.py` 迁移
- 确认 `src/` 和 `tests/` 中再无 `coverharness.env`、`coverharness.f0`、`coverharness.character`、`coverharness.recipe`、`coverharness.blind`、`coverharness.converters.rvc_v2` 的任何导入后删除对应旧文件。
- 逐条迁移 `tests/test_harness_core.py` 中的旧导入，保持原有 34 个测试函数**一个不删、全部通过**。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. 全量 `tests/test_orchestrator_and_cli.py` 验证：
   - `CoverHarnessOrchestrator` 缓存命中跳过、坏句单句重修、连续劣化回滚；
   - `subagent_handoff` 暂停返回 `awaiting_subagent_handoff`，写入 `verdict.json` 后重跑无缝续跑至 `completed`；
   - `noop` 模式下端到端 Mock 闭环跑通。
2. `import coverharness` 后 `sys.modules` 不含 `torch`, `pedalboard`, `librosa`, `soxr`, `parselmouth`，且未创建 `cache/` 目录。
3. 全部旧冗余文件已删除，全库 `Select-String` 无残留旧导入。
4. 全量 `pytest -q` 退出码为 `0`（零失败）。
5. 所有 CLI 子命令 `--help` 退出码均为 `0` 无 import 错误。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q
```
