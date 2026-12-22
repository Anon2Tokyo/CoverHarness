# task1.md — 7 大插件接口、注册表、`entry_points` 发现与控制面缓存/护栏

## 1. 目标与边界

### 目标
- 将 `interfaces.py` 与 `registry.py` 从 5 大插件体系升级为 `ARCHITECTURE_V2.md` 规定的 **7 大插件体系**（新增 `RuntimeBackend` 与 `JudgePlugin`）。
- 为 `PluginRegistry` 增加基于 `importlib.metadata.entry_points` 的外部插件自动发现机制（幂等重入不抛错）。
- 新增控制面基础组件：`core/cache.py`（SHA256 内容寻址缓存）与 `core/guardrails.py`（`AttemptLedgerManager` 账本 + 连续 2 次劣化自动回滚 + 4 行坏句自动诊断处方表）。
- 更新 `pyproject.toml`（版本 `2.0.0`、加入 `pydantic>=2.0`、声明 7 大 `entry-points` 分组）。

### 边界
- **范围内**：`interfaces.py`、`registry.py`、`core/cache.py`、`core/guardrails.py`、`core/__init__.py`、`pyproject.toml`、以及对应纯 CPU 单测。
- **范围外**：各具体插件实现（`runtime/` 在 `task2`、`judges/` 在 `task6`、`orchestrator.py` / `cli.py` 在 `task8`）。

---

## 2. 涉及文件
- 修改 `src/coverharness/interfaces.py`
- 修改 `src/coverharness/registry.py`
- 新建/完善 `src/coverharness/core/__init__.py`
- 新建 `src/coverharness/core/cache.py`
- 新建 `src/coverharness/core/guardrails.py`
- 修改 `pyproject.toml`
- 新建 `tests/test_registry_entrypoints.py`
- 新建 `tests/test_guardrails.py`
- 扩展 `tests/test_manifest_and_cache.py`（补充 `ContentAddressableCache` 单测）

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/interfaces.py`
- `JobContext` 保留所有既有字段与属性，新增：
  - `config: Optional[Any] = None`（类型注释 `Optional[CoverHarnessConfig]`，用 `TYPE_CHECKING` 避免循环导入）
  - `@property def manifest_path(self) -> Path: return self.job_dir / "manifest.json"`
- 保留 5 个既有 ABC：`SeparatorPlugin`, `AnalyzerPlugin`, `ConverterPlugin`, `DspNodePlugin`, `AuditorPlugin`。
- 新增 2 个 ABC：
  - `RuntimeBackend(ABC)`:
    - `plugin_name: str = ""` / `description: str = ""`
    - `@abstractmethod def is_available(self) -> bool`
    - `@abstractmethod def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]`
    - `@abstractmethod def release(self) -> None`
  - `JudgePlugin(ABC)`:
    - `plugin_name: str = ""` / `description: str = ""`
    - `@abstractmethod def judge_phrase(self, ctx: JobContext, phrase: Any, candidates: List[Any], params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]`

### 3.2 `src/coverharness/registry.py`
- 扩展为 7 大全局注册表：
  - `RUNTIME_BACKENDS: PluginRegistry = PluginRegistry("runtime_backends")`
  - `SEPARATORS: PluginRegistry = PluginRegistry("separators")`
  - `ANALYZERS: PluginRegistry = PluginRegistry("analyzers")`
  - `CONVERTERS: PluginRegistry = PluginRegistry("converters")`
  - `DSP_NODES: PluginRegistry = PluginRegistry("dsp_nodes")`
  - `AUDITORS: PluginRegistry = PluginRegistry("auditors")`
  - `JUDGES: PluginRegistry = PluginRegistry("judges")`
- 导出 `ALL_REGISTRIES: Dict[str, PluginRegistry]` 映射 7 个 category 名称。
- `PluginRegistry` 新增方法：
  - `has(self, name: str) -> bool`
  - `unregister(self, name: str) -> Optional[Type[T]]`
  - `register(self, name: str, overwrite: bool = False)`：默认禁止不同类重复覆盖；同个类重复注册幂等通过。
  - `register_class(self, name: str, cls: Type[T], overwrite: bool = False) -> Type[T]`
  - `load_entry_points(self, group: Optional[str] = None) -> List[str]`：使用 `importlib.metadata.entry_points(group=group or f"coverharness.{self.category}")`，加载外部插件类并幂等注册（若插件未自带 `@register` 则通过 `register_class` 自动注册），失败记录警告不崩溃。返回新加载插件名列表。
- 模块级函数：`discover_all_entry_points() -> Dict[str, List[str]]` 遍历 `ALL_REGISTRIES` 调用 `load_entry_points()`。

### 3.3 `src/coverharness/core/cache.py`
- `ContentAddressableCache`:
  - `__init__(self, cache_dir: Path)`：仅记录路径（写盘时再 `mkdir(parents=True, exist_ok=True)`）。
  - `@staticmethod def make_key(source_sha256: str, engine: str, sub_persona: str, seed: int, params: Dict[str, Any], character_id: str = "") -> str`：对规范化 dict 执行 `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=False)` 并计算 SHA256 hex 摘要。**参数顺序不同但键值相同必须产出完全相同的 `cache_key`；任意字段/种子/参数微变必须产出不同 `cache_key`。**
  - `has(self, cache_key: str) -> bool`
  - `get(self, cache_key: str) -> Optional[Path]`：命中时返回缓存音频路径（校验文件存在且非空），未命中返回 `None`。
  - `put(self, cache_key: str, audio_path: Path, metadata: Optional[Dict[str, Any]] = None) -> AudioArtifact`：将音频复制进缓存目录（按 `cache_key[:2]/cache_key<ext>` 分片），同时写入可选 `.meta.json`，并返回由 `audio_artifact_from_file` 生成的 `AudioArtifact`。
  - `get_metadata(self, cache_key: str) -> Optional[Dict[str, Any]]`

### 3.4 `src/coverharness/core/guardrails.py`
- `score_audit_card(card: AuditScoreCard) -> float`：
  - 基于 6 项排雷指标计算单一标量质量分（`passed=True` 给予显著正向基分；奖励高 `speaker_similarity`；惩罚高 `f0_rmse_cents`、`octave_jump_spans`、`roughness_bad_spans`、过高的 `sibilance_crest_db` 与 `silence_leak_rms_db`）。保证明显更差的成绩单严格低于好成绩单。
- `AttemptLedgerManager`:
  - `__init__(self, max_rounds_per_phrase: int = 3, max_consecutive_degradations: int = 2)`
  - `phrase_attempts(self, manifest: SongManifest, phrase_id: str) -> List[AttemptRecord]`
  - `can_retry(self, manifest: SongManifest, phrase_id: str) -> bool`：重试轮数 `< max_rounds_per_phrase` 且未触发锁定。
  - `record_attempt(self, manifest: SongManifest, phrase_id: str, action_reason: str, new_take: CandidateTake, prev_best_take: Optional[CandidateTake] = None) -> AttemptRecord`：计算 `score_delta = new_score - prev_score`（无 `prev_best_take` 时 `score_delta = new_score`），追加到 `manifest.attempt_ledger`，若触发连续劣化自动标记 `rolled_back = True` 并将 `phrase.selected_take_id` 恢复为最佳历史 take。
  - `should_rollback(self, manifest: SongManifest, phrase_id: str) -> bool`：检查该句最近 `max_consecutive_degradations` 条未回滚记录是否全部 `score_delta < 0`。
  - `rollback_to_best(self, manifest: SongManifest, phrase_id: str) -> Optional[str]`：将 `phrase.selected_take_id` 回滚到该句历史最高分 `CandidateTake`（若有）并返回 `take_id`。
- `diagnose_and_prescribe(phrase: PhraseSegment, failed_card: AuditScoreCard, current_params: Dict[str, Any], judge_rejected: bool = False) -> Dict[str, Any]`：
  严格实现 `ARCHITECTURE_V2.md` 自动修坏句 4 行因果表：
  1. **跑调 / 破音 / 掉八度**（`octave_jump_spans > 0` 或 `f0_rmse_cents > max_rmse_cents` 默认 `45.0`）：建议切换到 `yingmusic_svc`（或 `seed_vc` 兜底，`sub_persona="belt"`），拉高 `diffusion_steps`，`num_new_seeds=6`。
  2. **音色不像角色 / 漏原唱**（`speaker_similarity < 0.75`）：若 `phrase.lang != LanguageCode.JA`，设置 `run_soulx_rescue=True`；同时对 `rvc_applio` 将 `index_rate` 提升至 `[0.78, 0.85]` 区间；日语（`lang == JA`）**严禁**触发 `run_soulx_rescue`。
  3. **金属电音 / 齿音刺耳**（`roughness_bad_spans > 0` 或 `sibilance_crest_db > -4.0`）：建议加大去混响/降噪强度、`num_new_seeds=3`、混音阶段对该句 `phrase_overrides` 增强 `dynamic_deesser`，**严禁**添加 `tube_warmth`。
  4. **情绪平淡 / 衔接断层**（`judge_rejected=True`）：将上下文 `pad_left_ms` / `pad_right_ms` 从 `2000` 扩至 `3000`，`num_new_seeds=3`，标记 `apply_ltas_match=True`。
  返回结构包含 `issue_codes: List[str]`, `target_engine: Optional[str]`, `sub_persona: Optional[str]`, `param_updates: Dict[str, Any]`, `mix_phrase_overrides: Dict[str, Any]`, `run_soulx_rescue: bool`, `pad_ms: int`, `num_new_seeds: int`, `apply_ltas_match: bool`, `reasons: List[str]`。

### 3.5 `pyproject.toml`
- `version = "2.0.0"`
- `dependencies` 增加 `"pydantic>=2.0"`
- 增加注释清晰的 7 个 `[project.entry-points."coverharness.<category>"]` 分组说明（内置插件也可通过代码导入注册，避免循环或破坏 editable 安装）。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. 7 大注册表均存在且 `ALL_REGISTRIES` 包含 7 个键；`RuntimeBackend` 与 `JudgePlugin` 为标准 ABC，缺少抽象方法实例化时抛出 `TypeError`。
2. Mock `importlib.metadata.entry_points` 返回虚拟外部插件时，`load_entry_points()` 与 `discover_all_entry_points()` 能正确加载、注册并重复调用保持幂等。
3. `ContentAddressableCache`：键顺序无关性、参数敏感性、miss/put/hit 闭环、返回有效 `AudioArtifact`（含 SHA256）。
4. `AttemptLedgerManager`：最多 3 轮限制正确生效；连续 2 次负 `score_delta` 自动触发 `rolled_back=True` 并恢复最佳 `selected_take_id`。
5. `diagnose_and_prescribe` 覆盖全部 4 类坏句处方（含日语禁用 SoulX、粗糙度绝不建议 `tube_warmth`、盲听打回扩 padding 到 `3000ms`）。
6. 全部既有 `tests/test_harness_core.py` 测试继续全绿。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_registry_entrypoints.py tests/test_guardrails.py tests/test_manifest_and_cache.py tests/test_harness_core.py
```
