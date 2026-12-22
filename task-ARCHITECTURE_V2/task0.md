# task0.md — 地基数据契约、无副作用配置与工具层（`schema/*`, `utils/*`）

## 1. 目标与边界

### 目标
- 将旧版散落在顶层的 `env.py`（有 import 副作用）、`f0.py`、`character.py`、`recipe.py` 收敛进 Pydantic v2 驱动的 `src/coverharness/schema/` 与零业务耦合的 `src/coverharness/utils/`。
- 严格遵循 `ARCHITECTURE_V2.md` 中的 `SongManifest` / `PhraseSegment` / `CandidateTake` / `AuditScoreCard` / `AudioArtifact` / `AttemptRecord` / `LanguageCode` 数据契约。
- 确保 `schema/config.py` 与 `utils/audio.py` 在 `import` 阶段**零副作用**（不创建目录、不修改 `os.environ`、不导入任何重量级 ML 依赖）。
- 保留所有旧函数向后兼容导出，确保原有 `tests/test_harness_core.py` 全绿不受破坏。

### 边界
- **范围内**：新增 `schema/` 全部 Pydantic v2 模型及兼容辅助函数，原样迁入 `utils/f0.py`，新增 `utils/audio.py`，编写纯 CPU 单测 `tests/test_manifest_and_cache.py`（本任务聚焦 manifest/config/character/recipe/audio 部分）。
- **范围外**：本任务**不删除**旧文件 `env.py`、`f0.py`、`character.py`、`recipe.py`（统一在 `task8.md` 清理）；不修改 `cli.py` 与插件注册表（`task1.md` / `task8.md` 处理）。

---

## 2. 涉及文件
- 新建 `src/coverharness/schema/__init__.py`
- 新建 `src/coverharness/schema/config.py`
- 新建 `src/coverharness/schema/manifest.py`
- 新建 `src/coverharness/schema/character.py`
- 新建 `src/coverharness/schema/recipe.py`
- 新建 `src/coverharness/utils/__init__.py`
- 新建 `src/coverharness/utils/f0.py`（自 `src/coverharness/f0.py` 原样迁入）
- 新建 `src/coverharness/utils/audio.py`
- 新建 `tests/test_manifest_and_cache.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/schema/config.py`
使用 Pydantic v2 定义分层配置模型，严禁在模块 import 时调用 `mkdir`、`os.environ[...] = ...` 或探测 GPU/FFmpeg：

- `PathsConfig(BaseModel)`:
  - `models_dir: Path = Path("models")`
  - `cache_dir: Path = Path("cache")`
  - `workspace_dir: Path = Path("workspace")`
  - `output_dir: Path = Path("output")`
  - `engine_dir: Path = Path("engine")`
- `BinariesConfig(BaseModel)`:
  - `ffmpeg: Optional[str] = None`
  - `ffprobe: Optional[str] = None`
- `BackendsConfig(BaseModel)`:
  - `applio_dir: Path = Path("engine/Applio")`
  - `seed_vc_dir: Path = Path("engine/seed-vc")`
  - `yingmusic_dir: Optional[Path] = None`
  - `soulx_dir: Optional[Path] = None`
  - `campplus_ckpt: Optional[Path] = None`
  - `eres2netv2_ckpt: Optional[Path] = None`
- `RuntimeConfig(BaseModel)`:
  - `train_and_separate: str = "local_4060"`
  - `batch_convert: str = "local_4060"`
  - `quick_heal_and_mix: str = "local_4060"`
  - `isolate_cache: bool = True`
  - `cuda_visible_devices: str = "0"`
  - `cuda_memory_fraction: float = 0.85`
  - `proxy_url: Optional[str] = None`
  - `colab_drive_root: str = "/content/drive/MyDrive/CoverHarness"`
  - `ssh_host: Optional[str] = None`
  - `ssh_port: int = 22`
  - `ssh_user: Optional[str] = None`
  - `ssh_key_path: Optional[str] = None`
  - `ssh_remote_dir: str = "/root/coverharness"`
- `JudgeConfig(BaseModel)`:
  - `mode: Literal["subagent_handoff", "api_audio", "noop"] = "subagent_handoff"`
  - `api_model: Optional[str] = None`
  - `api_key_env: str = "GEMINI_API_KEY"`
- `TrainingConfig(BaseModel)`:
  - `clean_primary: str = "refinegan_klm50_44k"`
  - `clean_fallback: str = "hifigan_klm49_48k"`
  - `belt_engine: str = "yingmusic_svc"`
  - `epoch_candidates: List[int] = Field(default_factory=lambda: [150, 200, 250, 300])`
- `CoverHarnessConfig(BaseModel)`:
  - `base_dir: Path = Field(default_factory=Path.cwd)`
  - `paths: PathsConfig = Field(default_factory=PathsConfig)`
  - `binaries: BinariesConfig = Field(default_factory=BinariesConfig)`
  - `backends: BackendsConfig = Field(default_factory=BackendsConfig)`
  - `runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)`
  - `judge: JudgeConfig = Field(default_factory=JudgeConfig)`
  - `training: TrainingConfig = Field(default_factory=TrainingConfig)`
  - 提供只读属性（动态 resolve）：`hf_cache_dir`, `torch_cache_dir`, `tmp_cache_dir`, `separator_model_dir`, `applio_config_dir`, `bin_dir`。
- 模块函数：
  - `load_config(config_path: Optional[Path] = None, profile_path: Optional[Path] = None) -> CoverHarnessConfig`：支持深度合并 `profile_path` -> `config_path`（或 `COVERHARNESS_CONFIG` / cwd `coverharness.toml`）-> 环境变量覆盖（`COVERHARNESS_MODELS_DIR`, `COVERHARNESS_CACHE_DIR`, `COVERHARNESS_WORKSPACE_DIR`, `COVERHARNESS_OUTPUT_DIR`, `COVERHARNESS_ENGINE_DIR`, `COVERHARNESS_APPLIO_DIR`, `COVERHARNESS_SEEDVC_DIR`, `COVERHARNESS_CAMPPLUS_CKPT`, `COVERHARNESS_ERES2NETV2_CKPT`, `COVERHARNESS_FFMPEG`, `COVERHARNESS_FFPROBE`, `COVERHARNESS_ISOLATE_CACHE`, `COVERHARNESS_PROXY_URL`），相对路径基于配置文件所在目录解析。使用 stdlib `tomllib`（Python < 3.11 fallback `tomli`）。
  - `get_config() -> CoverHarnessConfig` / `set_config(cfg: CoverHarnessConfig) -> None` / `reset_config() -> None`。
  - `apply_runtime_env(cfg: CoverHarnessConfig) -> None`：**仅在显式调用时**创建缓存目录、设置 `HF_HOME`/`TORCH_HOME`/`TEMP`/`APPLIO_CONFIG_DIR`/`CUDA_VISIBLE_DEVICES`/`PATH`（及可选 `HTTP_PROXY`/`HTTPS_PROXY`）。

### 3.2 `src/coverharness/schema/manifest.py`
严格对齐 `ARCHITECTURE_V2.md` 中的模型定义：
- `LanguageCode(str, Enum)`: `ZH = "zh"`, `YUE = "yue"`, `EN = "en"`, `JA = "ja"`
- `AudioArtifact(BaseModel)`: `uri: Path`, `sample_rate: int = 44100`, `channels: Literal[1, 2] = 1`, `duration_ms: int`, `sha256: str`, `integrated_lufs: Optional[float] = None`
- `AuditScoreCard(BaseModel)`: `speaker_similarity: float`, `f0_rmse_cents: float`, `octave_jump_spans: int`, `roughness_bad_spans: int`, `sibilance_crest_db: float`, `silence_leak_rms_db: float`, `judge_backend: Optional[Literal["subagent_handoff", "api_audio", "noop"]] = None`, `judge_emotion_rank: Optional[int] = None`, `judge_emotion_notes: Optional[str] = None`, `passed: bool`
- `CandidateTake(BaseModel)`: `take_id: str`, `cache_key: str`, `backend: Literal["local_4060", "colab_l4", "colab_a100", "ssh_remote"]`, `engine: Literal["rvc_applio", "yingmusic_svc", "seed_vc", "ddsp_reflow"]`, `sub_persona: Literal["clean", "belt"]`, `seed: int`, `params: Dict[str, float | int | str | bool]`, `artifact: AudioArtifact`, `audit: Optional[AuditScoreCard] = None`
- `PhraseSegment(BaseModel)`: `phrase_id: str`, `core_start_ms: int`, `core_end_ms: int`, `pad_left_ms: int = 2000`, `pad_right_ms: int = 2000`, `lang: LanguageCode`, `lyrics: str`, `section_role: Literal["sparse_verse", "pre_chorus", "dense_chorus", "bridge"]`, `f0_p50_hz: float`, `f0_p95_hz: float`, `energy_rms_db: float`, `source_slice: AudioArtifact`, `guide_slice: Optional[AudioArtifact] = None`, `candidates: List[CandidateTake] = Field(default_factory=list)`, `selected_take_id: Optional[str] = None`, `double_track_take_id: Optional[str] = None`
- `AttemptRecord(BaseModel)`: `attempt_seq: int`, `phrase_id: str`, `action_reason: str`, `prev_best_take_id: Optional[str]`, `new_take_id: str`, `score_delta: float`, `rolled_back: bool = False`
- `SongManifest(BaseModel)`: `schema_version: Literal["2.0"] = "2.0"`, `job_id: str`, `character_id: str`, `global_pitch_shift_semitones: int`, `stems: Dict[Literal["lead_dry", "harmony_dry", "instrumental"], AudioArtifact]`, `phrases: List[PhraseSegment]`, `attempt_ledger: List[AttemptRecord] = Field(default_factory=list)`
  - 辅助方法：`get_phrase(phrase_id: str) -> Optional[PhraseSegment]`, `get_take(phrase_id: str, take_id: str) -> Optional[CandidateTake]`, `next_attempt_seq() -> int`
- 持久化函数：`load_manifest(path: Path) -> SongManifest`, `save_manifest(manifest: SongManifest, path: Path) -> Path`（原子写入或 UTF-8 `model_dump_json(indent=2)`）。

### 3.3 `src/coverharness/schema/character.py`
- Pydantic v2 模型：
  - `VocalRange(BaseModel)`: `comfortable_min_hz: float`, `target_p50_hz: float`, `target_p90_hz: float`, `ceiling_hz: float`
  - `ModelArtifacts(BaseModel)`: `clean_primary_pth: Optional[Path] = None`, `clean_fallback_pth: Optional[Path] = None`, `clean_index: Optional[Path] = None`, `belt_yingmusic_ckpt: Optional[Path] = None`, `seedvc_ft_ckpt: Optional[Path] = None`, `seedvc_ft_cfg: Optional[Path] = None`
  - `CharacterProfile(BaseModel)`（`model_config = ConfigDict(extra="allow")`）：`character: str`, `display_name: Optional[str] = None`, `vocal_range: Optional[VocalRange] = None`, `acoustic_traits: str = ""`, `refs: Dict[str, str] = Field(default_factory=dict)`, `available_engines: List[str] = Field(default_factory=list)`, `models: ModelArtifacts = Field(default_factory=ModelArtifacts)`, `acoustic_profile: Optional[Dict[str, Any]] = None`
- 向后兼容函数（内部改用 `get_config().paths.models_dir` 与 `..utils.f0`，不再导入 `..env` 或 `..f0`）：
  - `normalize_character_profile(meta, character="")`
  - `list_characters(models_dir: Optional[Path] = None)`
  - `load_character_profile(character, models_dir: Optional[Path] = None)`
  - `resolve_rvc_models(character, models_dir: Optional[Path] = None)`
  - `resolve_seedvc_ref(character_profile, ref_key="default", explicit_ref=None)`
  - `resolve_seedvc_finetune(character_profile, explicit_ckpt=None, explicit_cfg=None)`
  - `profile_character_audio(character, char_dir=None, save=True)`
  - `extract_character_refs(character, input_dir, char_dir=None, clip_sec=10.0, step_sec=2.0, save=True)`

### 3.4 `src/coverharness/schema/recipe.py`
- Pydantic v2 模型：
  - `SpanOverride(BaseModel)`: `start_sec: float`, `end_sec: float`, `engine: Optional[str] = None`, `pitch: Optional[int] = None`, `params: Dict[str, Any] = Field(default_factory=dict)`, `nodes: Dict[str, Any] = Field(default_factory=dict)`, `crossfade_ms: float = 120.0`, `pad_sec: float = 0.5`（校验 `start_sec >= 0` 且 `end_sec > start_sec`）
  - `ConvertConfig(BaseModel)`: `engine: str`, `pitch: int`, `inst_pitch: int = 0`, `dereverb_blend: float = 0.85`, `pre_gate_enabled: bool = False`, `convert_harmony: bool = False`, `params: Dict[str, Any] = Field(default_factory=dict)`, `section_overrides: Dict[str, Any] = Field(default_factory=dict)`, `span_overrides: List[SpanOverride] = Field(default_factory=list)`, `phrase_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)`
  - `MixConfig(BaseModel)`: `vocal_chain: List[Dict[str, Any]]`, `balance: Dict[str, Any]`, `master: Dict[str, Any]`, `use_pure_instrumental: bool = False`, `harmony: Dict[str, Any] = Field(default_factory=dict)`, `section_overrides: Dict[str, Any] = Field(default_factory=dict)`, `span_overrides: List[SpanOverride] = Field(default_factory=list)`, `phrase_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)`
  - `AuditConfig(BaseModel)`: `vocal_auditors: List[str]`, `mix_auditors: List[str]`
  - `RecipeV2(BaseModel)`（`extra="allow"`）：`schema_version: str = "4.0"`, `character: str`, `song_title: str = ""`, `rationale: str = ""`, `convert: Optional[ConvertConfig] = None`, `mix: Optional[MixConfig] = None`, `audit: Optional[AuditConfig] = None`
- 向后兼容异常与函数：`RecipeValidationError(ValueError)`, `load_recipe`, `save_recipe`, `validate_convert_recipe`, `validate_mix_recipe`, `build_recipe_template`（保持 `examples/recipe_ballad.example.json` 和 `test_harness_core.py` 全部通过）。

### 3.5 `src/coverharness/utils/f0.py` & `src/coverharness/utils/audio.py`
- `utils/f0.py`：从 `src/coverharness/f0.py` 完整迁入，保留 `extract_f0_contour`, `estimate_vibrato`, `_suppress_isolated_octave_glitches` 等全部函数。
- `utils/audio.py`（重量级依赖如 `soxr`, `torch`, `librosa`, `soundfile` 全部 lazy import）：
  - `resolve_ffmpeg(cfg: Optional[CoverHarnessConfig] = None) -> Tuple[str, str]`
  - `get_audio_duration(audio_path: Path, ffprobe_bin: Optional[str] = None) -> Optional[float]`
  - `free_cuda_cache() -> None`
  - `sanitize_filename(name: str) -> str`
  - `is_url(source: str) -> bool`
  - `log_banner(title: str) -> None`
  - `sha256_file(path: Path) -> str`
  - `audio_artifact_from_file(path: Path) -> AudioArtifact`（使用 `soundfile.info` 读采样率/声道/时长 + `sha256_file`）
  - `resample_audio(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray`：支持 1D/2D float32 数组，优先 lazy import `soxr`（`quality="VHQ"`），不可用时 fallback `scipy.signal.resample_poly`。
  - `find_nearest_zero_crossing(y: np.ndarray, idx: int, window_samples: int = 256) -> int`：在 `[idx - window, idx + window]` 内返回能量最低的过零点样本下标（边界安全）。
  - `compute_ltas_db(y: np.ndarray, sr: int, n_fft: int = 2048, n_bands: int = 32) -> Tuple[np.ndarray, np.ndarray]`：返回对数分布频带中心频率与 dB 能量。
  - `apply_ltas_match(target_y: np.ndarray, ref_y: np.ndarray, sr: int, max_gain_db: float = 6.0, strength: float = 0.8) -> np.ndarray`：对 `target_y` 执行平滑 LTAS 长期平均频谱对齐（使用 FFT/零相位 FIR 增益曲线，支持 1D/2D float32，限幅在 `±max_gain_db` 内）。

### 3.6 `__init__.py` 导出
- `src/coverharness/schema/__init__.py` 导出核心模型与配置/角色/配方函数。
- `src/coverharness/utils/__init__.py` 导出音频与 F0 工具函数。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. 导入 `coverharness.schema.config`、`coverharness.schema.manifest`、`coverharness.utils.audio` 后，`sys.modules` 中不含 `torch`、`pedalboard`、`soxr`、`librosa`、`parselmouth`，且未在磁盘上创建 `cache/` 目录、未修改 `os.environ`。
2. `SongManifest` 完整覆盖 `schema_version=="2.0"`、`LanguageCode` 四语种、`PhraseSegment` 默认 `pad_left_ms=2000` / `pad_right_ms=2000`，JSON 往返序列化/反序列化一致。
3. `load_config` 支持 `profile_path` + `config_path` + env var 优先级合并。
4. `RecipeV2` 支持 `phrase_overrides` 与 `SpanOverride` 非法区间校验；`examples/recipe_ballad.example.json` 校验通过。
5. `CharacterProfile` 与 `normalize_character_profile` 向后兼容旧字段 `pitch_range_hz` / `timbre_traits`，并支持新字段 `models.clean_primary_pth` / `belt_yingmusic_ckpt`。
6. `utils/audio.py`：
   - `sha256_file` 与 `audio_artifact_from_file` 准确读取合成 WAV 的采样率/声道/时长/哈希；
   - `resample_audio` 48k → 44.1k 长度与主频误差符合预期；
   - `find_nearest_zero_crossing` 命中正弦波过零点；
   - `apply_ltas_match` 将暗沉信号（低频强/高频弱）向明亮参考信号频谱倾斜显著拉近（高频相对增益明显上升）。
7. 无任何 `TODO`、`NotImplementedError` 或空 `pass` 占位符。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_manifest_and_cache.py tests/test_harness_core.py
```
