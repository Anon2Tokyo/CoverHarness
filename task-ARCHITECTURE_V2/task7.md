# task7.md — 第 5 类插件升级（VST3 / 异源叠唱 / 48k24bit FLAC）与 Stage 0 自动炼丹管线

## 1. 目标与边界

### 目标
- 升级 `dsp/vocal_nodes.py`，新增 3 个 v2.0 声明式 DSP 节点：
  1. `hetero_double_track`：副歌异源双轨叠唱（Top-1 居中，Top-2 极左极右 `±12ms` 微延迟、`±4 cents` 微音差、`-14 dB`）。
  2. `vst3_plugin_chain`：本地 `.vst3` 插件挂载节点（lazy `pedalboard.load_plugin`，支持 `_plugin_loader` Mock，缺失/为空时优雅跳过）。
  3. `source_vocal_preprocess`：Stage 2 44.1kHz 直通预处理节点（低切 + 可选 lazy Parselmouth 共振峰补偿 + 保存 `6kHz+` 清辅音瞬态包络 sidecar）。
- 解耦 `dsp/mix_nodes.py` 对 `..env` 的依赖，升级 `TwoPassLoudnormNode` 支持导出真实 **`48 kHz / 24-bit FLAC`** 无损母带。
- 新增 `src/coverharness/core/trainer.py`（Stage 0 自动炼丹）：
  - `wash_character_dataset`（自动洗干声：剔除过短、削波、底噪/混响脏切片并统一响度/采样率）
  - `train_clean_model`（`refinegan_klm50_44k` `bf16` + 梯度裁剪优先，监控 Loss NaN/爆炸自动回退 `hifigan_klm49_48k`！）
  - `train_belt_model`（仅筛纯高张力干声单独微调 YingMusic-SVC，严禁轻声与嘶吼混训）
  - `select_best_epoch`（自动横评 150/200/250/300 epoch 权重挑最优 `.pth`）

### 边界
- **范围内**：`dsp/__init__.py`、`dsp/vocal_nodes.py`、`dsp/mix_nodes.py`、`core/trainer.py`、`tests/test_dsp_v2_and_trainer.py`。
- **范围外**：不执行真实 GPU 训练、不加载真实 `.vst3` 二进制插件、不在模块顶层导入 `pedalboard` / `parselmouth` / `torch`。

---

## 2. 涉及文件
- 修改 `src/coverharness/dsp/__init__.py`
- 修改 `src/coverharness/dsp/vocal_nodes.py`
- 修改 `src/coverharness/dsp/mix_nodes.py`
- 新建 `src/coverharness/core/trainer.py`
- 新建 `tests/test_dsp_v2_and_trainer.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/dsp/vocal_nodes.py`
新增 3 个注册节点（保持所有原有节点行为 100% 不变）：

1. `@DSP_NODES.register("hetero_double_track") class HeteroDoubleTrackNode(DspNodePlugin)`
   - 输入：`inputs["vocal_wav"]`（Top-1 主唱，居中），可选 `inputs["double_track_wav"]`（Top-2 异源高分版本；缺省时回退使用 `vocal_wav` 复制）。
   - 参数：`delay_ms: float = 12.0`、`detune_cents: float = 4.0`、`gain_db: float = -14.0`、`hp_hz: float = 220.0`、`lp_hz: float = 6500.0`、`enabled: bool = True`。
   - 算法（纯 numpy/scipy，零重依赖）：
     - 统一采样率到 `44100 Hz`（或输入采样率）；
     - 对 Top-2 声道施加轻微带通滤波（`hp_hz` ~ `lp_hz`）；
     - 左耳：微音差 `+detune_cents`（通过 `np.interp` 分数倍速重采样并对齐原长）+ `delay_ms` 延迟（默认 `12.0ms`）；
     - 右耳：微音差 `-detune_cents` + `delay_ms * 1.5` 或对称/反相展宽延迟（如 `12.0ms` + 相位微偏，确保显著提升 Side 宽度）；
     - 按 `10 ** (gain_db / 20)` 缩放叠加入主唱左右声道，**严格保留 `dry_vocal_wav` 指向原 `vocal_wav`**（不破坏 Post-DSP 声纹审计）。
2. `@DSP_NODES.register("vst3_plugin_chain") class Vst3PluginChainNode(DspNodePlugin)`
   - 参数：`plugin_paths: List[str] = []`、`plugin_params: Dict[str, Dict[str, Any]] = {}`、`_plugin_loader: Optional[Callable[[str], Any]] = None`。
   - 若 `plugin_paths` 为空或所有文件均不存在且无 `_plugin_loader`，优雅跳过并透传输入路径，写入 `state["vst3_skipped"]` 与警告信息。
   - 若存在有效插件：lazy import `pedalboard.load_plugin`（或调用 `_plugin_loader`），按序串联处理 32-bit float `(channels, samples)` 数组，不裁剪 > 0dBFS float32 余量，写出新 WAV 并保留 `dry_vocal_wav`。
3. `@DSP_NODES.register("source_vocal_preprocess") class SourceVocalPreprocessNode(DspNodePlugin)`
   - 参数：`hpf_hz: float = 80.0`、`formant_shift_ratio: float = 1.0`、`consonant_hp_hz: float = 6000.0`、`_parselmouth_fn: Optional[Callable] = None`。
   - 保持 44.1kHz float32 直通，执行零相位高通低切，若 `abs(formant_shift_ratio - 1.0) > 1e-3` 则调用 `_parselmouth_fn` 或 lazy `parselmouth` 做轻度共振峰补偿；计算并保存 `6kHz+` 清辅音瞬态 RMS 包络至 `ctx.job_dir / "consonant_envelope_6k.npz"`，透传路径到 `state["consonant_envelope_path"]`。

### 3.2 `src/coverharness/dsp/mix_nodes.py`
- 将第 69 行 `from ..env import SEPARATOR_MODEL_DIR, free_cuda_cache` 改为从 `..schema.config.get_config()` 与 `..utils.audio.free_cuda_cache` 读取。
- 升级 `TwoPassLoudnormNode`：
  - 新增可选参数 `lossless_master_48k24: bool = False`、`export_flac_sr: Optional[int] = None`、`export_flac_bit_depth: int = 24`。
  - 当 `lossless_master_48k24=True`（或显式 `export_flac_sr=48000`）时，将无损 FLAC 母带输出为 **48000 Hz / 24-bit**（使用 FFmpeg `-ar 48000 -sample_fmt s32 -c:a flac -bits_per_raw_sample 24` 或 `soundfile.write(..., subtype="PCM_24")` 保证精确 48kHz / 24-bit）。
  - 未开启时保持既有 `test_harness_core.py` 兼容行为。

### 3.3 `src/coverharness/core/trainer.py`
纯 Python/numpy 编排 + 可注入 `_train_fn` / `_eval_fn` 钩子：
1. `wash_character_dataset(raw_dir: Path, out_dir: Path, target_sr: int = 44100, min_dur_sec: float = 1.5, max_peak: float = 0.99, max_noise_floor_db: float = -32.0, target_rms_db: float = -20.0) -> Dict[str, Any]`
   - 扫描 `raw_dir` 下所有 `.wav/.flac`；
   - 剔除：过短（`< min_dur_sec`）、削波爆音（削波样本比例 `>= 0.001` 或峰值 `>= max_peak` 且连续削波）、高底噪/强混响尾（静音分位 RMS `> max_noise_floor_db`）、全静音（RMS `< -55 dBFS`）；
   - 通过的干声统一重采样至 `target_sr`（`44100 Hz`）、RMS 响度归一并限峰防削波，写入 `out_dir`，产出 `dataset_manifest.json`，返回 `{"kept": [...], "rejected": [{"file": ..., "reason": ...}, ...], "manifest_path": ...}`。
2. `detect_loss_instability(loss_history: List[float], max_loss: float = 100.0, explosion_ratio: float = 10.0) -> Tuple[bool, str]`
   - 检测是否存在 `NaN` / `Inf`、超过 `max_loss` 或相对前期中位 loss 暴涨超过 `explosion_ratio` 倍。
3. `train_clean_model(character_id: str, dataset_dir: Path, output_dir: Path, training_cfg: Optional[TrainingConfig] = None, _train_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> Dict[str, Any]`
   - 优先以 `variant="refinegan_klm50_44k", precision="bf16", grad_clip=1.0, sample_rate=44100` 启动；
   - 若返回 `loss_history` 触发 `detect_loss_instability`，**全自动切换**为 `variant="hifigan_klm49_48k", precision="fp16", grad_clip=1.0, sample_rate=48000` 重新调用 `_train_fn`！
   - 返回包含 `selected_variant`, `fallback_triggered`, `fallback_reason`, `checkpoint_path`, `sample_rate`, `attempts` 的结果字典。
4. `train_belt_model(character_id: str, dataset_dir: Path, output_dir: Path, min_tension_clips: int = 1, h1_h2_max_db: float = 2.0, min_rms_db: float = -24.0, _train_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None) -> Dict[str, Any]`
   - 对 `dataset_dir` 下每条音频估算 `h1_h2_db` 与 RMS，**仅筛选高张力干声**（严禁把轻声/气声切片混入高音微调集防 loss 震荡）；
   - 若合格高张力切片 `< min_tension_clips`，返回 `{"status": "fallback_seedvc_dual_ref", "selected_clips": [...], "rejected_low_tension": [...]}`。
5. `select_best_epoch(checkpoints: Dict[int, Path], test_wav: Path, character_profile: Dict[str, Any], _eval_fn: Optional[Callable[[Path, Path, Dict[str, Any]], AuditScoreCard]] = None) -> Dict[str, Any]`
   - 横评各 epoch 权重（如 `150, 200, 250, 300`），按 `score_audit_card` 综合 `(speaker_similarity, roughness_bad_spans, f0_rmse_cents)` 选出最优 epoch 与 `.pth` 路径，返回 `{"best_epoch": int, "best_checkpoint": str, "leaderboard": [...]}`。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. `HeteroDoubleTrackNode`：Side 宽度显著增加、单声道兼容性好、`dry_vocal_wav` 指向原主唱未被覆盖；不同源 Top-2 可正常叠入。
2. `Vst3PluginChainNode`：空列表/不存在路径优雅跳过；注入 `_plugin_loader` Mock 时正确串联调用并保持 float32 无削波。
3. `SourceVocalPreprocessNode`：低切有效、生成 `consonant_envelope_6k.npz` 且包含 6kHz+ 包络数组。
4. `TwoPassLoudnormNode` 开启 `lossless_master_48k24=True` 时，产出 FLAC 文件经 `soundfile.info` 检验 `samplerate == 48000` 且 `subtype == "PCM_24"`。
5. `core/trainer.py`：
   - `wash_character_dataset` 准确保留干净切片、剔除过短/削波/高底噪切片；
   - `train_clean_model` 在 Mock 首次 `refinegan_klm50_44k` 返回 `[1.2, float("nan")]` 时，自动回退调用 `hifigan_klm49_48k` 并标记 `fallback_triggered=True`；
   - `train_belt_model` 严格剔除低张力柔和切片；
   - `select_best_epoch` 准确挑出 `score_audit_card` 最高的 epoch。
6. `tests/test_harness_core.py` 全绿。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_dsp_v2_and_trainer.py tests/test_harness_core.py
```
