# task3.md — 第 2 & 3 类插件：人声分离解耦与防呆乐句切分

## 1. 目标与边界

### 目标
- 将 `separators/roformer_4stem.py` 从旧 `env.py` 解耦，改用 `schema/config.py` 与 `utils/audio.py`，完整保留独唱和声回迁（`rescue_solo_backing_spans`）与去混响抹零救回（`rescue_dereverb_dropouts`），并新增纯 numpy 多模型集成融合函数 `ensemble_blend_stems`。
- 将 `analyzers/acoustic_profiler.py` 解耦至 `schema/character.py` 与 `utils/f0.py`，新增 `build_song_manifest_from_profile` 辅助函数。
- 新增第 3 类插件 `analyzers/lyric_aligner.py`（`@ANALYZERS.register("lyric_aligner")`）：支持 lazy Qwen3-ForcedAligner-0.6B 歌词粗对齐、异常/高能量元音切点自动抛弃防呆、Silero VAD v6 + 短时 RMS 换气谷值检测、长连唱不强切（保留 15–25s `PhraseSegment`）、波形过零点下刀、前后 2s 上下文切片落盘与 F0/RMS 体检写入。

### 边界
- **范围内**：`separators/roformer_4stem.py`、`analyzers/__init__.py`、`analyzers/acoustic_profiler.py`、`analyzers/lyric_aligner.py`、`tests/test_analyzers_and_converters.py`。
- **范围外**：不下载 Qwen3 / Silero / RoFormer 权重，不导入顶层 `torch` / `audio_separator` / `silero` / `qwen`。

---

## 2. 涉及文件
- 修改 `src/coverharness/separators/roformer_4stem.py`
- 修改 `src/coverharness/analyzers/__init__.py`
- 修改 `src/coverharness/analyzers/acoustic_profiler.py`
- 新建 `src/coverharness/analyzers/lyric_aligner.py`
- 新建 `tests/test_analyzers_and_converters.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/separators/roformer_4stem.py`
- 将 `from ..env import ...` 全部替换为 `from ..schema.config import get_config` 和 `from ..utils.audio import ...`。
- 完整保留既有函数与类：`Roformer4StemSeparator`, `acquire_source_audio`, `build_blended_clean_vocals`, `rescue_solo_backing_spans`, `rescue_dereverb_dropouts`。
- 新增纯 numpy 函数：
  `ensemble_blend_stems(stem_paths: List[Path], weights: Optional[List[float]] = None, out_wav: Optional[Path] = None) -> Path`
  - 校验各文件采样率一致（不一致则用 `resample_audio` 对齐），按归一化权重对 float32 波形做线性加权融合（支持 1D/2D 音频及长度对齐），写出 `FLOAT` WAV。

### 3.2 `src/coverharness/analyzers/acoustic_profiler.py`
- 将 `from ..character import normalize_character_profile` 改为 `from ..schema.character import normalize_character_profile`。
- 将 `from ..f0 import estimate_vibrato, extract_f0_contour` 改为 `from ..utils.f0 import estimate_vibrato, extract_f0_contour`。
- 新增函数：
  `build_song_manifest_from_profile(ctx: JobContext, profile: Dict[str, Any], phrases: List[PhraseSegment], character_id: str, global_pitch_shift_semitones: Optional[int] = None, job_id: Optional[str] = None) -> SongManifest`
  - 自动从 `ctx` 中读取 `clean_vocals_wav`（`lead_dry`）、`backing_vocals_wav`（可选 `harmony_dry`）、`instrumental_base_wav`/`instrumental_wav`（`instrumental`），通过 `audio_artifact_from_file` 构建 `stems`，若未传 `global_pitch_shift_semitones` 则从 `profile["pitch_profile"]["recommended_vocal_pitch"]` 提取，返回合法 `SongManifest`。

### 3.3 `src/coverharness/analyzers/lyric_aligner.py`
- 注册名：`@ANALYZERS.register("lyric_aligner") class LyricAlignerAnalyzer(AnalyzerPlugin)`。
- 独立函数（全部支持可注入回调以便纯 CPU 单测）：
  1. `align_with_qwen3(wav_path: Path, lyrics: str, lang: str = "zh", _aligner_fn: Optional[Callable] = None) -> Optional[List[Tuple[int, int, str]]]`
     - 若提供 `_aligner_fn`，直接调用；否则尝试 lazy import Qwen3 aligner 包，未安装或报错时返回 `None`（绝不崩溃）。
  2. `validate_alignment_boundaries(y: np.ndarray, sr: int, segments: List[Tuple[int, int, str]], vowel_energy_ratio_th: float = 0.45) -> bool`
     - 若存在空列表、倒挂时间戳（`end <= start`）、重叠乱序、超过音频总长或任一内部切点处的短时 RMS（±30ms）达到整曲活跃 P85 RMS 的 `vowel_energy_ratio_th` 以上（即一刀切在高音量元音中间），返回 `False` 触发防呆退回！
  3. `detect_vad_energy_valleys(y: np.ndarray, sr: int, min_phrase_sec: float = 2.0, max_phrase_sec: float = 25.0, target_phrase_sec: float = 12.0, _vad_fn: Optional[Callable] = None) -> List[Tuple[int, int]]`
     - 优先可选 lazy Silero VAD v6（或 `_vad_fn`）得到语音区间；结合短时 RMS 能量包络（10ms 帧长）搜索安静换气低谷。
     - **防硬切铁律**：若一段连续快嘴/连唱（例如 18s）内部没有低于换气阈值的低谷且总长 `<= max_phrase_sec (25s)`，**必须保留为完整长乐句，严禁在高能量元音中间强切！**
     - 只有超过 `max_phrase_sec` 时才在局部相对最低能量谷处温和拆分。
  4. `slice_phrases_to_segments(wav_path: Path, job_dir: Path, raw_spans: List[Tuple[int, int, str]], lang: LanguageCode = LanguageCode.ZH, pad_left_ms: int = 2000, pad_right_ms: int = 2000, sections: Optional[List[Dict[str, Any]]] = None) -> List[PhraseSegment]`
     - 每个 `core_start_ms` / `core_end_ms` 使用 `find_nearest_zero_crossing` 微调至波形过零点；
     - 切片导出含上下文 `[core_start - pad_left, core_end + pad_right]` 的 `44100 Hz float32` WAV（`job_dir / "phrases" / f"{phrase_id}_src.wav"`）；
     - 调用 `utils/f0.py` 计算 `f0_p50_hz`, `f0_p95_hz` 及 `energy_rms_db`；
     - 自动匹配 `section_role`（`"sparse_verse" | "pre_chorus" | "dense_chorus" | "bridge"`）；
     - 生成并验证 `List[PhraseSegment]`（`phrase_id` 形如 `"p_001"`, `"p_002"`, ...）。
- `LyricAlignerAnalyzer.analyze(ctx, character_profile=None, params=None)`：返回 `{"lyric_alignment": {"fallback_used": bool, "alignment_source": str, "phrase_count": int, "phrases": [p.model_dump(mode="json") for p in phrases]}}`。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. `ensemble_blend_stems` 准确按权重融合两个合成 WAV（误差 `< 1e-5`）。
2. `build_song_manifest_from_profile` 输出合法 `SongManifest(schema_version="2.0")`。
3. `lyric_aligner`：
   - Mock `_aligner_fn` 给出落在高音量元音中间的异常时间戳时，`validate_alignment_boundaries` 必须返回 `False`，`LyricAlignerAnalyzer.analyze` 必须标记 `fallback_used=True` 并自动退回 VAD 能量谷值切句；
   - 合成 18 秒无换气连续正弦波连唱时，必须保留为单条 `18s` 长乐句而非硬切；
   - 合成 2 句（中间含 0.6s 静音谷）时，必须准确切分为 2 条 `PhraseSegment`，边界落于安静过零点，`f0_p50_hz` 准确命中合成频率（误差 `< 10 Hz`），切片 WAV 带 `pad_left_ms=2000`/`pad_right_ms=2000` 并落盘为 `44100 Hz`。
4. 原有 `tests/test_harness_core.py` 全绿（含 `rescue_solo_backing_spans` / `rescue_dereverb_dropouts`）。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_analyzers_and_converters.py tests/test_harness_core.py
```
