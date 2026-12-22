# task4.md — 第 4 类插件：换音色引擎、语种/张力路由与气口无缝拼接

## 1. 目标与边界

### 目标
- 解耦 `seed_vc.py`、`hybrid_router.py` 对旧 `env.py`/`character.py`/`f0.py` 的导入，统一迁移到 `schema/*` 与 `utils/*`。
- 新增 `converters/rvc_applio.py`（接管原 `rvc_v2.py` 逻辑，同时注册 `"rvc_applio"` 与兼容别名 `"rvc_v2"`），支持 KLM 5.0 (44.1k) 优先 / KLM 4.9 (48k) 回退（`resample_audio` 对齐至 44.1kHz）及可选 FCPE `hop_length=64`。
- 新增 `converters/yingmusic_svc.py`（`@CONVERTERS.register("yingmusic_svc")`）：高张力/爆发句多 Seed 批量抽卡引擎，新角色未微调时自动回退至 `seed_vc` 双参考模式。
- 新增 `converters/phrase_router.py`（`@CONVERTERS.register("phrase_router")`）：严格落实 **日语（`lang == JA`）硬跳过 SoulX**、中英粤男声洗不掉才按需调用 SoulX 洗白、燃曲/反差曲路由（日语高音燃曲双模型同时抽卡进盲听池）、以及 Stage 2 默认 44.1kHz 直通预处理（含 lazy Parselmouth 共振峰补偿 + 6kHz+ 清辅音瞬态包络备份）。
- 升级 `converters/stitch.py`：保留全部旧函数，新增 `crop_padded_phrase` 与 `stitch_phrases_with_crossfade`（余弦交叉淡化 + 跨引擎自动 LTAS 频谱底色对齐）。

### 边界
- **范围内**：`converters/__init__.py`、`rvc_applio.py`、`yingmusic_svc.py`、`seed_vc.py`、`hybrid_router.py`、`phrase_router.py`、`stitch.py`、扩展 `tests/test_analyzers_and_converters.py`。
- **范围外**：本任务**不删除** `rvc_v2.py`（在 `task8.md` 清理，但 `__init__.py` 改为从 `rvc_applio` 注册 `"rvc_applio"` 与 `"rvc_v2"` 避免重复注册冲突）；不执行真实 GPU 推理。

---

## 2. 涉及文件
- 修改 `src/coverharness/converters/__init__.py`
- 新建 `src/coverharness/converters/rvc_applio.py`
- 新建 `src/coverharness/converters/yingmusic_svc.py`
- 修改 `src/coverharness/converters/seed_vc.py`（仅替换旧模块导入路径）
- 修改 `src/coverharness/converters/hybrid_router.py`（仅替换旧模块导入路径）
- 新建 `src/coverharness/converters/phrase_router.py`
- 修改 `src/coverharness/converters/stitch.py`
- 扩展 `tests/test_analyzers_and_converters.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/converters/rvc_applio.py`
- 同时保留 `RvcV2Converter` 别名类及 `_run_applio_infer`、`_find_valley_split_points` 能力，核心类为 `RvcApplioConverter(ConverterPlugin)`：
  - 注册 `"rvc_applio"`，兼容别名子类或二次注册 `"rvc_v2"`（注意两个不同类名或 `overwrite=False` 不冲突）。
  - 使用 `get_config().backends.applio_dir`、`schema.character.resolve_rvc_models`、`utils.audio.resample_audio`、`utils.audio.log_banner`。
  - 支持参数：
    - `vocoder_variant`: `"refinegan_klm50_44k"`（默认优先）或 `"hifigan_klm49_48k"`（回退时强制用 `resample_audio` 对齐输出至 `44100 Hz`）。
    - `f0_method`: 默认 `"rmvpe"`，支持 `"fcpe"` + `hop_length=64`。
    - `_infer_fn`: 可注入回调 `(input_wav, output_wav, pth_path, index_path, pitch, params) -> Path` 供纯 CPU 测试。
  - 新增方法 `convert_phrase_batch(ctx, phrase, seeds, character_profile, convert_cfg, backend="local_4060", out_dir=None, _infer_fn=None) -> List[CandidateTake]`：生成带 `seed` 标识的多个 `CandidateTake`，自动将 `48000 Hz` 输出对齐回 `44100 Hz`。

### 3.2 `src/coverharness/converters/yingmusic_svc.py`
- 注册名：`@CONVERTERS.register("yingmusic_svc") class YingMusicSvcConverter(ConverterPlugin)`。
- 从 `character_profile.get("models", {}).get("belt_yingmusic_ckpt")`（或顶层字段）检查是否存在已微调爆发版权重。
- **自动兜底**：若未配置微调权重且未注入 `_infer_fn`，自动委托给 `seed_vc`（`CONVERTERS.create("seed_vc")`）双参考模式执行，并在返回 metadata/params 中标记 `fallback_engine="seed_vc"`。
- 方法 `convert_phrase_batch(ctx, phrase, seeds, character_profile, convert_cfg, backend="colab_l4", out_dir=None, _infer_fn=None) -> List[CandidateTake]`：支持一次狂抽 6–10 个随机 seed。

### 3.3 `src/coverharness/converters/phrase_router.py`
- 注册名：`@CONVERTERS.register("phrase_router") class PhraseRouterConverter(ConverterPlugin)`。
- 核心路由函数：
  1. `should_run_soulx_rescue(lang: LanguageCode | str, speaker_similarity: Optional[float], is_cross_gender: bool = True) -> bool`
     - 若 `lang` 为 `"ja"` / `LanguageCode.JA`，**无条件返回 `False`**！
     - 仅当 `lang in (ZH, EN, YUE)` 且 `is_cross_gender is True` 且 `speaker_similarity is not None` 且 `speaker_similarity < 0.75` 时返回 `True`。
  2. `plan_phrase_conversion(phrase: PhraseSegment, song_style: str = "contrast", character_profile: Optional[Dict[str, Any]] = None, high_pitch_hz_threshold: float = 420.0) -> List[Dict[str, Any]]`
     - `song_style == "rock_high_energy"`：
       - 日语高音（`phrase.lang == JA` 且 `phrase.f0_p95_hz >= high_pitch_hz_threshold`）：返回 **2 项** `[yingmusic_svc (belt), seed_vc (belt)]` 双模型同池竞选！
       - 中/英/粤语或非高音：返回 `[yingmusic_svc (belt)]`。
     - `song_style == "contrast"`（默认）：
       - `sparse_verse`：返回 `[rvc_applio (clean, f0_method="fcpe", hop_length=64)]`。
       - `dense_chorus` 或高音爆发句：返回 `[yingmusic_svc (belt)]`。
       - `pre_chorus` / `bridge`：根据 `f0_p95_hz` 分流 `clean` 或 `belt`。
  3. `preprocess_source_phrase(input_wav: Path, output_wav: Path, lang: LanguageCode | str = LanguageCode.ZH, use_soulx: bool = False, formant_shift_ratio: float = 1.0, hpf_hz: float = 80.0, _parselmouth_fn: Optional[Callable] = None, _soulx_fn: Optional[Callable] = None) -> Dict[str, Any]`
     - 默认 44.1kHz 浮点直通：使用 `scipy.signal.butter` + `sosfiltfilt` 做轻度低切（去除男声浑浊低频），可选 lazy Parselmouth（或 `_parselmouth_fn`）做共振峰补偿，提取并保存 `6kHz+` 清辅音瞬态包络到 sidecar `.npz` 文件。
     - 当 `use_soulx=True` 且 `lang != JA` 时调用 `_soulx_fn`（或抛出明确缺少本地权重提示），并将结果通过 `resample_audio` 升频对齐回 `44100 Hz`；当 `lang == JA` 时强制跳过 SoulX 并在返回 dict 标记 `soulx_skipped_ja=True`。

### 3.4 `src/coverharness/converters/stitch.py`
- 完整保留原有 `blend_section_tracks`, `pad_and_merge_ranges`, `patch_audio_span`, `apply_convert_span_overrides`, `build_pitch_schedule`。
- 新增：
  1. `crop_padded_phrase(y: np.ndarray, sr: int, pad_left_ms: int, pad_right_ms: int, core_duration_ms: Optional[int] = None) -> np.ndarray`：精准裁除前后上下文缓冲，返回核心乐句波形（边界安全）。
  2. `stitch_phrases_with_crossfade(phrase_wavs: List[Path], phrases: List[PhraseSegment], out_wav: Path, sr: int = 44100, crossfade_ms: float = 60.0, engines: Optional[List[str]] = None, apply_ltas_between_engines: bool = True) -> Path`：
     - 将各句裁回核心段，统一采样率至 `sr`（`44100 Hz`）；
     - 若相邻两句 `engines[i] != engines[i-1]` 且 `apply_ltas_between_engines=True`，自动调用 `utils.audio.apply_ltas_match` 将切换后的句子底色对齐至参考引擎；
     - 在交界处施加余弦交叉淡化（保持单位增益无凹坑）并写入 `FLOAT` WAV。

### 3.5 `src/coverharness/converters/__init__.py`
- 导入并导出 `RvcApplioConverter`、`RvcV2Converter`（自 `rvc_applio`）、`YingMusicSvcConverter`、`SeedVcConverter`、`HybridRouterConverter`、`PhraseRouterConverter`。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. `CONVERTERS.names()` 包含 `rvc_applio`, `rvc_v2`, `yingmusic_svc`, `seed_vc`, `hybrid_router`, `phrase_router`。
2. `should_run_soulx_rescue(LanguageCode.JA, 0.50, True)` 必须返回 `False`；`should_run_soulx_rescue(LanguageCode.ZH, 0.70, True)` 返回 `True`；`should_run_soulx_rescue(LanguageCode.ZH, 0.80, True)` 返回 `False`。
3. `plan_phrase_conversion` 在 `rock_high_energy` + `JA` 高音句下同时规划 `yingmusic_svc` 与 `seed_vc`；在 `contrast` 主歌规划 `rvc_applio (clean, fcpe, hop=64)`，副歌规划 `yingmusic_svc (belt)`。
4. `RvcApplioConverter.convert_phrase_batch` 支持 `hifigan_klm49_48k` 48k→44.1k 自动重采样；`YingMusicSvcConverter` 无微调权重时自动回退至 `seed_vc`。
5. `preprocess_source_phrase` 对日语强制跳过 SoulX，并正确保存 6kHz+ 清辅音包络文件。
6. `crop_padded_phrase` 裁切长度精确；`stitch_phrases_with_crossfade` 跨引擎拼接时触发 LTAS 对齐且接缝处无爆音/凹坑。
7. `tests/test_harness_core.py` 全绿。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_analyzers_and_converters.py tests/test_harness_core.py
```
