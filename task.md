# CoverHarness V3.0 改造计划（task.md）

> **核心目标**：在不引入任何曲风/角色黑盒的前提下，把 **所有歌曲、所有角色都 100% 正收益** 的声学物理、分离/变调、混音 DSP 与客观质检能力拉满；同时把提供给 AI Agent 的诊断上下文与精确修复抓手（`song_profile.json`、`metadata.json`、`span_overrides`、`repair_hints`）拉到极致，让 AI 一次性产出稳定 **82–88 分准商业级** 翻唱作品，并尽可能无损护送原唱的微表现力去冲击 **90+ 分**。
>
> **设计红线**：
> 1. 零黑盒预设：所有差异化参数由 AI Agent 读取诊断报告后显式写入 `recipe.json`。
> 2. 向后兼容：所有旧版 `recipe.json` 与 `metadata.json` 无缝兼容运行。
> 3. 轻量依赖隔离：核心音频 DSP/声学计算仅依赖 `numpy/scipy/librosa/pedalboard/soundfile`；重型神经模型（`SwiftF0`、`beat_this`、`SingMOS-Pro`、`Audiobox-Aesthetics`、`signalsmith-stretch`）作为可选插件优雅降级。
> 4. 每阶段必过 CPU 自动化单元测试与回归检查。

---

## 总览与进度追踪

| 阶段 | 里程碑名称 | 核心收益 | 状态 |
| :--- | :--- | :--- | :--- |
| **M0** | 代码暗伤清零 & Agent 上下文对齐 | 修复分段边界音量凹坑、Schema 错位、文档滞后与未接线审计 | `[x] 已完成` |
| **M1** | 全景声学-乐理诊断与自动角色建档 | 把 AI Agent 一次性出片所需的 7 大声学/乐理上下文拉满 | `[x] 已完成` |
| **M2** | 转换层精控与「时间戳外科手术刀」 | 支持秒级 `span_overrides` 局部修补、双 F0 去跳变、参考自动匹配 | `[x] 已完成` |
| **M3** | 分离链升级与「鼓组免疫」伴奏变调 | 全链 float32、去混响+回声、和声独立轨、移调不伤鼓组瞬态 | `[x] 已完成` |
| **M4** | 录音室级 DSP 混音链补完 | N 段参数 EQ、气口柔和控制、超采样饱和、混响尾音与乒乓延迟 | `[x] 已完成` |
| **M5** | 歌唱神经质检与 MixCritic 自愈闭环 | PSR/相位/混音后复检、`SingMOS-Pro`、`Audiobox`、结构化修复提示 | `[x] 已完成` |

---

## M0：代码暗伤清零 & Agent 上下文对齐（最高优先、零新依赖）

- [x] **M0.1 修复分段转换边界 V 型音量凹坑 & 消除全曲空跑**
  - 文件：`src/coverharness/converters/stitch.py`（新增）、`src/coverharness/converters/seed_vc.py`、`src/coverharness/converters/hybrid_router.py`、`src/coverharness/converters/rvc_v2.py`
  - 改动：
    - 修复相邻段落 `[s0, s1]` 无重叠窗口却做淡出/淡入导致边界归零跌落的问题，改为两端外扩 `cf/2` 的真正重叠余弦交叉淡化（并校验 `s0/s1` 边界不越界）。
    - 优化 `hybrid_router.py`：仅对各引擎实际负责的段落区间进行推理（对于支持局部切片的引擎避免全曲空跑），并保留相同配置缓存。
- [x] **M0.2 统一角色画像 Schema（彻底消除文档与代码错位）**
  - 文件：`examples/character_metadata.example.json`、`src/coverharness/character.py`、`src/coverharness/analyzers/acoustic_profiler.py`、`src/coverharness/auditors/roughness_auditor.py`
  - 改动：
    - 将 `character_metadata.example.json` 对齐到规范字段（`vocal_range`、`acoustic_traits`、`refs`、`seedvc`、`acoustic_profile`）。
    - 在 `character.py` 中增加标准化加载与兼容映射（自动兼容旧示例的 `pitch_range_hz` / `timbre_traits` 列表，避免静默回退默认值）。
- [x] **M0.3 补齐 CLI 断层、全曲扫描与漏实现碎片合并**
  - 文件：`src/coverharness/cli.py`、`src/coverharness/analyzers/acoustic_profiler.py`、`src/coverharness/auditors/separation_auditor.py`、`src/coverharness/auditors/vocal_auditor.py`、`src/coverharness/dsp/__init__.py`
  - 改动：
    - 在 `cli.py` 中补齐 `audit` 子命令，并在 `prep` 阶段自动运行 `separation_auditor` 落盘 `separation_audit.json`；透传 `section_vi_matcher` 的 `match_wet_reference` 和 `max_window_sec`。
    - 在 `acoustic_profiler.py` 中真正实现 `<8s` 短碎片合并逻辑（避免 `sparse/dense` 频繁抖动切碎）。
    - 修复 `vocal_auditor.py`（齿音峰检测）与 `separation_auditor.py`（截止频率检测）只扫前 30 秒的盲区，改为全曲活跃帧分层抽样扫描。
    - 补全 `dsp/__init__.py` 的 `__all__` 导出。
- [x] **M0.4 同步更新 `SKILL.md` 与 `init-recipe` 模板**
  - 文件：`skills/coverharness/SKILL.md`、`src/coverharness/recipe.py`
  - 改动：
    - 把代码已具备的 `dynamic_deesser`、`spectral_pocket_mix`、`convolution`+`ir_bank`+`duck_enabled`、`section_vi_matcher`、`pitch_f0_auditor`、`separation_auditor`、`tempo_profile`/`stereo_profile`/`estimated_rt60_sec` 完整写入 `SKILL.md` 决策协议与 `build_recipe_template()`。
- [x] **M0.5 验收与单测**
  - 在 `tests/test_harness_core.py` 补齐：重叠交叉淡化无边界凹坑单测、角色 Schema 兼容单测、`<8s` 碎片合并单测、`audit` 子命令烟雾测试（全部 14/14 用例通过）。

---

## M1：全景声学-乐理诊断与自动角色建档（把 AI Agent 上下文拉满）

- [x] **M1.1 统一高精度 F0 提取器封装**
  - 新增：`src/coverharness/f0.py`
  - 改动：统一封装 `SwiftF0`（可选，CPU ~180×RT，强八度抗性）→ 抗八度平滑 `YIN` / `pYIN` 分级回退，并新增 `estimate_vibrato` 颤音检测；接入 `acoustic_profiler.py` 与 `pitch_auditor.py`，记录实际使用的 `f0_backend`。
- [x] **M1.2 `song_profile.json` V3 全景诊断扩展**
  - 新增：`src/coverharness/analyzers/features.py`；更新：`src/coverharness/analyzers/acoustic_profiler.py`、`src/coverharness/cli.py`
  - 新增普适物理诊断段：
    1. **分段落音域与表现力画像（`section_pitch_profiles` + `key_profile`）**：每段各自 `p10/p50/p90`、低音压区/顶音占比、颤音速率与幅度估计、基于 Chroma/Krumhansl-Schmuckler 的曲调与大小调识别（`key_scale`）。
    2. **ERB/Bark 频带人声-伴奏 Mid 掩蔽热力图（`masking_profile`）**：量化 150–350 / 350–600 / 600–1.5k / 1.5–3.5k / 3.5–6k Hz 五个关键区的人声与伴奏 Mid 通道能量重叠差值与 `recommended_max_duck_db`。
    3. **发声强度与频谱倾斜（`effort_profile`）**：按全曲及 `sparse`/`dense` 测算原唱 `spectral_tilt_db_per_oct`（1/2 倍频程子带稳健斜率）、`h1_h2_db`、`hnr_db`、`formant_centroid_hz` 与 `effort_label`。
    4. **全曲齿音与呼吸画像（`sibilance_breath_profile`）**：全曲精确 `sibilance_peak_hz`、6–9kHz 齿音尖峰占比、非浊音气口段能量分布。
    5. **原曲全曲母带参考指纹（`reference_master_profile`）**：纯 NumPy/SciPy ITU-R BS.1770-4 K-weighted `integrated_lufs`、`lra_lu`、4× 超采样 `true_peak_dbtp`、`psr_db`、全频/<150Hz 立体声相位相关性、`ltas_tilt_db`。
    6. **精准节拍（`tempo_profile` 升级）**：优先调用可选 `beat_this`（若已安装），回退 `librosa.beat.beat_track`。
    7. 自动将 `source_quality`、`separation_audit` 以及 `character_vs_song_delta`（含分段推荐 `ref_key`）合并入 `song_profile.json`。
- [x] **M1.3 新增自动角色声学建档 CLI：`coverharness profile-character`**
  - 文件：`src/coverharness/character.py`、`src/coverharness/cli.py`
  - 改动：自动扫描 `models/<CHAR>/` 下的 `refs`，测出角色的真实 `vocal_range`、`formant_centroid_hz`、`spectral_tilt_db_per_oct`、`sibilance_peak_hz`、`hnr_db` 及每个 `ref` 的 F0/响度/发声强度，非破坏性写回 `metadata.json` 的 `acoustic_profile` 字段。
- [x] **M1.4 验收与单测**
  - 在 `tests/test_harness_core.py` 新增 3 组 M1 专项测试（八度毛刺抑制与颤音检出、V3 全景 `song_profile` 精度、角色自动建档与非破坏性保存），全部 **17/17 PASS**。

---

## M2：转换层精控与「时间戳外科手术刀」

- [x] **M2.1 支持秒级局部修补 `span_overrides`**
  - 文件：`src/coverharness/converters/stitch.py`、`src/coverharness/recipe.py`、`src/coverharness/cli.py`
  - 改动：
    - 在 `convert.span_overrides` 中支持 `[{"start_sec": 42.5, "end_sec": 45.2, "engine": "...", "pitch": 0, "params": {...}}]`，适用于全部已注册转换引擎（含跨引擎单句补救），带 ±1.5s 缓冲与单位增益余弦交叉淡化。
    - 在 `mix.span_overrides` 中支持按时间区间微调混音节点参数（同步无痕修补 `vocal_wav` 与 `dry_vocal_wav`）。
- [x] **M2.2 转换器参数与 F0 保护补齐**
  - 文件：`src/coverharness/converters/rvc_v2.py`、`src/coverharness/auditors/pitch_auditor.py`、`src/coverharness/converters/stitch.py`
  - 改动：
    - `rvc_v2` 暴露 `hop_length`、`split_audio`、`f0_autotune`/`f0_autotune_strength` 可选透传，支持 `swiftf0`/`rmvpe`/`fcpe`/`crepe`。
    - `pitch_f0_auditor` 升级支持 `pitch_schedule`（逐帧按段落/局部 `span_overrides` 目标音高精准校验）。
    - `seed_vc` 保持 44.1 kHz SVC 安全约束（`--f0-condition True`、`--auto-f0-adjust False`），并已在 `song_profile.json` 结合 `character.acoustic_profile` 生成每段推荐 `ref_key`。
- [x] **M2.3 验收与单测**
  - 新增 `test_m2_span_overrides_and_scheduled_pitch_audit`（Mock 跨引擎局部修补、单位增益边界验证、分段 `pitch_schedule` 验收与 Recipe 校验），全部 **18/18 PASS**。

---

## M3：分离链升级与「鼓组免疫」伴奏变调

- [x] **M3.1 分离全链 32-bit Float + 声明式清理增强**
  - 文件：`src/coverharness/separators/roformer_4stem.py`、`src/coverharness/cli.py`
  - 改动：
    - `acquire_source_audio` 对 URL/抖音/本地文件统一标准化到 `44100 Hz` 立体声 `pcm_f32le`；分离与救援写盘全面升级为 32-bit `FLOAT`。
    - 支持 `--dereverb-echo`（`dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt`）、`--debleed-inst`（伴奏二次去残留）、`--extract-aspiration`（剥离气口轨 `aspiration.wav`）。
- [x] **M3.2 和声与纯伴奏解耦**
  - 文件：`src/coverharness/dsp/mix_nodes.py`、`src/coverharness/cli.py`、`src/coverharness/recipe.py`
  - 改动：
    - `mix.harmony` 支持声明式控制 `source`（`auto`/`converted`/`original`/`none`）、独立 `gain_db`、`hp_hz`、`lp_hz`、`mid_scale`、`side_scale` 以及原唱和声跟随伴奏自动移调（`pitch_shift_with_inst`）。
    - `SpectralPocketMixNode` 同步输出 `carved_inst_wav` 供 M5 做真实挖槽后残余掩蔽审计。
- [x] **M3.3 「鼓组免疫」伴奏变调（Drum-Preserving Pitch Shift）**
  - 文件：`src/coverharness/dsp/mix_nodes.py`、`src/coverharness/cli.py`
  - 改动：
    - `InstPitchShiftNode` 支持 `preserve_drums: true`（调用 `audio_separator` 分离并缓存 `inst_drums.wav`/`inst_no_drums.wav`，仅对非鼓声部移调再无损叠加原版鼓组），并支持可选 `signalsmith-stretch` 后端（不可用时优雅回退 `pedalboard`）。
- [x] **M3.4 验收与单测**
  - 新增 `test_m3_drum_preserving_pitch_shift_and_harmony_control` 验证 60Hz 鼓组频点不动 + 440Hz 谐波精准移调、和声独立 LPF/声像控制与新 `prep` 参数，全部 **19/19 PASS**。

---

## M4：录音室级 DSP 混音链补完

- [x] **M4.1 `vocal_eq_dynamics` 升级为 N 段参数 EQ + 可控压缩时间常数**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`
  - 改动：
    - 在完全兼容旧字段的前提下，新增 `mud_hz/mud_q/mud_db`（300–600Hz 浑浊槽）、`nasal_hz/nasal_q/nasal_db`（800–1.5kHz 鼻音槽）、`extra_bands: [{hz, q, db}]` 任意扩展频段，以及 `comp1_attack_ms/release_ms`、`comp2_attack_ms/release_ms` 显式参数。
- [x] **M4.2 新增 `breath_controller` 自然气口控制节点**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/dsp/__init__.py`
  - 改动：基于过零率/高低频能量比定位非浊音换气声段（支持可选回混 `aspiration.wav`），施加平滑 `-12 ~ -24 dB` 定量衰减，保留人类呼吸感同时消除压缩后的刺耳吸气声，绝不误伤柔和元音。
- [x] **M4.3 核心质感节点细节补强**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`
  - 改动：
    - `tube_warmth`：新增 `oversample: 1 | 2 | 4`（默认 `2`，通过 `scipy.signal.resample_poly` 抗混叠），消除非线性饱和在齿音区产生的数字毛刺。
    - `studio_reverb_send`：支持 `preserve_tail_sec` 在结尾优雅保留自然卷积混响尾音并平滑淡出。
    - `stereo_delay_send`：新增 `mode: "mono" | "dual" | "pingpong"` 与左右独立 BPM 拍值延迟（`delay_left_ms` / `delay_right_ms`）。
- [x] **M4.4 验收与单测**
  - 新增 `test_m4_studio_dsp_upgrades` 全面验证 N 段 EQ、`breath_controller`（精准检出 30.0% 气口不伤元音）、4× 超采样 `tube_warmth` 消混叠、混响尾音保留与 `pingpong` 左右交替回弹，全部 **20/20 PASS**。

---

## M5：歌唱神经质检与 `MixCritic` 结构化自愈闭环

- [x] **M5.1 母带客观护栏全覆盖（零新依赖）**
  - 文件：`src/coverharness/auditors/mix_auditor.py`、`src/coverharness/auditors/similarity_auditor.py`、`src/coverharness/cli.py`
  - 改动：
    - `mix_reference_auditor` 新增 **PSR（Peak-to-Short-Term Ratio）**、**LRA 过压告警**、**立体声相位相关性**（全频 + `<150Hz` 低频单声道兼容性）、**混音后干声二次齿音复检**、以及基于 `carved_inst_wav` 的**真实动态挖槽后残余掩蔽测量**。
    - `similarity_auditor` 升级全曲活跃帧分层抽样并补齐 `dense` 副歌段相似度护栏。
- [x] **M5.2 可选歌唱专用神经质检插件**
  - 新增：`src/coverharness/auditors/singmos_auditor.py`、`src/coverharness/auditors/audiobox_auditor.py`；注册于 `src/coverharness/auditors/__init__.py`
  - 改动：
    - `singmos_auditor`：集成 `South-Twilight/SingMOS`（`singmos_pro`）歌唱自然度打分 + 可选 `faster_whisper` ASR 对比原唱干声的字错率（CER）咬字清晰度检查；未安装依赖时优雅跳过并附安装指引。
    - `audiobox_mix_auditor`：集成 `facebookresearch/audiobox-aesthetics`，输出成品混音与原曲参考的 `PQ`（制作质量）和 `CE`（听感愉悦度）差值。
- [x] **M5.3 `MixCritic` 结构化修复建议协议 & 最终文档收口**
  - 文件：全部 `src/coverharness/auditors/*.py`、`src/coverharness/cli.py`、`skills/coverharness/SKILL.md`、`tests/test_harness_core.py`
  - 改动：
    - 全部 8 个 Auditor 统一输出 `repair_hints: [{"param_path", "action", "suggested_delta", "bounds", "reason", "spans"}]`，并由 `cli.py` 汇总到 `vocal_audit.json` 与 `mix_audit.json` 顶层，供 AI Agent 单轮精准自愈。
    - `skills/coverharness/SKILL.md` 全面升级至 V3.0 协议；全部 **21/21** CPU 单元测试通过。
