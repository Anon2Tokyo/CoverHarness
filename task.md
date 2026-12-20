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
| **M2** | 转换层精控与「时间戳外科手术刀」 | 支持秒级 `span_overrides` 局部修补、双 F0 去跳变、参考自动匹配 | `[ ] 待启动` |
| **M3** | 分离链升级与「鼓组免疫」伴奏变调 | 全链 float32、去混响+回声、和声独立轨、移调不伤鼓组瞬态 | `[ ] 待启动` |
| **M4** | 录音室级 DSP 混音链补完 | N 段参数 EQ、气口柔和控制、超采样饱和、混响尾音与乒乓延迟 | `[ ] 待启动` |
| **M5** | 歌唱神经质检与 MixCritic 自愈闭环 | PSR/相位/混音后复检、`SingMOS-Pro`、`Audiobox`、结构化修复提示 | `[ ] 待启动` |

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

- [ ] **M2.1 支持秒级局部修补 `span_overrides`**
  - 文件：`src/coverharness/recipe.py`、`src/coverharness/converters/rvc_v2.py`、`src/coverharness/converters/seed_vc.py`、`src/coverharness/converters/hybrid_router.py`、`src/coverharness/cli.py`
  - 改动：
    - 在 `convert.span_overrides` 中支持 `[{"start_sec": 42.5, "end_sec": 45.2, "engine": "...", "pitch": 0, "params": {...}}]`。
    - 仅对指定时间区间（自动带 ±1.5s 上下文缓冲）重新推理，并以 80–120ms 重叠余弦淡化无痕拼回主转换轨；支持单句跨引擎补救（如主轨用 `rvc_v2`，某 3 秒破音句用 `seed_vc` 或 `crepe` 定点修补）。
    - 在 `mix.span_overrides` 中同样支持按时间区间微调混音节点参数（如仅对副歌某刺耳高音句加强动态去齿音或微降 1.5 dB）。
- [ ] **M2.2 转换器参数与 F0 保护补齐**
  - 文件：`src/coverharness/converters/rvc_v2.py`、`src/coverharness/converters/seed_vc.py`、`src/coverharness/auditors/pitch_auditor.py`
  - 改动：
    - `rvc_v2` 暴露 `hop_length`、可选 `split_audio`（静音谷切分）、支持 `swiftf0`/`rmvpe`/`fcpe`/`crepe`。
    - `pitch_f0_auditor` 升级支持分段/局部不同 `pitch` 偏移校验（不再假设全曲单一全局 `pitch`）。
    - `seed_vc` 固化 44.1 kHz SVC 安全约束（`--f0-condition True`、`--auto-f0-adjust False`），并在 `song_profile.json` 结合 `character.acoustic_profile` 生成每段推荐 `ref_key` 提示。
- [ ] **M2.3 验收与单测**
  - Mock 转换器验证 `span_overrides` 精确区间替换、重叠拼接能量守恒（零边界凹坑）及 `pitch_f0_auditor` 分段音高校验。

---

## M3：分离链升级与「鼓组免疫」伴奏变调

- [ ] **M3.1 分离全链 32-bit Float + 声明式清理增强**
  - 文件：`src/coverharness/separators/roformer_4stem.py`、`src/coverharness/recipe.py`
  - 改动：
    - `acquire_source_audio` 对 URL/本地文件统一标准化到 `44100 Hz` 立体声 `FLOAT`；所有中间分离干声与伴奏改存 `FLOAT`（告别 16-bit 量化损失）。
    - 支持通过参数可选切换 `dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt`（去混响+回声二合一）、可选 `debleed` 伴奏二次去残留，以及可选 `aspiration` 气口轨分离。
- [ ] **M3.2 和声与纯伴奏解耦**
  - 文件：`src/coverharness/separators/roformer_4stem.py`、`src/coverharness/dsp/mix_nodes.py`、`src/coverharness/cli.py`
  - 改动：
    - 保留 `instrumental_base.wav`（纯伴奏）与 `backing_vocals.wav`（原唱和声）的清晰分工，不再在 `prep` 期用写死的 `0.75` 把原唱和声永久焊死在伴奏里（保持向后兼容生成旧路径但 `mix` 优先按配方独立控轨）。
    - `mix.harmony` 支持声明式控制和声来源（`converted` / `original` / `none`）、增益、HPF/LPF、去齿音、立体声宽展与微混响。
- [ ] **M3.3 「鼓组免疫」伴奏变调（Drum-Preserving Pitch Shift）**
  - 文件：`src/coverharness/dsp/mix_nodes.py`
  - 改动：
    - 当 `inst_pitch != 0` 且开启 `preserve_drums: true`（默认开启，可声明关闭）时，调用已安装的 `audio_separator`（如 Demucs/RoFormer drums 模型，带 workspace 缓存）分离出 `drums.wav` 与 `no_drums.wav`；仅对 `no_drums.wav` 做移调，再与原版 `drums.wav` 精准对齐叠加，彻底保留鼓点瞬态与低频冲击力。
    - 新增可选 `backend: "pedalboard" | "signalsmith"`（若环境安装 `signalsmith-stretch` 则支持复音高保真变调）。
- [ ] **M3.4 验收与单测**
  - 验证 drum-preserving 变调路径（Mock 分离）保持鼓轨频谱与瞬态不变、谐波轨精确移调；验证和声独立控轨增益与声像。

---

## M4：录音室级 DSP 混音链补完

- [ ] **M4.1 `vocal_eq_dynamics` 升级为 N 段参数 EQ + 可控压缩时间常数**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`
  - 改动：
    - 在完全兼容旧字段的前提下，新增 `mud_hz/mud_q/mud_db`（300–600Hz 浑浊槽）、`nasal_hz/nasal_q/nasal_db`（800–1.5kHz 鼻音槽）、`extra_bands: [{hz, q, db}]` 任意扩展频段，以及 `comp1_attack_ms/release_ms`、`comp2_attack_ms/release_ms` 显式参数。
- [ ] **M4.2 新增 `breath_controller` 自然气口控制节点**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/dsp/__init__.py`
  - 改动：基于零交叉率/高低频能量比与 F0 无声判据定位换气声段（或直接使用 `aspiration.wav`），按配方施加平滑的 `-12 ~ -24 dB` 定量衰减（可配置保留比例与回混增益），保留人类呼吸感同时消除压缩后的刺耳吸气声。
- [ ] **M4.3 核心质感节点细节补强**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`
  - 改动：
    - `tube_warmth`：增加 `oversample: 2 | 4`（默认 `2`，通过 `scipy.signal.resample_poly` 抗混叠），消除非线性饱和在齿音区产生的数字毛刺。
    - `studio_reverb_send`：修复 `fftconvolve` 按输入长度截断问题，在结尾优雅保留自然混响尾音（最多扩展至 RT60 衰减完并平滑淡出）。
    - `stereo_delay_send`：支持 `mode: "mono" | "dual" | "pingpong"` 与左右独立延迟（`delay_left_ms` / `delay_right_ms`，支持 `auto_bpm_1_8`、`auto_bpm_1_8d` 等拍值 token），真正拉开立体声层次。
- [ ] **M4.4 验收与单测**
  - 验证 2× 超采样 `tube_warmth` 在高频正弦测试中显著压低混叠失真、验证 `pingpong` 延迟 L/R 能量交替特征、验证 `breath_controller` 仅衰减气口不压弱浊音元音。

---

## M5：歌唱神经质检与 `MixCritic` 结构化自愈闭环

- [ ] **M5.1 母带客观护栏全覆盖（零新依赖）**
  - 文件：`src/coverharness/auditors/mix_auditor.py`、`src/coverharness/cli.py`
  - 改动：
    - 新增 **PSR（Peak-to-Short-Term Ratio，≥ 8.0 dB 护栏）**、**LRA 合理性告警**、**立体声相位相关性**（全频 `[+0.2, +0.95]`、低频 `<150Hz` 必须 `>= +0.80`）。
    - 新增**混音后人声二次质检**（在 EQ/饱和/动态之后再次检查齿音尖峰与粗糙度，防止后期把干声修坏）。
    - 修正 `vocal_inst_masking_300_5000_db` 改为基于动态挖槽/侧链后的实际伴奏轨测量，并纳入合理阈值监控。
- [ ] **M5.2 可选歌唱专用神经质检插件**
  - 新增：`src/coverharness/auditors/singmos_auditor.py`、`src/coverharness/auditors/audiobox_auditor.py`
  - 改动：
    - `singmos_auditor`：集成 `South-Twilight/SingMOS`（`singmos_pro`）歌唱自然度打分 + 可选 Whisper/faster-whisper 对比原唱干声的字错率（CER）咬字清晰度检查；未安装依赖时清晰标记 `skipped` 并给出安装命令。
    - `audiobox_mix_auditor`：集成 `facebookresearch/audiobox-aesthetics`，输出成品混音与原曲参考的 `PQ`（制作质量）和 `CE`（听感愉悦度）差值。
- [ ] **M5.3 `MixCritic` 结构化修复建议协议 & 最终文档收口**
  - 文件：全部 `src/coverharness/auditors/*.py`、`skills/coverharness/SKILL.md`、`README.md`、`README_zh.md`
  - 改动：
    - 所有 Auditor 统一输出 `repair_hints: [{"param_path", "action", "suggested_delta", "bounds", "reason", "spans"}]`，让 AI Agent 拿到审计 JSON 即可确定性精准调参，大幅压缩返工轮次。
    - 最终全量跑通 CPU 单测与真实工程回归验证，勾选完结 `task.md`。
