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
| **M6** | 逐句「F0 × H1-H2」双维参考自动路由 | 乐句级音高+闭合度双维匹配 `soft/mid/belt/high`，告别高潮偏素与假声误切怒音 | `[x] 已完成` |
| **M7** | 可选并行压缩增厚节点 `parallel_vocal_crush` | 1176 风格中低频并行重压 + 偶次谐波增厚，按曲风按需开关，零抒情歌副作用 | `[x] 已完成` |
| **M8** | 跨性别八度解耦与和声多声部防劈音诊断 | 自动计算男↔女高/低八度伴奏无损解耦方案，量化和声多声部转换风险 | `[x] 已完成` |
| **M9** | 多参考声纹审计与引擎感知修复闭环 | 按段对齐实际参考干声消除误报；全部审计器精准感知 `seed_vc` vs `rvc_v2` | `[x] 已完成` |
| **M10** | 全自动参考提取 `extract-refs` + 文档与回归测试 | 一键从角色无损素材按 F0×H1-H2 四象限切出四档参考，补齐单测与 `SKILL.md` | `[x] 已完成` |
| **M11** | 4 条通用「反古德哈特护栏」工程落地 | 并行压缩锁胸声低通、参考提取提纯净度、稀疏段路由阻尼、`2.0–4.2kHz` 听觉疲劳窄带监控 | `[x] 已完成` |
| **M12** | 零成本「独立 Subagent 盲听门禁」与 `blind-pack` CLI | 支持新歌单曲盲审与随机 A/B 盲听 PK 脱敏打包，写入 `SKILL.md` 强制盲听终审与否决权 | `[x] 已完成` |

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

---

# CoverHarness V3.1 表现力与全曲风泛化升级计划（M6–M10）

> **核心原则**：100% 建立在通用物理声学指标之上，**全歌曲、全语种、全角色通用且零黑盒硬编码**；底层做强传感器与可选武器库，参数与开关仍由 AI Agent 读完 `song_profile.json` 后声明式写入 `recipe.json`。

---

## M6：逐句「F0 × H1-H2」双维参考自动路由

- [x] **M6.1 乐句切分与双维（音高 × 发声闭合度）参考匹配引擎**
  - 文件：`src/coverharness/analyzers/features.py`、`src/coverharness/analyzers/acoustic_profiler.py`、`src/coverharness/cli.py`
  - 改动：
    - 新增 `analyze_phrase_routing(voc_m, sr, f0, voiced, f0_frame_sec, target_pitch, character_profile)`：
      - 基于活跃人声静音谷（`>= 0.45s`）切分乐句，并合并过短碎句（`< 1.8s`）；
      - 计算每个乐句移调后的 `projected_f0_p50_hz / p90_hz`、声带闭合度 `h1_h2_db`、频谱倾斜 `spectral_tilt_db_per_oct`、`effort_label`；
      - 与角色 `acoustic_profile.refs_profile` 做 **标准化双维加权距离匹配**（移调后对数音高差 + `H1-H2` 发声闭合度差 + 频谱倾斜差），输出 `phrase_routing_map`（含每个乐句推荐 `ref_key`、理由与置信度，确保高音实声选 `belt/high`、高音气声假声选 `soft`）。
    - 在 `cli.py` 的 `analyze` 阶段合并输出 `phrase_routing_map` 到 `song_profile.json`。
- [x] **M6.2 Seed-VC 转换器支持按双维路由自动分桶推理**
  - 文件：`src/coverharness/converters/seed_vc.py`、`src/coverharness/recipe.py`
  - 改动：
    - 支持在 `convert.params` 声明 `"auto_ref_routing": true`（默认 `false`，完全向后兼容）；
    - 开启时自动读取 `song_profile.json` 的 `phrase_routing_map`（若当前 `pitch` 与分析时默认推荐不同，实时按当前 `pitch` 重新计算目标 F0 匹配），按 `ref_key` 分桶打包推理（每档参考仅加载 1 次模型），再用重叠余弦交叉淡化平滑拼回整轨；同时保留每桶可叠加 `section_overrides` / `ref_overrides`（如针对 `belt/high` 提高 `cfg_rate`）。
- [x] **M6.3 验收与单测**
  - 在 `tests/test_harness_core.py` 新增 M6 单元测试：验证高音实声（低 `H1-H2`）路由至 `belt`、高音气声（高 `H1-H2`）路由至 `soft`、低音柔和路由至 `soft`，以及 `seed_vc` `_apply_envelope_and_gate` 局部段落缩放回归测试（覆盖 `6f7bff0`）。

---

## M7：可选并行压缩与谐波增厚插件 `parallel_vocal_crush`

- [x] **M7.1 新增 `@DSP_NODES.register("parallel_vocal_crush")` 插件**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/dsp/__init__.py`、`src/coverharness/recipe.py`
  - 改动：
    - 纯 NumPy/SciPy 零新增外部依赖，支持：`hp_hz`（默认 `180Hz`）、`lp_hz`（默认 `4500Hz`）、`threshold_db`、`ratio`（默认 `6.0`，快启动重压）、`attack_ms`、`release_ms`、`drive`（轻度偶次谐波饱和）、`oversample`、`mix`（并行干湿比，默认 `0.15`）、`makeup_db`；
    - 完整接入 `mix.vocal_chain`、`mix.section_overrides` 和 `mix.span_overrides`；`init-recipe` 模板中默认 `enabled: false`，由 AI Agent 按伴奏密度与曲风声明式开启。
- [x] **M7.2 验收与单测**
  - 新增 M7 单元测试：验证并行支路在不抬高主峰值削波的前提下有效提升中低频密度（RMS/胸声厚度）与偶次谐波，且 `mix=0.0` 时严格透明无损。

---

## M8：跨性别八度解耦与和声多声部防劈音诊断

- [x] **M8.1 跨性别/大跨度八度解耦建议**
  - 文件：`src/coverharness/analyzers/acoustic_profiler.py`
  - 改动：
    - 在 `pitch_profile` 中，当推荐移调跨度 `abs(rec_vocal_pitch) >= 5` 或存在显著男女跨度时，自动额外计算对称的八度解耦候选方案（`octave_relief_options`：枚举使伴奏移调落在 `[-2, +2]` 内的 `vocal_pitch = inst_pitch ± 12`，给出 `projected_p10/p50/p90`、`below_comfort_min_pct`、`above_ceiling_pct` 与伴奏移调失真风险），供 AI Agent 在《发如雪》《富士山下》等跨性别翻唱时一键选出伴奏近零移调方案。
- [x] **M8.2 和声多声部风险检测（`harmony_polyphony_risk`）**
  - 文件：`src/coverharness/analyzers/features.py`、`src/coverharness/analyzers/acoustic_profiler.py`
  - 改动：
    - 新增 `analyze_harmony_polyphony(bg_mono, sr)`：在活跃和声帧计算 Chroma 活跃音级熵/有效音级数、频谱谐波多峰复杂度，输出 `polyphony_score`（0–1）、`active_pitch_classes_median`、`convert_harmony_safe: bool` 与建议原因，写入 `song_profile.json["harmony_profile"]`。
- [x] **M8.3 验收与单测**
  - 新增 M8 单元测试：验证男低音（`130Hz`）对女高音目标自动给出 `+12 / inst=0` 八度解耦建议；验证单音纯正弦和声判定 `convert_harmony_safe=True`，三和弦复调和声判定 `convert_harmony_safe=False`。

---

## M9：多参考自适应声纹审计与引擎感知修复闭环

- [x] **M9.1 多参考自适应 `speaker_similarity_auditor`**
  - 文件：`src/coverharness/auditors/similarity_auditor.py`、`src/coverharness/cli.py`
  - 改动：
    - 自动加载角色 `refs` 下的全部可用参考干声（`default / soft / mid / belt / high`）计算声纹向量库；
    - 读取 `recipe.json` 中各段实际指定的 `ref_key`（以及每个段落匹配到的最佳参考 `best_ref_key`），按段对齐计算相似度并同时保留与 `default` 的基线对比，彻底消除“轻声主歌跟摇滚默认参考硬比导致误报”的问题。
- [x] **M9.2 全部 Vocal 审计器引擎感知（Engine-Aware `repair_hints`）**
  - 文件：`src/coverharness/auditors/similarity_auditor.py`、`src/coverharness/auditors/roughness_auditor.py`、`src/coverharness/auditors/pitch_auditor.py`、`src/coverharness/auditors/vocal_auditor.py`、`src/coverharness/cli.py`
  - 改动：
    - `cli.py` 向 Vocal 审计器传入当前 `engine` 与 `convert_cfg`；
    - 当 `engine == "seed_vc"` 时，不再错误推送 RVC 专属的 `index_rate` / `f0_method=crepe`，而是精准输出 Seed-VC 专属修复建议（如 `cfg_rate`、`ref_key`、`diffusion_steps`、`rms_mix_rate`、局部 `span_overrides` 重跑配置）。
- [x] **M9.3 验收与单测**
  - 新增 M9 单元测试：验证 `seed_vc` 模式下审计器输出的 `repair_hints` 零 RVC 字段残留，且多参考匹配逻辑正确选择每段对应参考。

---

## M10：全自动四象限参考提取 CLI（`extract-refs`）+ 文档与全量回归

- [x] **M10.1 新增 `coverharness extract-refs` CLI**
  - 文件：`src/coverharness/character.py`、`src/coverharness/cli.py`
  - 改动：
    - 扫描指定目录（支持已分离的 `clean_vocals.wav` 或任意音频文件目录，若存在配套 `instrumental.wav` 则自动核验低伴奏泄露与高独唱信噪比）；
    - 以 10s 滑窗筛选最干净独唱片段，按**该角色自身 F0 分布分位数 × `H1-H2` 闭合度四象限**自动挑出最优 `ref_soft.wav`、`ref_mid.wav`、`ref_default.wav`、`ref_belt.wav`、`ref_high.wav`（带 65Hz HPF、-1.5 dBFS 峰值归一、25ms 余弦淡入淡出）；
    - 自动非破坏性更新 `models/<CHAR>/metadata.json` 的 `refs` 并联动执行 `profile-character`。
- [x] **M10.2 同步 `SKILL.md` / `README` 与全量回归测试**
  - 文件：`skills/coverharness/SKILL.md`、`tests/test_harness_core.py`
  - 改动：更新 V3.1 全套 Agent 调参决策协议（双维路由、`parallel_vocal_crush` 开关条件、八度解耦、和声防劈音、多参考审计、`extract-refs` 工作流），跑通全量单元测试并逐阶段提交。

---

# CoverHarness V3.2「盲听闭环 + 反古德哈特护栏」升级计划（M11–M12）

> **核心目标**：根治“数学指标飘红、人耳反向优化（古德哈特定律）”的系统性盲区——通过 4 条全歌全角色通用的物理防过载护栏 + 零成本「独立上下文 Subagent 盲听门禁（单曲盲审 + 随机 A/B 盲测 PK 否决权）」，把听觉反馈真正闭环进 CoverHarness。

---

## M11：4 条通用「反古德哈特护栏」工程落地

- [x] **M11.1 `parallel_vocal_crush` 收紧为纯胸声安全默认（保护 `2k–5kHz` AI 毛刺雷区）**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/recipe.py`
  - 改动：将 `parallel_vocal_crush` 默认参数与 `init-recipe` 模板收紧至 `lp_hz=1600.0`、`drive=1.25`、`bias=0.05`、`mix=0.12`（仍保留参数可配，但默认严格避开 `2k–5kHz` 声码器金属毛刺区，只增厚 `150–1600Hz` 胸声厚度）。
- [x] **M11.2 `extract-refs` 提高独唱纯净度硬门槛**
  - 文件：`src/coverharness/character.py`
  - 改动：强化 `solo_margin_db >= 20 dB` 高纯净度优先权重，对 `< 18 dB` 混入和声/伴奏残影的窗口施加重扣分（同时保留在低纯净素材库下的优雅软降级），杜绝带残影的脏片段入选 `high / belt` 参考。
- [x] **M11.3 `phrase_routing_map` 引入伴奏密度平滑阻尼（防稀疏段断崖跳变）**
  - 文件：`src/coverharness/analyzers/features.py`、`src/coverharness/analyzers/acoustic_profiler.py`、`src/coverharness/converters/seed_vc.py`
  - 改动：路由匹配可选传入当前乐句所处伴奏密度 `section_type`（`sparse` / `dense`）；在 `sparse` 稀疏伴奏段对直接切入 `high` 档施加平滑阻尼惩罚（不写死一刀切禁止，既防钢琴独奏副歌突然变尖断层，又不误伤极端清唱飙高音）。
- [x] **M11.4 新增 `2.0–4.2kHz` 听觉疲劳窄带监控**
  - 文件：`src/coverharness/auditors/vocal_auditor.py`、`src/coverharness/auditors/mix_auditor.py`
  - 改动：在干声与成品混音质检中新增 `fatigue_2k_4k2_delta_db`（对比原唱/原曲的 `2.0–4.2kHz` 窄带相对能量偏移，专门抓出宽带 `2.5–6.5kHz` 均值掩盖不住的耳疲劳尖峰与贴图感），超标时输出结构化 `repair_hints`。
- [x] **M11.5 验收与单测**
  - 在 `tests/test_harness_core.py` 新增 M11 专项测试，验证上述 4 条护栏行为正确且不破坏任何已有测试。

---

## M12：零成本「独立 Subagent 盲听门禁」与 `blind-pack` CLI

- [x] **M12.1 新增 `coverharness blind-pack` 确定性匿名切片打包 CLI**
  - 文件：`src/coverharness/blind.py`（新增）、`src/coverharness/cli.py`
  - 改动：
    - 基于 `song_profile.json` 自动定位并切出 3 个高危 22 秒轻量 192k MP3 切片（`01_verse` 稀疏主歌、`02_transition` 主→副歌起爆过渡、`03_climax` 满编终极高潮），并同时间戳导出原曲基准切片 `orig_*.mp3`；
    - 支持 **模式一（新歌单曲盲审）**：导出 `candidate_*.mp3` + `orig_*.mp3`；
    - 支持 **模式二（`--baseline` 随机 A/B 盲听 PK）**：使用 `SystemRandom` 随机洗牌脱敏为 `track_A_*.mp3` / `track_B_*.mp3`，并将盲盒谜底写入子代理隔离区之外的私有 `blind_key.json`。
- [x] **M12.2 更新 `skills/coverharness/SKILL.md` 写入 V3.2 盲听终审门禁与防过载铁律**
  - 文件：`skills/coverharness/SKILL.md`
  - 改动：
    - 规定混音出片后必须调用 `coverharness blind-pack` 并拉起**零历史上下文独立 Subagent（`blind-audio-critic`）**通过 `read_file` 亲耳盲听验收；
    - 明确单曲盲审 P0 拦截规则与迭代改进时的 **随机 A/B PK 一票否决权**；
    - 写入 Seed-VC 高音长音 `cfg_rate` 安全区间（`0.62–0.68`）、禁止 `2k–4.5kHz` 级联过载、单变量克制调优等通用调参红线。
- [x] **M12.3 验收与全量回归单测**
  - 新增 M12 单元测试验证单曲模式、A/B 随机脱敏模式与 CLI 参数解析，确保全量回归测试 100% 通过。

---

# CoverHarness V4.0「科学推理桥接 + 心理声学级 DSP」升级计划（M13–M16）

> **核心目标**：针对真实人耳听评与源码级根因定位的 4 大通用物理瓶颈（多参考切换「切人格」断层、高音长音 RMVPE 机械微抖动、高潮段人声与失真吉他/镲片高频打架与刺耳共振、高音快字清辅音发糊与轻唱尾声齿音漏网），落地全歌全角色 100% 通用且纯正收益的科学架构升级。

---

## M13：自托管 Seed-VC 科学推理桥接（`Anchored Style SLERP` + `浊音内生理 F0 净化` + 大窗口无接缝）

- [x] **M13.1 新增自托管推理桥接 `src/coverharness/converters/seedvc_bridge.py`（零修改上游 Seed-VC 源码）**
  - 改动：
    - **Anchored Style SLERP（核心声纹球面插值锚定）**：支持 `--anchor-refs` 与 `--style-blend-alpha`（默认 `0.45`），将角色多档纯净参考的 CAM++ 说话人向量计算单位球面质心 $s_{\text{anchor}}$，并与当前桶声纹向量 $s_{\text{bucket}}$ 做球面插值（保留 L2 范数尺度）；保持各桶 `mel2/prompt_condition` 负责气声/强混闭合度跨度，同时锁死核心声纹骨相，彻底消除多参考路由的“切人格”断层。
    - **浊音内生理 F0 净化（Physiological Voiced-Island F0 Filter）**：基于 Sundberg 生理颤音研究与 *VibE-SVC (2025/2026)*，仅在连续浊音岛（`F0 > 1 Hz`）内部做单帧次谐波离群尖刺修复（> 1.5 半音孤立跳刺）与零相位生理低通滤波（默认截止 `9.5 Hz`）——100% 完整保留 4.5–7.5 Hz 真人自然颤音，精准滤除 > 11 Hz 的 RMVPE 跟踪机械微抖动，绝不跨清音/静音边界串扰。
    - **窗口重叠与桶间拼接升级**：支持 `--overlap-frame-len`（默认 `32` 帧 ≈ 371ms，原版 16 帧），在 `seed_vc.py` 中接入桥接调用与更顺滑的桶间交叉淡化（默认 `0.14s`），同步更新 `recipe.py` 参数模板。
- [x] **M13.2 验收与单测**
  - 在 `tests/test_harness_core.py` 新增 M13 纯 CPU 单元测试：验证 SLERP 边界与范数保持、生理 F0 滤波对 6Hz 真人颤音振幅保真 > 92% 且对 22Hz 机械微抖动衰减 > 75%、单帧八度尖刺完全消除、清音边界 0 串扰。

---

## M14：干声精细修复三大升级（`dynamic_resonance_tamer` + `unvoiced_consonant_clarity` + 相对门限 `dynamic_deesser`）

- [x] **M14.1 升级 `dynamic_deesser` 为「音量无关·相对能量比门限」**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/recipe.py`
  - 改动：新增 `threshold_mode`（`"hybrid" | "relative" | "absolute"`，默认 `"hybrid"`）与 `relative_threshold_db`（默认 `-11.5 dB`）+ `noise_floor_db`（默认 `-52.0 dB`），按 `sib_rms / broadband_rms` 动态识别齿音，彻底修复 `-30 ~ -36 dBFS` 尾声轻唱中齿音漏网的 Bug。
- [x] **M14.2 新增 `dynamic_resonance_tamer`（Soothe2 / DyERS 原理自适应频谱共振抑制）**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/dsp/__init__.py`、`src/coverharness/recipe.py`
  - 改动：在 44.1kHz 零相位 WOLA STFT 中，于目标疲劳带（默认 `2000–6200 Hz`）基于 ERB 局部包络差分仅捕捉高出局部频谱包络的针状刺耳共振峰与声码器金属颗粒，经 Attack/Release 时间平滑动态衰减（保留原始相位），柔化听觉疲劳而不损摇滚撕裂张力。
- [x] **M14.3 新增 `unvoiced_consonant_clarity`（清辅音高频瞬态保护）**
  - 文件：`src/coverharness/dsp/vocal_nodes.py`、`src/coverharness/dsp/__init__.py`、`src/coverharness/recipe.py`
  - 改动：依据清浊音非周期通道解耦原则，仅在原干声严格判定为纯清辅音（低周期自相关 + 高 ZCR + 高低频能量比 > 阈值，绝不触碰浊音/元音）的短瞬态窗内，对转换干声 `3.2–8.8 kHz` 清晰度包络做极克制微补偿/微回注，根治高音快字辅音发糊且零泄露原唱声纹。
- [x] **M14.4 验收与单测**
  - 新增 M14 纯 CPU 单元测试验证：轻唱 `-34 dBFS` 嘶声触发相对门限 de-esser；窄带 3.5kHz 尖峰被 `dynamic_resonance_tamer` 精准压制而宽带平稳谱几乎不受影响；`unvoiced_consonant_clarity` 对浊音正弦波 0 修改、仅提升纯清音高频瞬态。

---

## M15：ERB 多频段 M/S 频谱解掩蔽混音（`spectral_unmask_mix`）+ 审计打磨 + 文档同步

- [x] **M15.1 新增 `spectral_unmask_mix`（Trackspacer 原理的 ERB 28 带 M/S 频谱侧链避让）**
  - 文件：`src/coverharness/dsp/mix_nodes.py`、`src/coverharness/dsp/__init__.py`、`src/coverharness/recipe.py`
  - 改动：在 44.1kHz 零相位 WOLA STFT 中将伴奏拆分为 Mid / Side 通道，使用 ERB 心理声学三角滤波器组追踪人声实时频谱包络，对 **Mid 通道（280–7500Hz 深让位）** 与 **Side 通道（1800–7500Hz 失真吉他/镲片碰撞区轻让位）** 施加平滑时间包络动态避让，保留原相位与低频厚度/立体声宽度，彻底终结高潮高频打架。
- [x] **M15.2 引擎感知审计小修与 `SKILL.md` 同步**
  - 文件：`src/coverharness/auditors/pitch_auditor.py`、`skills/coverharness/SKILL.md`
  - 改动：完善 `pitch_f0_auditor` 的 `seed_vc` 引擎感知建议；在 `SKILL.md` 写入 V4.0 全套科学桥接、共振抑制、清音清晰度、相对去齿音与 ERB 频谱解掩蔽 SOP。
- [x] **M15.3 验收与单测**
  - 新增 M15 纯 CPU 单元测试：验证人声 3kHz 发声时精准压低伴奏 3kHz 同时 150Hz 低频零损伤，Side 通道低频 0 损伤且高频碰撞区正确让位；跑通全量单元测试。

---

## M16：Nina《泡沫》V4.0 端到端实测 + 零上下文盲听 A/B PK（V4.0 vs V3.2）

- [x] **M16.1 运行 V4.0 端到端转换与混音并过全套客观审计**
  - 在 `workspace/paomo_nina_v40/` 编写 V4.0 `recipe.json` 启用全部 M13–M15 新特性，通过 `vocal_audit.json` 与 `mix_audit.json`（全项 PASS，Audiobox `CE=7.305`、`PQ=8.085`、CAM++ `0.796`）。
- [x] **M16.2 `coverharness blind-pack --mode ab_blind` 随机盲听 PK 现役冠军 V3.2**
  - 切出覆盖主歌、1:07 过渡、2:35 拖腔、2:56 摇滚大高潮与 3:54 尾声轻唱的 5 组双盲切片，由零上下文 `blind-audio-critic` 亲耳裁决：V4.0（`track_B`）以 **5:0 全段完胜（8.2 vs 7.1）** 击败 V3.2（`track_A`）。

---

## M17：全链路三道音色保真防线（Post-DSP 声纹漂移审计 + `blind-pack` 自动附带本尊原声）

- [x] **M17.1 新增 Stage 3 `post_dsp_speaker_similarity_auditor` 混音后声纹保真审计**
  - 文件：`src/coverharness/auditors/similarity_auditor.py`、`src/coverharness/auditors/__init__.py`、`src/coverharness/cli.py`、`src/coverharness/recipe.py`
  - 改动：对 Stage 3 混音链产出的 `dry_vocal_wav`（过完所有 EQ/饱和/共振抑制/去齿音/并压、未混伴奏避免污染）运行 CAM++ 声纹审计，并与 Stage 2 `vocal_audit.json` 基线计算 `dsp_timbre_drift` 漂移量，防止后期 DSP 把目标角色特征磨平。
- [x] **M17.2 `coverharness blind-pack` 自动附带目标角色本尊参考干声（`char_ref_*.mp3`）并升级 `SKILL.md` 双轨盲审协议**
  - 文件：`src/coverharness/blind.py`、`src/coverharness/cli.py`、`skills/coverharness/SKILL.md`、`tests/test_harness_core.py`
  - 改动：`blind-pack` 自动读取角色并脱敏导出 2–3 档本尊原声 `char_ref_*.mp3` 供盲听评委贴脸核验像度，实现「听感耐听度 + 本尊像度」一次双轨终审。
