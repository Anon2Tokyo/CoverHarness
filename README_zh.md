# CoverHarness v2.0

**零手动调参、AI Agent 原生、全链路可插拔的 AI 翻唱流水线。**

[English](README.md) | [中文](README_zh.md) | [架构设计 v2.0](ARCHITECTURE_V2.md) | [插件开发指南](docs/plugin_development.md)

CoverHarness v2.0 将 AI 翻唱重构为围绕 `workspace/<job_id>/manifest.json`（`SongManifest`）运转的**全自动乐句级状态机**。它不再依赖黑盒默认预设或破坏性修音，而是按换气谷值与过零点精切乐句，跨引擎多 Seed 批量抽卡，通过 **6 项客观硬排雷门禁**自动过滤坏句并单句自愈，最后经由**独立上下文盲听 Subagent 文件握手**（兼容 Antigravity、Claude Code 或离线 `noop` 模式）择优母带交付。

---

## v2.0 核心升级

- **7 大可插拔注册表（`@register` + `entry_points`）**：`RUNTIME_BACKENDS`、`SEPARATORS`、`ANALYZERS`、`CONVERTERS`、`DSP_NODES`、`AUDITORS`、`JUDGES` 全部通过 `importlib.metadata` 自动发现，且保证 **零 import 副作用**（导入与 `--help` 不建目录、不改环境变量、不加载重型 ML 库）。
- **乐句级状态机（`manifest.json`）**：由 `CoverHarnessOrchestrator` 驱动，内置 SHA256 内容寻址缓存（`ContentAddressableCache` 0 秒命中）、`AttemptLedgerManager`（坏句自动单句重修最多 3 轮，连续劣化自动回滚）以及可断点续跑的 `awaiting_subagent_handoff` 优雅暂停机制。
- **本地 + 云端混合算力编排**：支持纯本地单卡 8GB 跑通全流程（`profiles/profile_lite.toml`），也支持通过真实 Colab 0.8.0 CLI（强制自动停机 + 本地回退）或 SSH 将炼丹、多模型分轨与多 Seed 抽卡卸载至 Colab A100/L4，本地仅保留编排、单句快速修复与 VST3 母带混音（`profiles/profile_pro.toml`）。
- **6 项客观硬排雷门禁（毒化指标全面降级）**：仅客观硬伤可拦截 `passed`（`separation_auditor`、`pitch_f0_auditor`、`speaker_similarity_auditor` [首选 `ERes2NetV2-192`，自动回退 `CAMPPlus`]、`vocal_roughness_auditor`、`vocal_artifact_auditor`、`mix_reference_auditor`）。易引发 Goodhart 失真的主观代理指标（`audiobox_mix_auditor`、`singmos_auditor`、`utmos22_auditor`）已统一降级至 `auditors/legacy_info_only.py`，仅写日志不拦截。
- **反作弊盲听 Subagent 文件握手**：`subagent_handoff` 仅将通过硬排雷的候选脱敏打乱为 `track_A/B/C`，谜底保存在盲听目录之外，输出不含引擎/Seed/谜底的 `handoff_request.json`，等待独立 Subagent 试听并写入 `verdict.json` 后无缝续跑进入母带导出。
- **全链路高规格音频总线**：内部统一 **44.1 kHz float32** 处理，支持句间余弦交叉淡化、跨引擎 LTAS 频谱对齐、副歌异源双轨叠唱（`hetero_double_track`）、本地 `.vst3` 插件链与两遍线性响度母带，最终交付 **48 kHz / 24-bit 无损 FLAC**。

---

## 6 阶段全自动闭环

```text
Stage 0: `coverharness train`     ──► 自动洗干声 / clean KLM 5.0→4.9 炸炉自动回退 / belt YingMusic 微调 / 最优 epoch 评选
Stage 1: `coverharness prep`      ──► 四轨分离 + Qwen3 歌词对齐 / Silero VAD 换气谷值过零点精切 ──► manifest.json
Stage 2: `coverharness guide`     ──► 44.1 kHz float32 源声直通预处理（日语硬跳过 SoulX-Singer 防中式腔）
Stage 3: `coverharness convert`   ──► 语种/张力智能路由（phrase_router）+ 多 Seed 批量抽卡 + SHA256 缓存秒跳
Stage 4: `coverharness audit`     ──► 6 项客观硬排雷门禁 + 单句自动自愈与劣化回滚
         `coverharness judge`     ──► 盲听 A/B/C Subagent 文件握手（或 api_audio / noop 裁判）
Stage 5: `coverharness mix`       ──► 余弦交叉淡化 + LTAS 对齐 + 副歌异源双轨 + DSP/VST3 + 48k/24-bit FLAC 母带
```

也可以直接一条命令运行可断点续跑的全流程状态机：

```bash
coverharness --profile profiles/profile_lite.toml run \
  --source "path/to/song.flac" \
  --character example_vocalist \
  --job-dir workspace/my_song
```

---

## 快速开始：Lite 与 Pro 档位

### 1. 安装

```bash
git clone https://github.com/Anon2Tokyo/CoverHarness.git
cd CoverHarness
pip install -e ".[dev]"
```

验证全部 7 大插件注册表与零副作用发现机制：

```bash
coverharness list-plugins
```

### 方案 A：Lite 档位（单张本地 8 GB 显卡，零云端 / 零 API）

使用 `profiles/profile_lite.toml`（全链路 `local_4060`，`judge.mode = "noop"`，高音爆发轨回退 `seed_vc`）：

```bash
coverharness --profile profiles/profile_lite.toml run \
  --source "path/to/song.flac" \
  --character example_vocalist \
  --job-dir workspace/my_song \
  --lang zh
```

### 方案 B：Pro 档位（本地 RTX 4060 + Colab L4/A100 + 独立盲听 Subagent）

使用 `profiles/profile_pro.toml`（`colab_a100` 负责炼丹与分轨，`colab_l4` 负责 6–10 Seed 批量抽卡，`local_4060` 负责单句快修与 VST3 混音，`subagent_handoff` 负责盲听选轨）：

```bash
# 1. 启动流水线（打包盲听切片后会优雅暂停并返回 awaiting_subagent_handoff）
coverharness --profile profiles/profile_pro.toml run \
  --source "path/to/song.flac" \
  --character example_vocalist \
  --job-dir workspace/my_song \
  --seeds 6

# 2. 由独立零上下文多模态 Subagent 试听盲听目录中的匿名音频并写出 verdict.json
# 3. 原样重跑同一条命令，自动提交判决并完成 48kHz/24-bit FLAC 母带导出
coverharness --profile profiles/profile_pro.toml run \
  --job-dir workspace/my_song
```

### 兼容旧版 `recipe.json` 精调工作流

既有 `recipe.json` 手动/Agent 声明式调参工作流继续完全兼容：

```bash
coverharness prep --source "path/to/song.flac" --job-dir workspace/my_song
coverharness analyze --job-dir workspace/my_song --character example_vocalist
coverharness init-recipe --character example_vocalist --engine rvc_applio --job-dir workspace/my_song
coverharness convert --job-dir workspace/my_song --recipe workspace/my_song/recipe.json
coverharness mix --job-dir workspace/my_song --recipe workspace/my_song/recipe.json
```

---

## 全局配置参数

- `--config PATH`：显式指定 `coverharness.toml` 路径
- `--profile PATH`：显式指定 `profiles/profile_lite.toml` 或 `profiles/profile_pro.toml`

配置合并优先级：`模型默认值 < --profile < --config / coverharness.toml < COVERHARNESS_* 环境变量`。仅在子命令实际执行时才应用运行时环境，`import coverharness` 或 `--help` 零副作用。

---

## 插件扩展开发

全部 7 大插件抽象基类（ABC）契约及外部包 `importlib.metadata` `entry_points` 注册方式详见 [插件开发指南](docs/plugin_development.md)。

---

## 单元测试（纯 CPU，无需 GPU / 模型权重 / API Key）

```bash
pytest -q
```

---

## 免责声明

本项目仅提供音频编排、声学分析与 DSP 处理框架，**不包含**任何预训练语音模型、角色权重或受版权保护的音视频素材。使用者需自行确保所使用的原曲音源与目标音色模型符合相关法律法规与授权要求。

## 开源协议

[MIT](LICENSE)
