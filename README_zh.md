# CoverHarness

**AI Agent 原生、全链路可插拔的 AI 翻唱工程化 Harness 框架。**

[English](README.md) | [中文](README_zh.md)

CoverHarness 旨在取代传统“黑盒默认参数”的一键 AI 翻唱脚本，将人声分离、全维度声学体检（`song_profile.json`）、声明式配方（`recipe.json`）、跨引擎分段转换（`rvc_v2` / `seed_vc` / `hybrid_router`）、分段 DSP 混音与自动质检门禁封装成 **AI Agent 可直接读取、推理、调参并闭环验收** 的标准化工作流。

---

## 核心特性

- **彻底告别黑盒预设**：所有升降调、共振峰偏移、检索率、电子管饱和度、EQ、混响湿声、侧链压缩参数均由 AI Agent 读取 `song_profile.json` 和角色档案后显式写入 `recipe.json`。
- **5 大可插拔插件注册表**：`SEPARATORS`、`ANALYZERS`、`CONVERTERS`、`DSP_NODES`、`AUDITORS` 全部采用 `@register` 装饰器注册，新增引擎或效果器零侵入主干代码。
- **分段感知转换与混音**：
  - 自动切分歌曲的 `sparse`（稀疏钢琴/吉他开头与主歌）和 `dense`（全乐队副歌）段落。
  - `rvc_v2` 支持局部切片推理（±1.5s 缓冲区）与共振峰微调；`hybrid_router` 支持同一首歌内跨引擎调度（如稀疏段用 RVC、副歌段用 Seed-VC）。
  - 内置 `tube_warmth` 电子管偶次谐波润色节点与 `mix.section_overrides` 分段混音（段落交界 1.5s 余弦平滑交叉淡化）。
- **自动化双阶段质检门禁**：
  - **干声三重合验**：`vocal_artifact_auditor`（高频刺耳度与静音漏声）、`vocal_roughness_auditor`（1–5kHz 声码器干涩平坦度比值）、`speaker_similarity_auditor`（CAMPPlus 全曲及 `sparse`/`dense` 分段声纹像度）。
  - **成品母带验收**：`mix_reference_auditor`（LUFS、真峰值 dBTP、动态范围 LRA、稀疏段与副歌相对原唱动态差），不通过时 Agent 只需微调 `recipe.json` 重跑约 35 秒 `mix`。
- **Agent-Native 一等公民资产**：内置 `AGENTS.md` 与 `skills/coverharness/SKILL.md`，可直接接入 Claude Code、Cursor、Codex、Gemini 等 Coding Agent。

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/Anon2Tokyo/CoverHarness.git
cd CoverHarness
pip install -e ".[sep,dev]"
coverharness list-plugins
```

### 2. 配置后端路径（`coverharness.toml`）

复制 `examples/coverharness.example.toml` 为当前目录下的 `coverharness.toml`（或使用 `COVERHARNESS_*` 环境变量），配置：
- `ffmpeg` / `ffprobe`（留空则自动从系统 `PATH` 检测）
- `applio_dir`（本地 Applio / RVC v2 目录）
- `seed_vc_dir`（本地 Seed-VC 目录及可选 CAMPPlus 声纹权重）

按 `examples/character_metadata.example.json` 格式在 `models/<角色名>/` 下放置你的模型与参考干声。

### 3. 分阶段执行

```bash
# 1. 四轨人声分离
coverharness prep --source "path/to/song.flac"

# 2. 全维度声学体检
coverharness analyze --job-dir workspace/<job_id> --character example_vocalist

# 3. 生成初始 recipe.json（交由 AI Agent 结合 song_profile.json 精细化调参）
coverharness init-recipe --character example_vocalist --engine rvc_v2 --job-dir workspace/<job_id>

# 4. 音色转换 + 干声三重合验
coverharness convert --job-dir workspace/<job_id> --recipe workspace/<job_id>/recipe.json

# 5. 分段声明式混音 + 母带成品验收
coverharness mix --job-dir workspace/<job_id> --recipe workspace/<job_id>/recipe.json
```

---

## 单元测试（纯 CPU，无需 GPU 与模型）

```bash
pytest
```

---

## 免责声明

本项目仅提供音频编排、声学分析与 DSP 处理框架，**不包含**任何预训练语音模型、角色权重或受版权保护的音视频素材。使用者需自行确保所使用的原曲音源与目标音色模型符合相关法律法规与授权要求。

## 开源协议

[MIT](LICENSE)
