CoverHarness v2.0 最终定版：全自动插件化翻唱
零人工修音、零手动调参、100% AI Agent 自主闭环，同时做到开源即插即用。在完全不让人动手的前提下，榨出音色最还原、高音稳且冲得上去、最有感染力与情感的成品。硬件采用 本地 RTX 4060 + Colab L4/A100 混合双打（开源版也支持纯本地单卡优雅降级）；主观盲听直接走独立上下文多模态 Subagent 文件握手协议（无缝兼容 Antigravity、Claude Code 等宿主 Agent，不绑死任何一家 API）。

0 手动介入 丢进原曲与角色名，AI Agent 全自动跑到出无损母带
7 大插件体系 算力、分离、切句、换声、混音、排雷、盲听全可插拔替换
6 项硬排雷 砍掉 5 类误导大模型的毒指标，机器只杀硬伤不教审美
Subagent 盲听 防作弊随机洗牌 A/B/C，由独立上下文多模态 Subagent 选灵魂
1. 全自动怎么做到最顶 2. 本地+Colab 分工 3. 7 大插件与开源分层 4. 6 步全自动流水线 5. 总档案格式 6. 显卡与防坑铁律 7. 收敛后的代码目录 8. 自动修坏句速查 9. 分三步开发
不用人手动修音，怎么靠 AI Agent 做出最顶的翻唱？
全自动要做出“像真声优在棚里唱、高音冲得上去、情绪抓人”的作品，秘诀不是用脚本强行拉音准（那会把声音拉假），也不是堆一堆互相打架的打分指标，而是靠下面这 4 条硬策略：


1. 按句切开 + 狂抽多版本，用“优中选优”替代手动修音
按自然换气把歌切成单句（PhraseSegment），副歌和关键情绪句在 Colab L4 上直接满步数狂抽 6~10 个随机 Seed。不靠容易产生电音感的自动修音，而是直接从一堆候选里挑出天生音准最稳、感情最炸的那一条；哪句没过关就只重跑哪一句，绝不破坏已经唱好的主歌。

2. 模型选型“冲天花板 + 自动兜底”，绝不炸炉卡死
轻声/常规模型在 Colab A100 上先拿 RefineGAN KLM 5.0 (44.1k) 冲极致顺滑高频；监控脚本一旦发现 Loss 爆炸或变 NaN，全自动退回最稳的 HiFi-GAN KLM 4.9 (48k) 重练。高音爆发单独用纯高张力干声微调 YingMusic-SVC（或 Seed-VC 兜底），彻底解决高音破音和掉八度。

3. 6 项硬排雷 + 独立 Subagent 匿名盲选，分工彻底解耦
彻底砍掉 Audiobox PQ/CE、SingMOS、UTMOS22 和“对比男原唱频段差值”等会带偏大模型的毒指标。第一关只用 6 项硬排雷门禁淘汰技术废片，留出 2~3 条干净候选；第二关由 blind_packer.py 随机洗牌成 A/B/C 并剥离元数据，走文件握手交给独立上下文多模态 Subagent（如 Antigravity / Claude Code）盲选出真假音过渡最自然、情绪最有感染力的 1 号主唱与 2 号叠唱轨。

4. 本地 4060 + Colab 混合双打，算过的句子秒读缓存
重活（练模型、多模型叠加分离、整段狂抽 Seed）通过 RuntimeBackend 自动甩给 Google AI Pro 自带的 Colab L4 / A100，跑完自动释放省额度；本地 4060 负责总控、单句快修和挂本地 .vst3 插件做唱片级混音。每步产物带 SHA256 内容缓存，没改参数的句子 0 秒跳过。

本地 4060 与云端 Colab 全自动分工图
本地电脑是大脑和混音台，负责宿主 Agent 调度、6 项客观排雷、Subagent 盲听握手和最终母带；Colab 是随叫随到的云端大显存算力池，只干吃显存的重活，跑完自动断开释放，模型与缓存持久化在 Google Drive。
宿主 AI Agent 在本地统筹全流程，吃显存的重活自动派给 Colab L4 / A100 跑完即关
本地电脑（Windows 11 + RTX 4060 8GB）— 宿主 Agent 总控、排雷盲选与唱片级混音 宿主 Agent & Subagent • 读 manifest.json 决策 • 坏句按处方自动重修 • 独立 Subagent 盲选 A/B/C 主控与 7 大插件总线 • manifest.json 单句状态机 • SHA256 缓存（算过秒跳） • AttemptLedger 自动回滚 • blind_packer 防作弊打包 本地快修 & 混音 • 单句 Applio 快修 (~2.2G) • 6 项硬排雷 (CPU 零显存) • LTAS 音色对齐 + 叠唱 • 16频段避让 + VST3 母带 RuntimeBackend 自动派发重活（Colab / SSH / 本地降级）→ 跑完立刻释放 云端 Google Colab（Google AI Pro 200 CCU）— 专门干吃显存的满血重活 Colab A100（40GB / 80GB）· 自动炼丹 & 极致分离 • 轻声版：KLM 5.0 (bf16) 冲天花板，炸了自动切 KLM 4.9 • 爆发版：纯高张力干声单独微调 YingMusic-SVC • 多模型集成人声分离（Mel-Band + BS-RoFormer） 权重永久存 Google Drive，练一次以后所有歌复用 Colab L4（24GB 性价比之王）· 狂抽多版本替代修音 • 副歌高潮句一次满步数狂抽 6~10 个随机 Seed • 长乐句不断开，前后带 2 秒上下文保住气口连贯 • 仅对男声味洗不掉的句子自动触发 SoulX-Singer 洗白 每首歌仅占 L4 约 6~10 分钟（~0.2–0.4 CCU） 全程无需人工介入：Colab 负责算力密集型重活，本地 4060 负责状态控制、单句快修和最终混音；无 Colab 时自动切回本地单卡。
把重活交给 24GB L4 / 40GB A100 后，本地 4060 只跑 2GB 级任务完全不卡
本地 4060 安全线 (~6.5 GB) Stage 0 角色自动精训 Colab A100 Stage 1 多模型人声分离 Colab L4 / A100 Stage 2–3 整段狂抽 Seed Colab L4 (24GB) 单句 Applio 自动快修 本地 4060 (~2.2 GB) Qwen3 对齐与咬字辅助 本地 4060 (~2.0 GB) 双层裁判（6项排雷+盲听） 本地 CPU + Subagent (0 GB) Stage 5 VST3 混音与母带 本地 CPU (0 GB) 0 GB 8 GB 16 GB 24 GB+ 红线左侧在本地 4060 零延迟跑完，红线右侧全部由 Agent 自动甩给 Colab L4 / A100，既不卡顿也不阉割音质。
7 大插件化架构与开源按需即用设计
这套架构不只是给你自己用——在保留现有 5 类插件的基础上，补齐 RuntimeBackend（算力后端）和 JudgePlugin（盲听裁判），并通过 importlib.metadata entry_points 开放外部扩展。开源社区任何人拿去用，一行核心源码都不用改，只需选配置文件或装第三方插件包。


算力与分离插件
1. RUNTIME_BACKENDS：local_worker / colab_worker / ssh_worker（兼容 AutoDL、RunPod）。
2. SEPARATORS：保留 roformer_4stem 的独唱和声与误切干声救回逻辑。

分析、换声与混音插件
3. ANALYZERS：acoustic_profiler + lyric_aligner（Qwen3 词级对齐）。
4. CONVERTERS：rvc_applio（KLM 5.0/4.9）+ yingmusic_svc + phrase_router。
5. DSP_NODES：完整保留 16 频段 ERB 避让、BPM 卷积混响与可选 VST3。

排雷与盲听裁判插件
6. AUDITORS：精简为 6 项硬排雷门禁，毒指标统一降级到 legacy_info_only.py。
7. JUDGES：默认 subagent_handoff（独立 Subagent 文件握手），可选 api_audio_judge（无头跑批）或 noop_judge（离线兜底）。


开源轻量档：profiles/profile_lite.toml（纯本地单卡零门槛）
给只有一张 8GB 本地显卡、没有 Colab、也不想接云端 API 的用户：全部走 local_worker，单句 rvc_applio + 6 项客观排雷 + noop_judge（或宿主 Subagent 盲选）+ 内置 Pedalboard 混音，零付费依赖开箱跑通。

满血旗舰档：profiles/profile_pro.toml（本地 4060 + Colab 满血）
你自己日常用的天花板配置：炼丹与多模型分离走 colab_a100，副歌高潮句在 colab_l4 狂抽 6~10 个 Seed，盲听走 subagent_handoff（Antigravity / Claude Code 独立 Subagent 零成本盲选），混音挂载本地 .vst3 母带链。
6 步全自动出片流水线（零人工介入）

一条音质底线：中间所有步骤统一用 44.1 kHz / 32-bit float 浮点音频直通（若轻声版回退到 KLM 4.9 48k 则用 soxr VHQ 无损对齐），绝不来回降采样毁高频；最终母带导出 48 kHz / 24-bit FLAC 无损成品。



Stage 0：全自动角色炼丹入库
coverharness train
Colab A100 一次性练好，自动洗数据、盯 Loss 防炸、横评挑最优权重存 Drive。
自动洗干声底料：脚本自动扫描 10~20 分钟角色官方干声，自动剔除带混响、底噪、削波爆音和过短的脏切片，统一响度与采样率。
轻声/常规版（clean）— 冲上限 + 自动兜底： • 在 Colab A100 上开启 bf16 + 梯度裁剪，优先拿 Applio RefineGAN KLM 5.0 (44.1k) 冲极致顺滑高频；监控脚本一旦发现 Loss 爆掉/变 NaN，自动切回最稳的 HiFi-GAN KLM 4.9 (48k) 完成训练，绝不卡死。
高音爆发版（belt）— 纯高张力单独微调： • 只挑角色大喊、哭腔、撕裂的高张力唱段在 A100 上单独微调 YingMusic-SVC（严禁把轻声和嘶吼混在一起训，防 loss 震荡）；新角色尚未微调前自动用 Seed-VC 双参考模式兜底。
自动挑最优 Epoch：训完后 Agent 自动拿测试曲横评 150 / 200 / 250 / 300 轮权重，按声纹 + 局部粗糙度 + 音分自动锁死最稳的那个 .pth 存进 Google Drive。


Stage 1：多模型极致分离 + 过零点切句
coverharness prep
源干声越干净，成品上限越高；长乐句不断开，保住呼吸感。
多模型叠加分离（Colab 跑）：沿用你现有 roformer_4stem.py 的独唱和声与误切干声救回逻辑，升级 Mel-Band RoFormer + BS-RoFormer 多权重融合，拆出极净主唱干声、背景和声轨和纯伴奏。
歌词粗定位与防呆兜底：先跑 Qwen3-ForcedAligner-0.6B 标出每句歌词的大致语义边界，融合进 acoustic_profiler.py 特征；遇到长拖音/嘶吼导致时间戳异常或切点落在高音量元音上时，自动抛弃异常切点，无缝退回纯 Silero VAD v6 能量谷值切句。
换气谷值 + 过零点精切：在句间缝隙用 Silero VAD v6 + 短时 RMS 锁定声音最安静的能量最低谷，微调到波形过零点下刀（零爆音）。遇到十几秒不换气的快嘴/连唱找不到低谷时，直接合并为 15~25 秒长 PhraseSegment 整体送进 Colab L4 推理，绝不在元音中间硬切。
写入单句体检档案：用你现有的 utils/f0.py（swift_f0 + 抗八度毛刺 YIN，CPU 180x 实时）算好每句的 f0_p50、f0_p95 和能量，写进 manifest.json。


Stage 2：全自动源声预处理
coverharness guide
默认保住 44.1kHz 完整高频，绝不一刀切降采样。


默认路线：原唱干声直通（保高频空气感）
所有歌曲默认直接用 Stage 1 分出来的 44.1 kHz 干净干声。本地用 Parselmouth 做轻度共振峰补偿和低切（去掉男声浑浊低频），同时备份 6kHz+ 清辅音瞬态包络，完整保留原唱的情绪起伏与高频空气感。

自动救火路线：按需调用 SoulX-Singer 洗白
仅限中/英/粤语男歌女唱、且质检发现某几句原唱男声胸腔味实在洗不掉（speaker_similarity < 0.75）时，Agent 才只对这几句自动调用 SoulX-Singer 洗白并 soxr VHQ 升频；日语歌（lang == "ja"）由路由硬跳过 SoulX，绝不拖累整首歌高频与日语咬字。


Stage 3：换音色 + 狂抽多版本
coverharness convert
前后带 2 秒上下文防断层，狂抽 6~10 个 Seed 替代手动修音。
前后多带 2 秒一起推理：转第 i 句时前后各多带 2 秒相邻音频送进模型，转完用 stitch.py 在换气谷值处余弦交叉淡化裁回，彻底消灭句首冷启动卡顿。
按曲风自动选单底座还是双引擎： • 全曲高能燃曲 / 摇滚：中英优先统一走 YingMusic-SVC (belt) 单一底座；日语高音燃曲自动将 YingMusic-SVC 与 Seed-VC 一并抽卡送入盲听池比拼，兼顾高音爆发与日语咬字。 • 主歌贴耳气声 + 副歌大爆发反差曲：主歌走 Applio (clean)（支持可选 FCPE hop=64 抓细微颤音与气声），副歌走 YingMusic-SVC (belt) 扛高音；拼轨后自动跑一遍 LTAS 长期平均频谱对齐，把两套引擎的麦克风底色拉齐。
高潮句狂抽 6~10 个随机 Seed（Colab L4 并行跑）：不搞容易拉出假电音的自动修音脚本，直接靠满步数多抽几遍，挑出天生音准最稳、感情最炸的天然好 Take。
保留自然换气：直接保留干净干声里的自然换气做轻度门限，不硬贴静态呼吸录音，避免情绪脱节。


Stage 4：6 项硬排雷 + Subagent 盲听握手
coverharness audit && judge
第一关只杀 6 类硬伤，第二关走防作弊文件握手让独立 Subagent 盲选灵魂。

裁判层级
检查项与模块
判定逻辑（只杀硬伤，不教审美）
 
第一关：6 项排雷
分离 / 音准 / 声纹
separation_auditor
pitch_auditor
similarity_auditor
拦截伴奏漏声与削波；用音分（cents）查跑调与八度跳变；声纹首选同门 ERes2NetV2（CN-Celeb EER 3.81%，短句比 CAM++ 更准，保留 CAM++ 兼容）盯角色相似度及混音前后漂移。
第一关：6 项排雷
电音 / 齿音 / 母带
roughness_auditor
vocal_auditor
mix_auditor
只保留 0.5s 局部电音 bad_spans、静音底噪、绝对齿音峰值，以及 LUFS / True Peak / LRA / 300–5000Hz 掩蔽 硬门禁。
已降级（不拦截）
5 类误导毒指标
legacy_info_only.py
Audiobox PQ/CE、SingMOS、UTMOS22、对比男原唱频段差值、全局电子管提示全部降级为只记日志，彻底杜绝大模型被带偏去糊高频或砍存在感。
第二关：盲听选灵魂
独立 Subagent 握手
blind_packer.py
subagent_handoff.py
1. judge pack：把过关的 2~3 条候选随机洗牌成 track_A/B/C.mp3，删光标签，谜底存目录外 blind_key.json。
2. 独立 Subagent 盲听：Antigravity / Claude Code 起新上下文多模态 Subagent 听完落盘 verdict.json。
3. judge commit：反查谜底锁死 1 号主唱与 2 号叠唱轨，自动续跑。

全军覆没自动单句重修：某句没有合格候选时，Agent 查下方处方表只改这一句参数重跑（最多 3 轮）。
越改越差自动撤回：每次修改记进 attempt_ledger，连续 2 次变差自动回滚最高分版本，跑出的高分参数自动沉淀进角色声库。


Stage 5：全自动唱片级混音与母带
coverharness mix
完整复用你现有的 V2.2 混音核心资产，直接输出发行级无损成品。
副歌异源双轨叠唱：正中间放盲选出的 Top-1 主唱，把 Top-2 异源高分版本铺到极左极右（±12ms 微延迟、±4 cents 微音差、-14 dB），副歌瞬间变厚有棚感。
背景和声同角色化：原曲分离出的背景和声轨用轻量 DDSP-SVC 6.3 微调共振峰转成角色自己的垫音。
16 频段动态避让 + 段落空间混响（原样复用 dsp/ 核心算法）： • 本地通过 Pedalboard 挂载去齿音、动态共振驯服、清辅音清晰度增强与可选本地 .vst3 插件（不做强行自动拉音准，保持自然真人感）。 • 原样复用 mix_nodes.py 里的 16 频段 Bark/ERB 动态频谱避让（SpectralPocketMixNode）给伴奏 Mid 声道精准挖槽。 • 空间感随段落自动演进：主歌贴耳干声 ➔ 副歌上 ir_bank.py BPM 同步 Pre-delay 的 Plate/Hall 卷积混响（带湿声侧链避让防糊字）+ 句尾 Throw Delay 回声甩尾。
母带响度交付：两遍线性响度母带 + mix_auditor 校验整曲 LUFS 与真峰值（≤ -1.0 dBTP），导出 48 kHz / 24-bit FLAC 无损成片。
整首歌的总档案格式（manifest.json）
废除旧版 env.py 全局变量和 14.5KB 手写字典校验 recipe.py，全部收敛进 Pydantic v2 的 schema/。宿主 Agent 全程围绕 workspace/<job_id>/manifest.json 运转，断点续跑、单句盲选和回滚账本全记在这里。
from enum import Enum
from pathlib import Path
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class LanguageCode(str, Enum):
    ZH = "zh"
    YUE = "yue"
    EN = "en"
    JA = "ja"


class AudioArtifact(BaseModel):
    """统一音频文件记录，强制带上采样率和哈希防错"""
    uri: Path
    sample_rate: int = Field(default=44100, description="中间流程统一 44100Hz")
    channels: Literal[1, 2] = 1
    duration_ms: int
    sha256: str
    integrated_lufs: Optional[float] = None


class AuditScoreCard(BaseModel):
    """双层裁判成绩单（第一关 6 项硬排雷 + 第二关盲听优选）"""
    speaker_similarity: float          # ERes2NetV2 (首选) / CAM++ 像不像角色 (0~1, 越高越像)
    f0_rmse_cents: float               # 音准误差（单位：音分 cents，越低越准）
    octave_jump_spans: int             # 八度跳变/破音片段数 (0 为佳)
    roughness_bad_spans: int           # 0.5s 局部电音毛刺片段数 (0 为佳)
    sibilance_crest_db: float          # 6-9kHz 绝对齿音峰值
    silence_leak_rms_db: float         # 静音段底噪泄漏
    judge_backend: Optional[Literal["subagent_handoff", "api_audio", "noop"]] = None
    judge_emotion_rank: Optional[int] = None     # 盲听排名 (1=最有感染力)
    judge_emotion_notes: Optional[str] = None    # 盲听简评（真假音过渡/情绪/连贯度）
    passed: bool


class CandidateTake(BaseModel):
    """抽卡生成的一条候选音频"""
    take_id: str
    cache_key: str                     # SHA256 缓存键，没改参数直接复用
    backend: Literal["local_4060", "colab_l4", "colab_a100", "ssh_remote"]
    engine: Literal["rvc_applio", "yingmusic_svc", "seed_vc", "ddsp_reflow"]
    sub_persona: Literal["clean", "belt"]
    seed: int
    params: Dict[str, float | int | str | bool]
    artifact: AudioArtifact
    audit: Optional[AuditScoreCard] = None


class PhraseSegment(BaseModel):
    """按自然换气切出来的一句歌词"""
    phrase_id: str                     # 如 "p_017"
    core_start_ms: int                 # 换气谷值 + 过零点起点
    core_end_ms: int                   # 换气谷值 + 过零点终点
    pad_left_ms: int = 2000            # 前后多带 2 秒上下文防断层
    pad_right_ms: int = 2000
    lang: LanguageCode
    lyrics: str
    section_role: Literal["sparse_verse", "pre_chorus", "dense_chorus", "bridge"]
    f0_p50_hz: float
    f0_p95_hz: float
    energy_rms_db: float
    source_slice: AudioArtifact
    guide_slice: Optional[AudioArtifact] = None   # 仅在男声洗不掉时自动补跑 SoulX
    candidates: List[CandidateTake] = Field(default_factory=list)
    selected_take_id: Optional[str] = None        # 盲选出的 1 号主唱轨
    double_track_take_id: Optional[str] = None    # 2 号副歌左右叠唱轨


class AttemptRecord(BaseModel):
    """修改记录本：越改越差时自动撤回"""
    attempt_seq: int
    phrase_id: str
    action_reason: str
    prev_best_take_id: Optional[str]
    new_take_id: str
    score_delta: float
    rolled_back: bool = False


class SongManifest(BaseModel):
    """整首歌的总档案"""
    schema_version: Literal["2.0"] = "2.0"
    job_id: str
    character_id: str
    global_pitch_shift_semitones: int
    stems: Dict[Literal["lead_dry", "harmony_dry", "instrumental"], AudioArtifact]
    phrases: List[PhraseSegment]
    attempt_ledger: List[AttemptRecord] = Field(default_factory=list)
本地 4060 与 Colab 无人值守防坑铁律
全自动最怕半路爆显存卡死或者 Colab 忘了关把额度烧光，这 4 条直接写死在调度代码里：


1. Colab 跑完立刻自动关机，绝不挂机烧 CCU
Colab 连着 GPU 就按秒扣额度。colab_worker.py 严格执行“打包上传 → 跑完拉回音频 → 立刻释放运行时（unassign）”，一首歌实际占 L4 仅 6~10 分钟，约耗 0.2~0.4 CCU。

2. 角色模型与中间缓存全存 Google Drive
Colab 回收机器会清空临时盘，把 models/ 权重库和每首歌的 workspace/ 缓存挂载到 Google Drive，下次开机直接秒读。

3. 本地 4060 兜底时：同模型批跑，换模型杀进程
本地 8GB 显卡上同引擎坏句凑一批跑完，切换引擎时直接 terminate() 杀子进程 100% 清空显存，启动首行锁死显存红线防掉进共享内存：
import torch
torch.cuda.set_per_process_memory_fraction(0.85)  # 本地锁死 ~6.8GB 防卡死
torch.backends.cuda.matmul.allow_tf32 = True      # 4060 开启 TF32 加速

4. 算力、裁判与炼丹策略全写进 profile_pro.toml
任何环境切换都不改源码，直接换配置文件即可：
[runtime]
train_and_separate = "colab_a100"     # 自动炼丹 + 多模型分离
batch_convert      = "colab_l4"       # 整段满血狂抽 6~10 个 Seed
quick_heal_and_mix = "local_4060"     # 单句快修 + 本地 VST3 混音

[judge]
mode = "subagent_handoff"             # 可选: api_audio | noop

[training]
clean_primary  = "refinegan_klm50_44k"
clean_fallback = "hifigan_klm49_48k"  # KLM 5.0 炸炉自动切换
收敛后的 CoverHarness v2.0 仓库目录
基于你现有仓库实测源码彻底收口：直接保留最值钱的 utils/f0.py、dsp/、separators/、analyzers/ 与 stitch.py 算法资产；把散落的旧 env.py、recipe.py、character.py 收敛进 Pydantic schema/；把旧 blind.py 升格吸收进 judges/。
CoverHarness/
├── pyproject.toml                         # [改造] 依赖管理 + entry_points 外部插件发现
├── README.md                              # [改造] 零人工闭环架构说明 + Lite/Pro 快速上手
├── ARCHITECTURE_V2.md                     # [新增] 架构设计文档
├── profiles/                              # [新增] 开箱即用配置模板
│   ├── profile_lite.toml                  # 纯本地 8GB 单机版（零云端/零 API 也能跑通）
│   └── profile_pro.toml                   # 本地 4060 + Colab L4/A100 + Subagent 盲听满血版
├── notebooks/
│   └── colab_worker.ipynb                 # [新增] 云端无头批处理 Notebook，跑完自动释放 GPU
├── docs/
│   └── plugin_development.md              # [新增] 第三方插件 entry_points 开发规范
├── src/coverharness/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                             # [改造] run | prep | convert | audit | judge | mix | train
│   ├── interfaces.py                      # [改造] 7 大插件抽象基类（新增 RuntimeBackend / JudgePlugin）
│   ├── registry.py                        # [改造] 7 大注册表 + importlib.metadata entry_points
│   ├── schema/                            # [重构收敛] 统一 Pydantic v2 数据契约（零手写 dict 校验）
│   │   ├── config.py                      # 替代旧 env.py 全局配置，无 import 副作用
│   │   ├── character.py                   # 瘦身重写旧 character.py，支持多模型/多情绪干声声库
│   │   ├── recipe.py                      # 替代旧 recipe.py，支持按 phrase_id 声明式覆写
│   │   └── manifest.py                    # 单句级状态机核心（PhraseSegment / CandidateTake / SongManifest）
│   ├── core/                              # [新增] 全自动状态机控制面
│   │   ├── orchestrator.py                # 全自动主循环（支持 Subagent 握手暂停与断点续跑）
│   │   ├── cache.py                       # SHA256 内容寻址缓存
│   │   └── guardrails.py                  # AttemptLedger 账本 + Delta 校验 + 连续劣化自动回滚
│   ├── runtime/                           # [新增] 第 1 类插件：算力执行后端
│   │   ├── local_worker.py                # 本地 4060 同步执行与显存隔离
│   │   ├── colab_worker.py                # Drive 同步 + Colab L4/A100 批跑 + 自动 unassign
│   │   └── ssh_worker.py                  # 通用远程 Linux/AutoDL/RunPod 执行器
│   ├── separators/                        # [保留核心] 第 2 类插件：人声分离
│   │   └── roformer_4stem.py              # 剥离旧 env 依赖，保留独唱和声/误切干声救回逻辑
│   ├── analyzers/                         # [保留+新增] 第 3 类插件：声学分析与乐句切分
│   │   ├── features.py                    # ERB 掩蔽 / 气口齿音 / 发声张力 / BPM 特征提取
│   │   ├── acoustic_profiler.py           # 输出并入 SongManifest
│   │   └── lyric_aligner.py               # Qwen3 对齐 + Silero VAD v6 谷值过零点防呆切句
│   ├── converters/                        # [改造+新增] 第 4 类插件：声线转换与拼接
│   │   ├── rvc_applio.py                  # KLM 5.0 (44.1k) 优先 + 炸炉自动回退 KLM 4.9 (48k)
│   │   ├── yingmusic_svc.py               # 高张力/冲高句主力（多 Seed 批量抽卡）
│   │   ├── phrase_router.py               # 按张力/音高/语种路由（日语禁用 SoulX，高音双模型比拼）
│   │   └── stitch.py                      # 保留余弦交叉淡化，升级为按气口无缝拼接
│   ├── dsp/                               # [保留核心] 第 5 类插件：声明式混音与母带
│   │   ├── ir_bank.py                     # 物理空间 IR 合成与共振峰驯服
│   │   ├── vocal_nodes.py                 # 全套人声链（预留 VST3 / 叠录节点）
│   │   └── mix_nodes.py                   # 16 频段 ERB 避让与两遍响度母带
│   ├── auditors/                          # [精简排雷] 第 6 类插件：6 项硬排雷门禁
│   │   ├── separation_auditor.py          # 伴奏漏声 / 削波 / 截止频点
│   │   ├── pitch_auditor.py               # 音分偏差 / 跑调帧占比 / 八度跳变区间
│   │   ├── similarity_auditor.py          # ERes2NetV2 (首选) / CAM++ 音色相似度 + 混音前后漂移
│   │   ├── roughness_auditor.py           # 只保留 0.5s 局部电音 bad_spans，砍掉全局电子管提示
│   │   ├── vocal_auditor.py               # 只保留静音底噪与绝对齿音峰值
│   │   ├── mix_auditor.py                 # 只保留 LUFS / True Peak / LRA / 300-5000Hz 掩蔽
│   │   └── legacy_info_only.py            # [降级] 收纳 Audiobox / SingMOS / 复古频段对比（仅日志）
│   ├── judges/                            # [新增/吸收] 第 7 类插件：主观盲听优选裁判（模型无关）
│   │   ├── blind_packer.py                # 吸收旧 blind.py 防作弊随机洗牌与去标签打包
│   │   ├── subagent_handoff.py            # [默认] 面向 Antigravity / Claude Code 文件握手协议
│   │   ├── api_audio_judge.py             # [可选] 无人值守纯 CLI/CI 多模态 API 裁判
│   │   └── noop_judge.py                  # [兜底] 纯离线无大模型时按排雷分自动选优
│   └── utils/                             # [收敛] 纯工具层（零业务耦合、零全局状态）
│       ├── f0.py                          # [原样迁入] swift_f0 + 抗八度毛刺 YIN + 颤音分析
│       └── audio.py                       # 从旧 env.py 抽出的 FFmpeg 探测、显存清理、读写工具
└── tests/                                 # [新增] 无 GPU 即可在 CI 跑通的核心单测
    ├── test_manifest_and_cache.py
    ├── test_guardrails.py
    └── test_registry_entrypoints.py
哪句唱坏了 AI Agent 怎么自动修？
质检拦下不合格的单句时，Agent 严禁把整首歌重来，必须按下面因果表只修当前这一句（最多重试 3 轮，越改越差自动撤回）：

检测出什么毛病
常见原因
Agent 自动执行的单句修法
 
跑调 / 破音 / 掉八度
f0_rmse_cents 超标或八度跳变
飙高音超出了 Applio 舒适区，或这次随机抽卡抽歪了。
立刻把这一句切到 yingmusic_svc (belt) 或 seed_vc 高音引擎。
拉高扩散步数，直接换 4~6 个新随机 seed 补抽，再过双层裁判。
音色不像角色 / 漏原唱
speaker_similarity < 0.75
男声原唱胸腔味没洗净，或角色特征权重给低了。
若是男歌直通：只对这一句自动补跑 SoulX-Singer 洗白男声味。
在 rvc_applio 中将 index_rate 提高到 0.78 ~ 0.85 重抽。
金属电音 / 齿音刺耳
局部 bad_spans 或 6–9kHz 齿音超标
源干声残留了伴奏毛刺，或单次声码器采样出毛刺。
检查该句伴奏残渣，必要时加大去混响/降噪强度后重抽 3 个 Seed。
混音阶段对该句单独加强动态去齿音，严禁乱加电子管染色。
情绪平淡 / 衔接断层
独立 Subagent 盲听打回或主副歌割裂
前后上下文给短了，或双引擎频响底色没对齐。
把前后多带的上下文从 2000ms 扩到 3000ms 重抽 3 个 Seed。
对双引擎衔接段执行 LTAS 音色底色对齐，拉齐主副歌质感。

分三步开发，每步都能直接跑通听效果
按下面三步把旧资产无缝融合进新骨架，每一步都能直接出歌验证：


第一步：地基收敛 + 6 项排雷门禁
落地 schema/（替代旧 env/recipe/character）、core/cache.py、core/guardrails.py 和 7 大插件注册表；把 utils/f0.py、dsp/、separators/ 原样迁入，同时完成 6 项排雷门禁精简与毒指标降级。

第二步：Colab 算力 + Subagent 盲听握手
写好 colab_worker.py（Drive 同步 + 跑完自动释放）和 judges/blind_packer.py + subagent_handoff.py，跑通高潮句狂抽 6~10 个 Seed 与 Antigravity / Claude Code 独立 Subagent 盲听闭环。

第三步：自动炼丹防炸 + Lite/Pro 开源发布
接上 Stage 0 自动洗数据 + KLM 5.0 → 4.9 炸炉自动回退脚本、副歌异源叠唱与 LTAS 音色对齐，补齐 profile_lite.toml / profile_pro.toml 和无 GPU 单测，正式发版。
CoverHarness v2.0 最终定版：全自动插件化翻唱
零人工修音、零手动调参、100% AI Agent 自主闭环，同时做到开源即插即用。在完全不让人动手的前提下，榨出音色最还原、高音稳且冲得上去、最有感染力与情感的成品。硬件采用 本地 RTX 4060 + Colab L4/A100 混合双打（开源版也支持纯本地单卡优雅降级）；主观盲听直接走独立上下文多模态 Subagent 文件握手协议（无缝兼容 Antigravity、Claude Code 等宿主 Agent，不绑死任何一家 API）。

0 手动介入 丢进原曲与角色名，AI Agent 全自动跑到出无损母带
7 大插件体系 算力、分离、切句、换声、混音、排雷、盲听全可插拔替换
6 项硬排雷 砍掉 5 类误导大模型的毒指标，机器只杀硬伤不教审美
Subagent 盲听 防作弊随机洗牌 A/B/C，由独立上下文多模态 Subagent 选灵魂
1. 全自动怎么做到最顶 2. 本地+Colab 分工 3. 7 大插件与开源分层 4. 6 步全自动流水线 5. 总档案格式 6. 显卡与防坑铁律 7. 收敛后的代码目录 8. 自动修坏句速查 9. 分三步开发
不用人手动修音，怎么靠 AI Agent 做出最顶的翻唱？
全自动要做出“像真声优在棚里唱、高音冲得上去、情绪抓人”的作品，秘诀不是用脚本强行拉音准（那会把声音拉假），也不是堆一堆互相打架的打分指标，而是靠下面这 4 条硬策略：


1. 按句切开 + 狂抽多版本，用“优中选优”替代手动修音
按自然换气把歌切成单句（PhraseSegment），副歌和关键情绪句在 Colab L4 上直接满步数狂抽 6~10 个随机 Seed。不靠容易产生电音感的自动修音，而是直接从一堆候选里挑出天生音准最稳、感情最炸的那一条；哪句没过关就只重跑哪一句，绝不破坏已经唱好的主歌。

2. 模型选型“冲天花板 + 自动兜底”，绝不炸炉卡死
轻声/常规模型在 Colab A100 上先拿 RefineGAN KLM 5.0 (44.1k) 冲极致顺滑高频；监控脚本一旦发现 Loss 爆炸或变 NaN，全自动退回最稳的 HiFi-GAN KLM 4.9 (48k) 重练。高音爆发单独用纯高张力干声微调 YingMusic-SVC（或 Seed-VC 兜底），彻底解决高音破音和掉八度。

3. 6 项硬排雷 + 独立 Subagent 匿名盲选，分工彻底解耦
彻底砍掉 Audiobox PQ/CE、SingMOS、UTMOS22 和“对比男原唱频段差值”等会带偏大模型的毒指标。第一关只用 6 项硬排雷门禁淘汰技术废片，留出 2~3 条干净候选；第二关由 blind_packer.py 随机洗牌成 A/B/C 并剥离元数据，走文件握手交给独立上下文多模态 Subagent（如 Antigravity / Claude Code）盲选出真假音过渡最自然、情绪最有感染力的 1 号主唱与 2 号叠唱轨。

4. 本地 4060 + Colab 混合双打，算过的句子秒读缓存
重活（练模型、多模型叠加分离、整段狂抽 Seed）通过 RuntimeBackend 自动甩给 Google AI Pro 自带的 Colab L4 / A100，跑完自动释放省额度；本地 4060 负责总控、单句快修和挂本地 .vst3 插件做唱片级混音。每步产物带 SHA256 内容缓存，没改参数的句子 0 秒跳过。

本地 4060 与云端 Colab 全自动分工图
本地电脑是大脑和混音台，负责宿主 Agent 调度、6 项客观排雷、Subagent 盲听握手和最终母带；Colab 是随叫随到的云端大显存算力池，只干吃显存的重活，跑完自动断开释放，模型与缓存持久化在 Google Drive。
宿主 AI Agent 在本地统筹全流程，吃显存的重活自动派给 Colab L4 / A100 跑完即关
本地电脑（Windows 11 + RTX 4060 8GB）— 宿主 Agent 总控、排雷盲选与唱片级混音 宿主 Agent & Subagent • 读 manifest.json 决策 • 坏句按处方自动重修 • 独立 Subagent 盲选 A/B/C 主控与 7 大插件总线 • manifest.json 单句状态机 • SHA256 缓存（算过秒跳） • AttemptLedger 自动回滚 • blind_packer 防作弊打包 本地快修 & 混音 • 单句 Applio 快修 (~2.2G) • 6 项硬排雷 (CPU 零显存) • LTAS 音色对齐 + 叠唱 • 16频段避让 + VST3 母带 RuntimeBackend 自动派发重活（Colab / SSH / 本地降级）→ 跑完立刻释放 云端 Google Colab（Google AI Pro 200 CCU）— 专门干吃显存的满血重活 Colab A100（40GB / 80GB）· 自动炼丹 & 极致分离 • 轻声版：KLM 5.0 (bf16) 冲天花板，炸了自动切 KLM 4.9 • 爆发版：纯高张力干声单独微调 YingMusic-SVC • 多模型集成人声分离（Mel-Band + BS-RoFormer） 权重永久存 Google Drive，练一次以后所有歌复用 Colab L4（24GB 性价比之王）· 狂抽多版本替代修音 • 副歌高潮句一次满步数狂抽 6~10 个随机 Seed • 长乐句不断开，前后带 2 秒上下文保住气口连贯 • 仅对男声味洗不掉的句子自动触发 SoulX-Singer 洗白 每首歌仅占 L4 约 6~10 分钟（~0.2–0.4 CCU） 全程无需人工介入：Colab 负责算力密集型重活，本地 4060 负责状态控制、单句快修和最终混音；无 Colab 时自动切回本地单卡。
把重活交给 24GB L4 / 40GB A100 后，本地 4060 只跑 2GB 级任务完全不卡
本地 4060 安全线 (~6.5 GB) Stage 0 角色自动精训 Colab A100 Stage 1 多模型人声分离 Colab L4 / A100 Stage 2–3 整段狂抽 Seed Colab L4 (24GB) 单句 Applio 自动快修 本地 4060 (~2.2 GB) Qwen3 对齐与咬字辅助 本地 4060 (~2.0 GB) 双层裁判（6项排雷+盲听） 本地 CPU + Subagent (0 GB) Stage 5 VST3 混音与母带 本地 CPU (0 GB) 0 GB 8 GB 16 GB 24 GB+ 红线左侧在本地 4060 零延迟跑完，红线右侧全部由 Agent 自动甩给 Colab L4 / A100，既不卡顿也不阉割音质。
7 大插件化架构与开源按需即用设计
这套架构不只是给你自己用——在保留现有 5 类插件的基础上，补齐 RuntimeBackend（算力后端）和 JudgePlugin（盲听裁判），并通过 importlib.metadata entry_points 开放外部扩展。开源社区任何人拿去用，一行核心源码都不用改，只需选配置文件或装第三方插件包。


算力与分离插件
1. RUNTIME_BACKENDS：local_worker / colab_worker / ssh_worker（兼容 AutoDL、RunPod）。
2. SEPARATORS：保留 roformer_4stem 的独唱和声与误切干声救回逻辑。

分析、换声与混音插件
3. ANALYZERS：acoustic_profiler + lyric_aligner（Qwen3 词级对齐）。
4. CONVERTERS：rvc_applio（KLM 5.0/4.9）+ yingmusic_svc + phrase_router。
5. DSP_NODES：完整保留 16 频段 ERB 避让、BPM 卷积混响与可选 VST3。

排雷与盲听裁判插件
6. AUDITORS：精简为 6 项硬排雷门禁，毒指标统一降级到 legacy_info_only.py。
7. JUDGES：默认 subagent_handoff（独立 Subagent 文件握手），可选 api_audio_judge（无头跑批）或 noop_judge（离线兜底）。


开源轻量档：profiles/profile_lite.toml（纯本地单卡零门槛）
给只有一张 8GB 本地显卡、没有 Colab、也不想接云端 API 的用户：全部走 local_worker，单句 rvc_applio + 6 项客观排雷 + noop_judge（或宿主 Subagent 盲选）+ 内置 Pedalboard 混音，零付费依赖开箱跑通。

满血旗舰档：profiles/profile_pro.toml（本地 4060 + Colab 满血）
你自己日常用的天花板配置：炼丹与多模型分离走 colab_a100，副歌高潮句在 colab_l4 狂抽 6~10 个 Seed，盲听走 subagent_handoff（Antigravity / Claude Code 独立 Subagent 零成本盲选），混音挂载本地 .vst3 母带链。
6 步全自动出片流水线（零人工介入）

一条音质底线：中间所有步骤统一用 44.1 kHz / 32-bit float 浮点音频直通（若轻声版回退到 KLM 4.9 48k 则用 soxr VHQ 无损对齐），绝不来回降采样毁高频；最终母带导出 48 kHz / 24-bit FLAC 无损成品。



Stage 0：全自动角色炼丹入库
coverharness train
Colab A100 一次性练好，自动洗数据、盯 Loss 防炸、横评挑最优权重存 Drive。
自动洗干声底料：脚本自动扫描 10~20 分钟角色官方干声，自动剔除带混响、底噪、削波爆音和过短的脏切片，统一响度与采样率。
轻声/常规版（clean）— 冲上限 + 自动兜底： • 在 Colab A100 上开启 bf16 + 梯度裁剪，优先拿 Applio RefineGAN KLM 5.0 (44.1k) 冲极致顺滑高频；监控脚本一旦发现 Loss 爆掉/变 NaN，自动切回最稳的 HiFi-GAN KLM 4.9 (48k) 完成训练，绝不卡死。
高音爆发版（belt）— 纯高张力单独微调： • 只挑角色大喊、哭腔、撕裂的高张力唱段在 A100 上单独微调 YingMusic-SVC（严禁把轻声和嘶吼混在一起训，防 loss 震荡）；新角色尚未微调前自动用 Seed-VC 双参考模式兜底。
自动挑最优 Epoch：训完后 Agent 自动拿测试曲横评 150 / 200 / 250 / 300 轮权重，按声纹 + 局部粗糙度 + 音分自动锁死最稳的那个 .pth 存进 Google Drive。


Stage 1：多模型极致分离 + 过零点切句
coverharness prep
源干声越干净，成品上限越高；长乐句不断开，保住呼吸感。
多模型叠加分离（Colab 跑）：沿用你现有 roformer_4stem.py 的独唱和声与误切干声救回逻辑，升级 Mel-Band RoFormer + BS-RoFormer 多权重融合，拆出极净主唱干声、背景和声轨和纯伴奏。
歌词粗定位与防呆兜底：先跑 Qwen3-ForcedAligner-0.6B 标出每句歌词的大致语义边界，融合进 acoustic_profiler.py 特征；遇到长拖音/嘶吼导致时间戳异常或切点落在高音量元音上时，自动抛弃异常切点，无缝退回纯 Silero VAD v6 能量谷值切句。
换气谷值 + 过零点精切：在句间缝隙用 Silero VAD v6 + 短时 RMS 锁定声音最安静的能量最低谷，微调到波形过零点下刀（零爆音）。遇到十几秒不换气的快嘴/连唱找不到低谷时，直接合并为 15~25 秒长 PhraseSegment 整体送进 Colab L4 推理，绝不在元音中间硬切。
写入单句体检档案：用你现有的 utils/f0.py（swift_f0 + 抗八度毛刺 YIN，CPU 180x 实时）算好每句的 f0_p50、f0_p95 和能量，写进 manifest.json。


Stage 2：全自动源声预处理
coverharness guide
默认保住 44.1kHz 完整高频，绝不一刀切降采样。


默认路线：原唱干声直通（保高频空气感）
所有歌曲默认直接用 Stage 1 分出来的 44.1 kHz 干净干声。本地用 Parselmouth 做轻度共振峰补偿和低切（去掉男声浑浊低频），同时备份 6kHz+ 清辅音瞬态包络，完整保留原唱的情绪起伏与高频空气感。

自动救火路线：按需调用 SoulX-Singer 洗白
仅限中/英/粤语男歌女唱、且质检发现某几句原唱男声胸腔味实在洗不掉（speaker_similarity < 0.75）时，Agent 才只对这几句自动调用 SoulX-Singer 洗白并 soxr VHQ 升频；日语歌（lang == "ja"）由路由硬跳过 SoulX，绝不拖累整首歌高频与日语咬字。


Stage 3：换音色 + 狂抽多版本
coverharness convert
前后带 2 秒上下文防断层，狂抽 6~10 个 Seed 替代手动修音。
前后多带 2 秒一起推理：转第 i 句时前后各多带 2 秒相邻音频送进模型，转完用 stitch.py 在换气谷值处余弦交叉淡化裁回，彻底消灭句首冷启动卡顿。
按曲风自动选单底座还是双引擎： • 全曲高能燃曲 / 摇滚：中英优先统一走 YingMusic-SVC (belt) 单一底座；日语高音燃曲自动将 YingMusic-SVC 与 Seed-VC 一并抽卡送入盲听池比拼，兼顾高音爆发与日语咬字。 • 主歌贴耳气声 + 副歌大爆发反差曲：主歌走 Applio (clean)（支持可选 FCPE hop=64 抓细微颤音与气声），副歌走 YingMusic-SVC (belt) 扛高音；拼轨后自动跑一遍 LTAS 长期平均频谱对齐，把两套引擎的麦克风底色拉齐。
高潮句狂抽 6~10 个随机 Seed（Colab L4 并行跑）：不搞容易拉出假电音的自动修音脚本，直接靠满步数多抽几遍，挑出天生音准最稳、感情最炸的天然好 Take。
保留自然换气：直接保留干净干声里的自然换气做轻度门限，不硬贴静态呼吸录音，避免情绪脱节。


Stage 4：6 项硬排雷 + Subagent 盲听握手
coverharness audit && judge
第一关只杀 6 类硬伤，第二关走防作弊文件握手让独立 Subagent 盲选灵魂。

裁判层级
检查项与模块
判定逻辑（只杀硬伤，不教审美）
 
第一关：6 项排雷
分离 / 音准 / 声纹
separation_auditor
pitch_auditor
similarity_auditor
拦截伴奏漏声与削波；用音分（cents）查跑调与八度跳变；声纹首选同门 ERes2NetV2（CN-Celeb EER 3.81%，短句比 CAM++ 更准，保留 CAM++ 兼容）盯角色相似度及混音前后漂移。
第一关：6 项排雷
电音 / 齿音 / 母带
roughness_auditor
vocal_auditor
mix_auditor
只保留 0.5s 局部电音 bad_spans、静音底噪、绝对齿音峰值，以及 LUFS / True Peak / LRA / 300–5000Hz 掩蔽 硬门禁。
已降级（不拦截）
5 类误导毒指标
legacy_info_only.py
Audiobox PQ/CE、SingMOS、UTMOS22、对比男原唱频段差值、全局电子管提示全部降级为只记日志，彻底杜绝大模型被带偏去糊高频或砍存在感。
第二关：盲听选灵魂
独立 Subagent 握手
blind_packer.py
subagent_handoff.py
1. judge pack：把过关的 2~3 条候选随机洗牌成 track_A/B/C.mp3，删光标签，谜底存目录外 blind_key.json。
2. 独立 Subagent 盲听：Antigravity / Claude Code 起新上下文多模态 Subagent 听完落盘 verdict.json。
3. judge commit：反查谜底锁死 1 号主唱与 2 号叠唱轨，自动续跑。

全军覆没自动单句重修：某句没有合格候选时，Agent 查下方处方表只改这一句参数重跑（最多 3 轮）。
越改越差自动撤回：每次修改记进 attempt_ledger，连续 2 次变差自动回滚最高分版本，跑出的高分参数自动沉淀进角色声库。


Stage 5：全自动唱片级混音与母带
coverharness mix
完整复用你现有的 V2.2 混音核心资产，直接输出发行级无损成品。
副歌异源双轨叠唱：正中间放盲选出的 Top-1 主唱，把 Top-2 异源高分版本铺到极左极右（±12ms 微延迟、±4 cents 微音差、-14 dB），副歌瞬间变厚有棚感。
背景和声同角色化：原曲分离出的背景和声轨用轻量 DDSP-SVC 6.3 微调共振峰转成角色自己的垫音。
16 频段动态避让 + 段落空间混响（原样复用 dsp/ 核心算法）： • 本地通过 Pedalboard 挂载去齿音、动态共振驯服、清辅音清晰度增强与可选本地 .vst3 插件（不做强行自动拉音准，保持自然真人感）。 • 原样复用 mix_nodes.py 里的 16 频段 Bark/ERB 动态频谱避让（SpectralPocketMixNode）给伴奏 Mid 声道精准挖槽。 • 空间感随段落自动演进：主歌贴耳干声 ➔ 副歌上 ir_bank.py BPM 同步 Pre-delay 的 Plate/Hall 卷积混响（带湿声侧链避让防糊字）+ 句尾 Throw Delay 回声甩尾。
母带响度交付：两遍线性响度母带 + mix_auditor 校验整曲 LUFS 与真峰值（≤ -1.0 dBTP），导出 48 kHz / 24-bit FLAC 无损成片。
整首歌的总档案格式（manifest.json）
废除旧版 env.py 全局变量和 14.5KB 手写字典校验 recipe.py，全部收敛进 Pydantic v2 的 schema/。宿主 Agent 全程围绕 workspace/<job_id>/manifest.json 运转，断点续跑、单句盲选和回滚账本全记在这里。
from enum import Enum
from pathlib import Path
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class LanguageCode(str, Enum):
    ZH = "zh"
    YUE = "yue"
    EN = "en"
    JA = "ja"


class AudioArtifact(BaseModel):
    """统一音频文件记录，强制带上采样率和哈希防错"""
    uri: Path
    sample_rate: int = Field(default=44100, description="中间流程统一 44100Hz")
    channels: Literal[1, 2] = 1
    duration_ms: int
    sha256: str
    integrated_lufs: Optional[float] = None


class AuditScoreCard(BaseModel):
    """双层裁判成绩单（第一关 6 项硬排雷 + 第二关盲听优选）"""
    speaker_similarity: float          # ERes2NetV2 (首选) / CAM++ 像不像角色 (0~1, 越高越像)
    f0_rmse_cents: float               # 音准误差（单位：音分 cents，越低越准）
    octave_jump_spans: int             # 八度跳变/破音片段数 (0 为佳)
    roughness_bad_spans: int           # 0.5s 局部电音毛刺片段数 (0 为佳)
    sibilance_crest_db: float          # 6-9kHz 绝对齿音峰值
    silence_leak_rms_db: float         # 静音段底噪泄漏
    judge_backend: Optional[Literal["subagent_handoff", "api_audio", "noop"]] = None
    judge_emotion_rank: Optional[int] = None     # 盲听排名 (1=最有感染力)
    judge_emotion_notes: Optional[str] = None    # 盲听简评（真假音过渡/情绪/连贯度）
    passed: bool


class CandidateTake(BaseModel):
    """抽卡生成的一条候选音频"""
    take_id: str
    cache_key: str                     # SHA256 缓存键，没改参数直接复用
    backend: Literal["local_4060", "colab_l4", "colab_a100", "ssh_remote"]
    engine: Literal["rvc_applio", "yingmusic_svc", "seed_vc", "ddsp_reflow"]
    sub_persona: Literal["clean", "belt"]
    seed: int
    params: Dict[str, float | int | str | bool]
    artifact: AudioArtifact
    audit: Optional[AuditScoreCard] = None


class PhraseSegment(BaseModel):
    """按自然换气切出来的一句歌词"""
    phrase_id: str                     # 如 "p_017"
    core_start_ms: int                 # 换气谷值 + 过零点起点
    core_end_ms: int                   # 换气谷值 + 过零点终点
    pad_left_ms: int = 2000            # 前后多带 2 秒上下文防断层
    pad_right_ms: int = 2000
    lang: LanguageCode
    lyrics: str
    section_role: Literal["sparse_verse", "pre_chorus", "dense_chorus", "bridge"]
    f0_p50_hz: float
    f0_p95_hz: float
    energy_rms_db: float
    source_slice: AudioArtifact
    guide_slice: Optional[AudioArtifact] = None   # 仅在男声洗不掉时自动补跑 SoulX
    candidates: List[CandidateTake] = Field(default_factory=list)
    selected_take_id: Optional[str] = None        # 盲选出的 1 号主唱轨
    double_track_take_id: Optional[str] = None    # 2 号副歌左右叠唱轨


class AttemptRecord(BaseModel):
    """修改记录本：越改越差时自动撤回"""
    attempt_seq: int
    phrase_id: str
    action_reason: str
    prev_best_take_id: Optional[str]
    new_take_id: str
    score_delta: float
    rolled_back: bool = False


class SongManifest(BaseModel):
    """整首歌的总档案"""
    schema_version: Literal["2.0"] = "2.0"
    job_id: str
    character_id: str
    global_pitch_shift_semitones: int
    stems: Dict[Literal["lead_dry", "harmony_dry", "instrumental"], AudioArtifact]
    phrases: List[PhraseSegment]
    attempt_ledger: List[AttemptRecord] = Field(default_factory=list)
本地 4060 与 Colab 无人值守防坑铁律
全自动最怕半路爆显存卡死或者 Colab 忘了关把额度烧光，这 4 条直接写死在调度代码里：


1. Colab 跑完立刻自动关机，绝不挂机烧 CCU
Colab 连着 GPU 就按秒扣额度。colab_worker.py 严格执行“打包上传 → 跑完拉回音频 → 立刻释放运行时（unassign）”，一首歌实际占 L4 仅 6~10 分钟，约耗 0.2~0.4 CCU。

2. 角色模型与中间缓存全存 Google Drive
Colab 回收机器会清空临时盘，把 models/ 权重库和每首歌的 workspace/ 缓存挂载到 Google Drive，下次开机直接秒读。

3. 本地 4060 兜底时：同模型批跑，换模型杀进程
本地 8GB 显卡上同引擎坏句凑一批跑完，切换引擎时直接 terminate() 杀子进程 100% 清空显存，启动首行锁死显存红线防掉进共享内存：
import torch
torch.cuda.set_per_process_memory_fraction(0.85)  # 本地锁死 ~6.8GB 防卡死
torch.backends.cuda.matmul.allow_tf32 = True      # 4060 开启 TF32 加速

4. 算力、裁判与炼丹策略全写进 profile_pro.toml
任何环境切换都不改源码，直接换配置文件即可：
[runtime]
train_and_separate = "colab_a100"     # 自动炼丹 + 多模型分离
batch_convert      = "colab_l4"       # 整段满血狂抽 6~10 个 Seed
quick_heal_and_mix = "local_4060"     # 单句快修 + 本地 VST3 混音

[judge]
mode = "subagent_handoff"             # 可选: api_audio | noop

[training]
clean_primary  = "refinegan_klm50_44k"
clean_fallback = "hifigan_klm49_48k"  # KLM 5.0 炸炉自动切换
收敛后的 CoverHarness v2.0 仓库目录
基于你现有仓库实测源码彻底收口：直接保留最值钱的 utils/f0.py、dsp/、separators/、analyzers/ 与 stitch.py 算法资产；把散落的旧 env.py、recipe.py、character.py 收敛进 Pydantic schema/；把旧 blind.py 升格吸收进 judges/。
CoverHarness/
├── pyproject.toml                         # [改造] 依赖管理 + entry_points 外部插件发现
├── README.md                              # [改造] 零人工闭环架构说明 + Lite/Pro 快速上手
├── ARCHITECTURE_V2.md                     # [新增] 架构设计文档
├── profiles/                              # [新增] 开箱即用配置模板
│   ├── profile_lite.toml                  # 纯本地 8GB 单机版（零云端/零 API 也能跑通）
│   └── profile_pro.toml                   # 本地 4060 + Colab L4/A100 + Subagent 盲听满血版
├── notebooks/
│   └── colab_worker.ipynb                 # [新增] 云端无头批处理 Notebook，跑完自动释放 GPU
├── docs/
│   └── plugin_development.md              # [新增] 第三方插件 entry_points 开发规范
├── src/coverharness/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                             # [改造] run | prep | convert | audit | judge | mix | train
│   ├── interfaces.py                      # [改造] 7 大插件抽象基类（新增 RuntimeBackend / JudgePlugin）
│   ├── registry.py                        # [改造] 7 大注册表 + importlib.metadata entry_points
│   ├── schema/                            # [重构收敛] 统一 Pydantic v2 数据契约（零手写 dict 校验）
│   │   ├── config.py                      # 替代旧 env.py 全局配置，无 import 副作用
│   │   ├── character.py                   # 瘦身重写旧 character.py，支持多模型/多情绪干声声库
│   │   ├── recipe.py                      # 替代旧 recipe.py，支持按 phrase_id 声明式覆写
│   │   └── manifest.py                    # 单句级状态机核心（PhraseSegment / CandidateTake / SongManifest）
│   ├── core/                              # [新增] 全自动状态机控制面
│   │   ├── orchestrator.py                # 全自动主循环（支持 Subagent 握手暂停与断点续跑）
│   │   ├── cache.py                       # SHA256 内容寻址缓存
│   │   └── guardrails.py                  # AttemptLedger 账本 + Delta 校验 + 连续劣化自动回滚
│   ├── runtime/                           # [新增] 第 1 类插件：算力执行后端
│   │   ├── local_worker.py                # 本地 4060 同步执行与显存隔离
│   │   ├── colab_worker.py                # Drive 同步 + Colab L4/A100 批跑 + 自动 unassign
│   │   └── ssh_worker.py                  # 通用远程 Linux/AutoDL/RunPod 执行器
│   ├── separators/                        # [保留核心] 第 2 类插件：人声分离
│   │   └── roformer_4stem.py              # 剥离旧 env 依赖，保留独唱和声/误切干声救回逻辑
│   ├── analyzers/                         # [保留+新增] 第 3 类插件：声学分析与乐句切分
│   │   ├── features.py                    # ERB 掩蔽 / 气口齿音 / 发声张力 / BPM 特征提取
│   │   ├── acoustic_profiler.py           # 输出并入 SongManifest
│   │   └── lyric_aligner.py               # Qwen3 对齐 + Silero VAD v6 谷值过零点防呆切句
│   ├── converters/                        # [改造+新增] 第 4 类插件：声线转换与拼接
│   │   ├── rvc_applio.py                  # KLM 5.0 (44.1k) 优先 + 炸炉自动回退 KLM 4.9 (48k)
│   │   ├── yingmusic_svc.py               # 高张力/冲高句主力（多 Seed 批量抽卡）
│   │   ├── phrase_router.py               # 按张力/音高/语种路由（日语禁用 SoulX，高音双模型比拼）
│   │   └── stitch.py                      # 保留余弦交叉淡化，升级为按气口无缝拼接
│   ├── dsp/                               # [保留核心] 第 5 类插件：声明式混音与母带
│   │   ├── ir_bank.py                     # 物理空间 IR 合成与共振峰驯服
│   │   ├── vocal_nodes.py                 # 全套人声链（预留 VST3 / 叠录节点）
│   │   └── mix_nodes.py                   # 16 频段 ERB 避让与两遍响度母带
│   ├── auditors/                          # [精简排雷] 第 6 类插件：6 项硬排雷门禁
│   │   ├── separation_auditor.py          # 伴奏漏声 / 削波 / 截止频点
│   │   ├── pitch_auditor.py               # 音分偏差 / 跑调帧占比 / 八度跳变区间
│   │   ├── similarity_auditor.py          # ERes2NetV2 (首选) / CAM++ 音色相似度 + 混音前后漂移
│   │   ├── roughness_auditor.py           # 只保留 0.5s 局部电音 bad_spans，砍掉全局电子管提示
│   │   ├── vocal_auditor.py               # 只保留静音底噪与绝对齿音峰值
│   │   ├── mix_auditor.py                 # 只保留 LUFS / True Peak / LRA / 300-5000Hz 掩蔽
│   │   └── legacy_info_only.py            # [降级] 收纳 Audiobox / SingMOS / 复古频段对比（仅日志）
│   ├── judges/                            # [新增/吸收] 第 7 类插件：主观盲听优选裁判（模型无关）
│   │   ├── blind_packer.py                # 吸收旧 blind.py 防作弊随机洗牌与去标签打包
│   │   ├── subagent_handoff.py            # [默认] 面向 Antigravity / Claude Code 文件握手协议
│   │   ├── api_audio_judge.py             # [可选] 无人值守纯 CLI/CI 多模态 API 裁判
│   │   └── noop_judge.py                  # [兜底] 纯离线无大模型时按排雷分自动选优
│   └── utils/                             # [收敛] 纯工具层（零业务耦合、零全局状态）
│       ├── f0.py                          # [原样迁入] swift_f0 + 抗八度毛刺 YIN + 颤音分析
│       └── audio.py                       # 从旧 env.py 抽出的 FFmpeg 探测、显存清理、读写工具
└── tests/                                 # [新增] 无 GPU 即可在 CI 跑通的核心单测
    ├── test_manifest_and_cache.py
    ├── test_guardrails.py
    └── test_registry_entrypoints.py
哪句唱坏了 AI Agent 怎么自动修？
质检拦下不合格的单句时，Agent 严禁把整首歌重来，必须按下面因果表只修当前这一句（最多重试 3 轮，越改越差自动撤回）：

检测出什么毛病
常见原因
Agent 自动执行的单句修法
 
跑调 / 破音 / 掉八度
f0_rmse_cents 超标或八度跳变
飙高音超出了 Applio 舒适区，或这次随机抽卡抽歪了。
立刻把这一句切到 yingmusic_svc (belt) 或 seed_vc 高音引擎。
拉高扩散步数，直接换 4~6 个新随机 seed 补抽，再过双层裁判。
音色不像角色 / 漏原唱
speaker_similarity < 0.75
男声原唱胸腔味没洗净，或角色特征权重给低了。
若是男歌直通：只对这一句自动补跑 SoulX-Singer 洗白男声味。
在 rvc_applio 中将 index_rate 提高到 0.78 ~ 0.85 重抽。
金属电音 / 齿音刺耳
局部 bad_spans 或 6–9kHz 齿音超标
源干声残留了伴奏毛刺，或单次声码器采样出毛刺。
检查该句伴奏残渣，必要时加大去混响/降噪强度后重抽 3 个 Seed。
混音阶段对该句单独加强动态去齿音，严禁乱加电子管染色。
情绪平淡 / 衔接断层
独立 Subagent 盲听打回或主副歌割裂
前后上下文给短了，或双引擎频响底色没对齐。
把前后多带的上下文从 2000ms 扩到 3000ms 重抽 3 个 Seed。
对双引擎衔接段执行 LTAS 音色底色对齐，拉齐主副歌质感。

分三步开发，每步都能直接跑通听效果
按下面三步把旧资产无缝融合进新骨架，每一步都能直接出歌验证：


第一步：地基收敛 + 6 项排雷门禁
落地 schema/（替代旧 env/recipe/character）、core/cache.py、core/guardrails.py 和 7 大插件注册表；把 utils/f0.py、dsp/、separators/ 原样迁入，同时完成 6 项排雷门禁精简与毒指标降级。

第二步：Colab 算力 + Subagent 盲听握手
写好 colab_worker.py（Drive 同步 + 跑完自动释放）和 judges/blind_packer.py + subagent_handoff.py，跑通高潮句狂抽 6~10 个 Seed 与 Antigravity / Claude Code 独立 Subagent 盲听闭环。

第三步：自动炼丹防炸 + Lite/Pro 开源发布
接上 Stage 0 自动洗数据 + KLM 5.0 → 4.9 炸炉自动回退脚本、副歌异源叠唱与 LTAS 音色对齐，补齐 profile_lite.toml / profile_pro.toml 和无 GPU 单测，正式发版。
