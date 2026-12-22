# task6.md — 第 7 类插件：防作弊盲听打包与多模式盲听裁判（`judges/*`）

## 1. 目标与边界

### 目标
- 吸收旧 `src/coverharness/blind.py` 的全部能力，升格为第 7 类插件 `JUDGES`。
- 实现防作弊 N-way 随机洗牌与去标签打包器 `judges/blind_packer.py`（A/B/C/... 洗牌、剥离 metadata、谜底严格保存在 `blind_dir` 之外）。
- 实现 3 大裁判插件：
  1. `subagent_handoff`（默认）：面向 Antigravity / Claude Code 的独立上下文多模态 Subagent 文件握手协议（`pack` → 暂停等 `verdict.json` → `commit`）。
  2. `api_audio`（可选）：无人值守 CLI/CI 多模态 API 裁判（支持 `_api_fn` Mock 注入，默认 lazy `google.genai`）。
  3. `noop`（兜底）：纯离线无大模型时按 6 项硬排雷 `score_audit_card` 自动选出 Top-1 主唱与异源 Top-2 叠唱轨。

### 边界
- **范围内**：`src/coverharness/judges/__init__.py`、`blind_packer.py`、`subagent_handoff.py`、`api_audio_judge.py`、`noop_judge.py`、扩展 `tests/test_auditors_and_judges.py`。
- **范围外**：本任务**不删除** `src/coverharness/blind.py`（在 `task8.md` 清理）；不发起真实 Gemini/OpenAI API 网络调用。

---

## 2. 涉及文件
- 完善 `src/coverharness/judges/__init__.py`
- 新建 `src/coverharness/judges/blind_packer.py`
- 新建 `src/coverharness/judges/subagent_handoff.py`
- 新建 `src/coverharness/judges/api_audio_judge.py`
- 新建 `src/coverharness/judges/noop_judge.py`
- 扩展 `tests/test_auditors_and_judges.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/judges/blind_packer.py`
- 完整保留旧 `blind.py` 的 `select_blind_audit_windows` 与 `pack_blind_audit_clips`（改用 `utils.audio.resolve_ffmpeg` 与 `schema.character`）。
- 新增 v2.0 单句级 N-way 防作弊打包与谜底反查：
  1. `pack_phrase_candidates(job_dir: Path, phrase: PhraseSegment, candidates: List[CandidateTake], blind_dir: Optional[Path] = None, audio_format: Literal["mp3", "wav"] = "mp3", ffmpeg_bin: Optional[str] = None, bitrate: str = "192k") -> Dict[str, Any]`
     - 至少需要 1 条候选；使用 `random.SystemRandom().shuffle(...)` 随机打乱顺序，分配标签 `track_A`, `track_B`, `track_C`, ...（最多 26 条）。
     - 若 `audio_format == "mp3"` 且存在可用 `ffmpeg`，调用 ffmpeg `-map_metadata -1 -ar 44100 -ac 2 -b:a <bitrate>` 导出完全脱敏 MP3；否则（或 `audio_format == "wav"`）用 `soundfile` 重新写出无 metadata 的干净 `FLOAT`/`PCM_16` WAV。
     - 将谜底写入 **`blind_dir` 之外** 的 `job_dir / "blind_keys" / f"{phrase.phrase_id}_blind_key.json"`，记录 `mapping: {"track_A": {"take_id": ..., "engine": ..., "seed": ...}, ...}`、`phrase_id`、`blind_dir`、`created_at`。
     - **严禁**将 `blind_key.json`、`take_id`、`engine`、`seed` 写入 `blind_dir` 内任何文件或文件名！
     - 返回 `{"phrase_id": ..., "blind_dir": str(...), "key_path": str(...), "tracks": {"track_A": str(path), ...}, "labels": [...]}`。
  2. `commit_blind_verdict(key_path: Path, verdict: Dict[str, Any]) -> Dict[str, Any]`
     - 读取 `blind_key.json`；校验 `verdict["selected_label"]`（必填）位于 `mapping` 中；可选校验 `double_track_label` 与 `rankings: List[Dict[str, Any]]`（含 `label`, `rank`, `notes`）。
     - 反查返回真实 `{"phrase_id": ..., "selected_take_id": ..., "double_track_take_id": ..., "rankings": [{"take_id": ..., "rank": ..., "notes": ...}, ...]}`。
     - 可将 `selected_take_id` / `double_track_take_id` 写回 `AuditScoreCard`（供 `orchestrator` 更新 `manifest.json`）。

### 3.2 `src/coverharness/judges/subagent_handoff.py`
- 注册名：`@JUDGES.register("subagent_handoff") class SubagentHandoffJudge(JudgePlugin)`。
- 独立方法：
  - `pack(ctx, phrase, candidates, audio_format="mp3", blind_dir=None) -> Dict[str, Any]`：
    - 仅打包 `audit is None or audit.passed` 的合格候选（若全为空则抛出 `ValueError`）；
    - 调用 `pack_phrase_candidates(...)`；
    - 在 `blind_dir` 内写入 `handoff_request.json`（只含匿名 `tracks` 路径、评判标准：真假音过渡自然度/情绪感染力/句内连贯性、要求独立 Subagent 输出的 `verdict.json` 路径及 JSON schema，**绝不含谜底/引擎/Seed**）。
  - `commit(key_path: Path, verdict_path: Path) -> Dict[str, Any]`：读取 `verdict.json` 并调用 `commit_blind_verdict`。
- `judge_phrase(ctx, phrase, candidates, params=None) -> Dict[str, Any]`：
  - 默认 `blind_dir = ctx.job_dir / "blind_handoff" / phrase.phrase_id`，`verdict_path = blind_dir / "verdict.json"`，`key_path = ctx.job_dir / "blind_keys" / f"{phrase.phrase_id}_blind_key.json"`。
  - 若 `verdict_path.is_file()` 且 `key_path.is_file()`：自动调用 `commit()`，返回 `{"status": "committed", "judge_backend": "subagent_handoff", ...}`。
  - 否则：调用 `pack()`，返回 `{"status": "pending_handoff", "judge_backend": "subagent_handoff", "blind_dir": ..., "handoff_request_path": ..., "verdict_path": ..., "key_path": ...}`。

### 3.3 `src/coverharness/judges/api_audio_judge.py`
- 注册名：`@JUDGES.register("api_audio") class ApiAudioJudge(JudgePlugin)`。
- 支持参数：`_api_fn: Optional[Callable[[Dict[str, Path], str], Dict[str, Any]]]`（用于纯 CPU 单测 Mock）、`model`、`api_key_env="GEMINI_API_KEY"`、`audio_format="wav"`。
- 流程：先通过 `pack_phrase_candidates` 匿名洗牌打包 -> 调用 `_api_fn`（若未注入则 lazy import `google.genai` 使用环境变量中的 key，缺失时抛清晰 `RuntimeError`） -> 落盘 `verdict.json` -> 调用 `commit_blind_verdict` -> 返回 `{"status": "committed", "judge_backend": "api_audio", ...}`。

### 3.4 `src/coverharness/judges/noop_judge.py`
- 注册名：`@JUDGES.register("noop") class NoopJudge(JudgePlugin)`。
- 纯离线确定性优选：
  - 过滤 `c.audit is not None and c.audit.passed` 的候选（若无则退化使用全部候选）；
  - 使用 `core.guardrails.score_audit_card` 降序排序，第 1 名为 `selected_take_id`；
  - `double_track_take_id` 优先选择与 Top-1 **不同 `(engine, seed)`** 的最高分候选（异源双轨叠唱！），若仅剩 1 条候选则为 `None`。
  - 返回 `{"status": "committed", "judge_backend": "noop", "selected_take_id": ..., "double_track_take_id": ..., "rankings": [...]}`。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. `JUDGES.names()` 包含 `"subagent_handoff"`, `"api_audio"`, `"noop"`。
2. `pack_phrase_candidates`：
   - 产出匿名 `track_A/B/C` 音频文件，文件名与 `blind_dir` 内所有文件均不泄露 `take_id`/`engine`/`seed`；
   - `blind_key.json` 严格位于 `blind_dir` **之外**；
   - `commit_blind_verdict` 能精确反查真实 `take_id` 并拒绝非法 label（抛 `ValueError`）。
3. `SubagentHandoffJudge` 完整闭环测试：首次调用返回 `status == "pending_handoff"` 并生成 `handoff_request.json`；写入 `verdict.json` 后再次调用同一 `judge_phrase` 返回 `status == "committed"` 并准确反查主唱与叠唱 `take_id`。
4. `ApiAudioJudge` 通过 `_api_fn` Mock 跑通匿名打包 -> 评审 -> 反查提交全链路；未注入且无 key 时抛清晰 `RuntimeError`。
5. `NoopJudge` 准确按 `score_audit_card` 选出 Top-1，且 Top-2 优先挑选异源（不同 `engine`/`seed`）候选。
6. `tests/test_harness_core.py` 全绿。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_auditors_and_judges.py tests/test_harness_core.py
```
