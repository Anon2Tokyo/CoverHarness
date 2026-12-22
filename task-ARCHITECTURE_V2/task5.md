# task5.md — 第 6 类插件：6 项硬排雷门禁与毒指标降级（`auditors/*`）

## 1. 目标与边界

### 目标
- 将 `auditors/` 全部解耦至 `schema/*` 与 `utils/*`。
- 严格落实 `ARCHITECTURE_V2.md` 第 1 关 **6 项硬排雷门禁**，彻底砍掉会带偏大模型的 5 类毒指标门禁拦截：
  1. `separation_auditor`：伴奏漏声 / 削波 / 截止频点。
  2. `pitch_auditor`：音分偏差 / 跑调帧占比 / 八度跳变区间。
  3. `similarity_auditor`：首选 **ERes2NetV2**（lazy 加载），自动回退 **CAM++**，记录 `embedding_backend`，并保留 `post_dsp_speaker_similarity_auditor` 漂移检测。
  4. `roughness_auditor`：**只因 0.5s 局部电音 `bad_spans` 拦截 `passed`**，砍掉全局平坦度失败拦截与全局 `tube_warmth` 警告/修复建议。
  5. `vocal_auditor`：**只因静音底噪（`silence_leak_rms_db`）与绝对齿音峰值（`sibilance_6k_9k_crest_db`）拦截 `passed`**；将“对比男原唱频段差值” (`harsh_2500_6500_delta_db`, `fatigue_2k_4k2_delta_db`, `warmth_150_350_delta_db`, `sibilance_6k_9k_delta_db`) 降级为仅记录于 `metrics` / `info_only_notes`！
  6. `mix_auditor`：保留 LUFS / True Peak / LRA / 300–5000Hz 掩蔽 / 相位 / PSR / 过湿混响 / 原唱和声泄漏硬门禁；将 `ltas_tilt_delta_db`（对比男原唱频段倾斜差值）降级为 `info_only_notes` 不再拦截 `passed`！
- 新建 `auditors/legacy_info_only.py`，收纳 `AudioboxMixAuditor`（`audiobox_mix_auditor`）、`SingMosAuditor`（`singmos_auditor`）并新增 `Utmos22Auditor`（`utmos22_auditor`），**全部强制 `info_only=True`、`passed=True`、`warnings=[]`、`repair_hints=[]`**。
- 新增 `aggregate_six_gate_scorecard(reports)` 聚合生成 `AuditScoreCard`。
- 同步更新 `tests/test_harness_core.py` 中对应旧毒指标拦截的断言（严禁删测试！仅调整断言以适配新契约：指标仍准确算出、但不再作为拦截毒指标置 `passed=False`）。

### 边界
- **范围内**：`auditors/*`（删除已迁入 `legacy_info_only.py` 的旧 `audiobox_auditor.py`、`singmos_auditor.py`）、更新 `tests/test_harness_core.py` 对应 `test_m5` / `test_m11` 断言、新建 `tests/test_auditors_and_judges.py`。
- **范围外**：不下载 ERes2NetV2 / CAM++ / Audiobox / SingMOS / UTMOS22 权重；全部模型调用支持 `_embed_fn` / `_score_fn` / `_predict_fn` Mock。

---

## 2. 涉及文件
- 修改 `src/coverharness/auditors/__init__.py`
- 修改 `src/coverharness/auditors/separation_auditor.py`（仅去旧依赖）
- 修改 `src/coverharness/auditors/pitch_auditor.py`（`..f0` → `..utils.f0`）
- 修改 `src/coverharness/auditors/similarity_auditor.py`
- 修改 `src/coverharness/auditors/roughness_auditor.py`
- 修改 `src/coverharness/auditors/vocal_auditor.py`
- 修改 `src/coverharness/auditors/mix_auditor.py`
- 新建 `src/coverharness/auditors/legacy_info_only.py`
- 删除 `src/coverharness/auditors/audiobox_auditor.py`（迁移至 `legacy_info_only.py`）
- 删除 `src/coverharness/auditors/singmos_auditor.py`（迁移至 `legacy_info_only.py`）
- 修改 `tests/test_harness_core.py`（适配 `test_m5` / `test_m11` 中已降级毒指标的新契约，保留全部测试函数！）
- 新建 `tests/test_auditors_and_judges.py`

---

## 3. 详细实现逻辑与接口契约

### 3.1 `src/coverharness/auditors/similarity_auditor.py`
- 替换 `..character` → `..schema.character`、`..env` → `..schema.config.get_config()`。
- 新增 `_load_eres2netv2(ckpt_path: Path)` lazy 加载器（可选 modelscope / torch 构造 ERes2NetV2，不可用时返回 `None` 或抛出由调用方优雅 fallback 至 CAMPPlus）。
- `SpeakerSimilarityAuditor.audit()` 新增参数 `backend: Literal["eres2netv2", "campplus", "auto"] = "auto"`：
  - 若提供 `_embed_fn`，`embedding_backend = "mock_injected"`；
  - `backend in ("auto", "eres2netv2")` 时优先尝试 ERes2NetV2，未找到权重/依赖则无缝回退至 CAMPPlus（`embedding_backend = "campplus"`），并记录于 `metrics["embedding_backend"]`。
- 完整保留 `PostDspSpeakerSimilarityAuditor` 与 `_load_campplus_cls` 命名空间隔离逻辑。

### 3.2 `src/coverharness/auditors/roughness_auditor.py`
- 替换 `..character` → `..schema.character`。
- 仍计算并写入 `metrics["roughness_flatness_ratio"]` 与 `metrics["gritty_character_guard"]`（日志与历史兼容）。
- **硬性变更**：
  - 仅当 `bad_spans` 非空时添加 warning、`repair_hints` 并置 `passed = False`。
  - 全局 `ratio > max_flat_ratio` **不再**置 `passed = False`，**不再**生成包含 `tube_warmth` 的 warning 或 `repair_hints`！改为写入 `info_only_notes: List[str]`。

### 3.3 `src/coverharness/auditors/vocal_auditor.py`
- 仍计算并写入全部指标：`harsh_2500_6500_delta_db`, `fatigue_2k_4k2_delta_db`, `warmth_150_350_delta_db`, `sibilance_6k_9k_crest_db`, `sibilance_6k_9k_delta_db`, `sibilance_peak_hz`, `silence_leak_rms_db`, `silence_leak_peak_db`。
- **硬性变更**：
  - 仅保留 2 项硬门禁置 `passed = False`：
    1. `sil_leak_rms_db > max_sil_rms_db`（默认 `-46.0 dBFS`）
    2. `conv_sib_crest > max_sib_crest_db`（默认 `-4.0 dB`，绝对齿音峰值！）
  - `harsh_2500_6500_delta_db`、`fatigue_2k_4k2_delta_db`、`warmth_150_350_delta_db`、`sibilance_6k_9k_delta_db` 等对比原唱频段差值**全部降级写入 `info_only_notes`**，不再触发 `warnings` 或置 `passed = False`。

### 3.4 `src/coverharness/auditors/mix_auditor.py`
- 保留 LUFS、True Peak、LRA、300–5000Hz masking、PSR、相位相关、过湿混响、原唱和声泄漏等硬门禁。
- 将 `ltas_tilt_delta_db`（对比原唱明暗倾斜差值）从 `warnings` 拦截中移入 `info_only_notes`，防止跨性别男歌女唱因女声自然更亮被误杀。

### 3.5 `src/coverharness/auditors/legacy_info_only.py`
- 包含 3 个降级信息插件（类属性 `info_only: bool = True`）：
  1. `@AUDITORS.register("audiobox_mix_auditor") class AudioboxMixAuditor(AuditorPlugin)`（完整保留 `_predict_fn` Mock 计算 PQ/CE 与 delta，写入 `metrics` 和 `info_notes`，但恒返回 `passed=True, warnings=[], repair_hints=[], info_only=True`）
  2. `@AUDITORS.register("singmos_auditor") class SingMosAuditor(AuditorPlugin)`（完整保留 `_score_fn` / `_asr_fn` / `_normalized_cer`，写入 `metrics` 和 `info_notes`，但恒返回 `passed=True, warnings=[], repair_hints=[], info_only=True`）
  3. `@AUDITORS.register("utmos22_auditor") class Utmos22Auditor(AuditorPlugin)`（支持 `_score_fn` 或 lazy `torch.hub` 优雅跳过，恒返回 `passed=True, warnings=[], repair_hints=[], info_only=True`）

### 3.6 `src/coverharness/auditors/__init__.py`
- 注册并导出 6 项硬排雷插件 + `PostDspSpeakerSimilarityAuditor` + 3 个 `legacy_info_only` 信息插件。
- 新增 `aggregate_six_gate_scorecard(reports: Dict[str, Dict[str, Any]]) -> AuditScoreCard`：
  - 从 `speaker_similarity_auditor` 提取 `speaker_similarity`（默认 `0.0`）；
  - 从 `pitch_f0_auditor` 提取 `f0_rmse_cents` 与 `len(octave_jump_spans)`；
  - 从 `vocal_roughness_auditor` 提取 `len(bad_spans)`；
  - 从 `vocal_artifact_auditor` 提取 `sibilance_6k_9k_crest_db` 与 `silence_leak_rms_db`；
  - 综合所有非 `info_only` 报告的 `passed` 布尔值输出 `AuditScoreCard`。

---

## 4. 纯 CPU 验收标准与可执行 `pytest` 命令

### 验收标准
1. `roughness_auditor`：全局平坦度高但无 0.5s 局部 `bad_spans` 时 `passed == True` 且 `repair_hints` 不含 `tube_warmth`；注入局部突发噪声坏点时 `passed == False` 且 `bad_spans` 非空。
2. `vocal_auditor`：高 `harsh_2500_6500_delta_db` / `fatigue_2k_4k2_delta_db` 但静音干净、绝对齿音达标时 `passed == True` 且指标仍记录在 `metrics` 与 `info_only_notes`；注入静音底噪或极强绝对齿音时 `passed == False`。
3. `similarity_auditor`：`backend="auto"` 在无 ERes2NetV2 权重时优雅回退到 CAMPPlus（或 Mock `_embed_fn`），`embedding_backend` 明确写入 `metrics`。
4. `legacy_info_only`：即便 Mock 出极低 Audiobox PQ (`pq_delta=-3.0`)、极低 SingMOS (`1.5`) 或极低 UTMOS22 (`1.2`)，三个插件也**必须**返回 `passed == True, warnings == [], repair_hints == [], info_only == True`。
5. `aggregate_six_gate_scorecard` 准确输出合法 Pydantic `AuditScoreCard`。
6. 原有 `tests/test_harness_core.py` **不删任何用例**且全绿。

### 可执行 `pytest` 命令
```powershell
& "E:\soyo-github\side-hustle\.venv\Scripts\python.exe" -m pytest -q tests/test_auditors_and_judges.py tests/test_harness_core.py
```
