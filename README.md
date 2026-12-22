# CoverHarness v2.0

**Zero-Manual-Tuning, Agent-Native, Pluggable AI Voice Cover Pipeline.**

[English](README.md) | [中文](README_zh.md) | [Architecture v2.0](ARCHITECTURE_V2.md) | [Plugin Guide](docs/plugin_development.md)

CoverHarness v2.0 turns AI voice covers into a **fully automated, phrase-level state machine** orchestrated around `workspace/<job_id>/manifest.json` (`SongManifest`). Instead of static black-box presets or destructive auto-tuning, it splits songs on breath valleys, draws multiple seeds across pluggable conversion engines, filters bad takes with **6 objective hard gates**, and selects the most expressive performance via an **independent blind-listening Subagent handshake** (compatible with Antigravity, Claude Code, or offline `noop` mode).

---

## What's New in v2.0

- **7 Pluggable Registries (`@register` + `entry_points`)**: `RUNTIME_BACKENDS`, `SEPARATORS`, `ANALYZERS`, `CONVERTERS`, `DSP_NODES`, `AUDITORS`, and `JUDGES` — auto-discovered via `importlib.metadata` with **zero import side effects**.
- **Phrase-Level State Machine (`manifest.json`)**: Driven by `CoverHarnessOrchestrator` with SHA256 `ContentAddressableCache` (0-second cache hits), `AttemptLedgerManager` (auto-heal bad phrases up to 3 rounds with automatic rollback on consecutive degradation), and resumable `awaiting_subagent_handoff` pauses.
- **Hybrid Local + Cloud Execution**: Run everything locally on a single 8 GB GPU (`profiles/profile_lite.toml`), or offload training / multi-model separation / multi-seed batching to Colab L4/A100 (via Colab 0.8.0 CLI with mandatory auto-stop & local fallback) or SSH while keeping orchestration, quick heals, and VST3 mastering local (`profiles/profile_pro.toml`).
- **6 Objective Hard Gates (Poison Metrics Demoted)**: Only hard defects block takes (`separation_auditor`, `pitch_f0_auditor`, `speaker_similarity_auditor` [ERes2NetV2-192 primary with automatic CAMPPlus fallback], `vocal_roughness_auditor`, `vocal_artifact_auditor`, `mix_reference_auditor`). Misleading perceptual scores (`audiobox_mix_auditor`, `singmos_auditor`, `utmos22_auditor`) are demoted to info-only logging in `auditors/legacy_info_only.py`.
- **Anti-Cheat Blind Judge Handshake**: `subagent_handoff` shuffles passing takes into metadata-stripped `track_A/B/C` clips, writes the answer key outside `blind_dir`, emits `handoff_request.json`, waits for `verdict.json`, and resumes straight into mastering.
- **44.1 kHz Float32 Internal Bus → 48 kHz / 24-bit FLAC Master**: Cosine crossfades with cross-engine LTAS matching, optional `hetero_double_track` chorus doubling, and two-pass linear loudness mastering.

---

## The 6-Stage Closed Loop

```text
Stage 0: `coverharness train`     ──► Wash dataset / clean KLM 5.0→4.9 fallback / belt YingMusic / best epoch
Stage 1: `coverharness prep`      ──► 4-stem separation + Qwen3/VAD zero-crossing slicing ──► manifest.json
Stage 2: `coverharness guide`     ──► 44.1 kHz float32 pass-through (JA hard-skips SoulX)
Stage 3: `coverharness convert`   ──► Phrase routing + multi-seed draws + SHA256 cache hits
Stage 4: `coverharness audit`     ──► 6 objective hard gates + single-phrase auto-heal & rollback
         `coverharness judge`     ──► Blind A/B/C Subagent handoff (or api_audio / noop)
Stage 5: `coverharness mix`       ──► Crossfade + LTAS match + hetero double-track + 48k/24-bit FLAC master
```

Or run the entire resumable pipeline with one command:

```bash
coverharness --profile profiles/profile_lite.toml run \
  --source "path/to/song.flac" \
  --character example_vocalist \
  --job-dir workspace/my_song
```

---

## Quick Start: Lite vs Pro

### Install

```bash
git clone https://github.com/Anon2Tokyo/CoverHarness.git
cd CoverHarness
pip install -e ".[dev]"
```

Verify all 7 registries and zero-side-effect plugin discovery:

```bash
coverharness list-plugins
```

### Option A: Lite Profile (Single Local 8 GB GPU, Zero Cloud / Zero API)

Uses `profiles/profile_lite.toml` (`local_4060` everywhere, `judge.mode = "noop"`, `seed_vc` belt fallback):

```bash
coverharness --profile profiles/profile_lite.toml run \
  --source "path/to/song.flac" \
  --character example_vocalist \
  --job-dir workspace/my_song \
  --lang zh
```

### Option B: Pro Profile (Local RTX 4060 + Colab L4/A100 + Subagent Blind Judge)

Uses `profiles/profile_pro.toml` (`colab_a100` training/separation, `colab_l4` multi-seed conversion, `local_4060` quick heal/mix, `subagent_handoff` blind judge):

```bash
# 1. Start (pauses cleanly with awaiting_subagent_handoff after packing blind clips)
coverharness --profile profiles/profile_pro.toml run \
  --source "path/to/song.flac" \
  --character example_vocalist \
  --job-dir workspace/my_song \
  --seeds 6

# 2. Independent multimodal Subagent listens to tracks and writes verdict.json
# 3. Re-run the exact same command to commit verdicts and master 48k/24-bit FLAC
coverharness --profile profiles/profile_pro.toml run \
  --job-dir workspace/my_song
```

### Legacy Recipe Workflow (Still Supported)

Existing `recipe.json` workflows remain compatible:

```bash
coverharness prep --source "path/to/song.flac" --job-dir workspace/my_song
coverharness analyze --job-dir workspace/my_song --character example_vocalist
coverharness init-recipe --character example_vocalist --engine rvc_applio --job-dir workspace/my_song
coverharness convert --job-dir workspace/my_song --recipe workspace/my_song/recipe.json
coverharness mix --job-dir workspace/my_song --recipe workspace/my_song/recipe.json
```

---

## Global Configuration Flags

- `--config PATH`: Explicit path to `coverharness.toml`
- `--profile PATH`: Explicit path to `profiles/profile_lite.toml` or `profiles/profile_pro.toml`

Configuration is applied **only when a subcommand executes** — importing `coverharness` or invoking `--help` creates no directories, loads no heavy ML libraries, and leaves `os.environ` untouched.

---

## Extending with Plugins

See [docs/plugin_development.md](docs/plugin_development.md) for the 7 ABC contracts and `importlib.metadata` `entry_points` registration guide.

---

## Running Tests

CPU-only unit tests (no GPU, weights, or API keys required):

```bash
pytest -q
```

---

## Disclaimer

CoverHarness is an open-source audio orchestration, acoustic analysis, and DSP framework. It **does not** distribute any pretrained voice models, character weights, or copyrighted audio/video assets. Users are solely responsible for ensuring they have the legal rights and authorization for any source tracks and voice models used with this software.

## License

[MIT](LICENSE)
