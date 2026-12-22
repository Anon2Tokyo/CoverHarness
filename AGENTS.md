# AGENTS.md — CoverHarness v2.0 Engineering Guidelines

This repository implements **CoverHarness v2.0**, an Agent-Native, pluggable AI voice cover pipeline orchestrated as a resumable phrase-level state machine around `workspace/<job_id>/manifest.json` (`SongManifest`), with **7 plugin registries**, **6 objective hard gates**, **anti-cheat blind Subagent handoff**, and hybrid Local + Colab/SSH GPU execution.

## Core Design Invariants

1. **Zero Import Side Effects & Layered Configuration**:
   - All paths, binaries, backends, runtime profiles, judge modes, and training settings resolve through `coverharness/schema/config.py` (`CoverHarnessConfig`: defaults < `--profile` < `--config` / `coverharness.toml` < `COVERHARNESS_*` env vars).
   - Never hardcode machine-specific drive paths (such as `C:\`, `E:\`, `F:\`, or `/Users/...`).
   - Never create directories, modify `os.environ`, probe GPUs, or import heavy ML/DSP libraries (`torch`, `librosa`, `pedalboard`, `soxr`, `parselmouth`, `transformers`, `google.genai`) at module import time. Apply runtime env only when a CLI subcommand executes.
2. **Phrase-Level State Machine (`manifest.json`) & Idempotent Caching**:
   - All v2.0 stages (`prep` → `guide` → `convert` → `audit` → `judge` → `mix`) read and write `SongManifest` atomically.
   - Use `ContentAddressableCache` (SHA256) in `core/cache.py` for 0-second hits on identical phrase conversions, and `AttemptLedgerManager` in `core/guardrails.py` for bounded single-phrase auto-healing (max 3 rounds, auto-rollback on consecutive degradation).
   - **Japanese (`ja`) Language Redline**: Never route Japanese phrases through SoulX-Singer (hard-skipped in Stage 2 `guide` to prevent foreign accent drift).
3. **6 Objective Hard Gates Only (Poison Metrics Demoted)**:
   - Only hard defects may block `passed: true`: `separation_auditor`, `pitch_f0_auditor`, `speaker_similarity_auditor` (`ERes2NetV2-192` primary with automatic `CAMPPlus` fallback), `vocal_roughness_auditor`, `vocal_artifact_auditor`, and `mix_reference_auditor` (plus `post_dsp_speaker_similarity_auditor` for DSP timbre drift).
   - Perceptual proxy metrics (`audiobox_mix_auditor`, `singmos_auditor`, `utmos22_auditor`) are demoted to info-only logging in `auditors/legacy_info_only.py` and **must never** gate delivery or trigger retries.
4. **Anti-Cheat Blind Judge Handshake**:
   - `subagent_handoff` packs only hard-gate-passing takes into metadata-stripped `track_A/B/C` clips inside `blind_handoff/<phrase_id>/`, writes the answer key outside `blind_dir` (`blind_keys/<phrase_id>_blind_key.json`), emits `handoff_request.json` without `take_id`/`engine`/`seed`/`key_path`, and pauses cleanly with `status: "awaiting_subagent_handoff"`.
   - Never leak recipe parameters, engine names, seeds, scores, or answer keys into the blind Subagent's context.
5. **Audio Bus & FFmpeg 4.x Compatibility Rules**:
   - Internal processing bus is **44.1 kHz float32**; final v2.0 master exports **48 kHz / 24-bit FLAC** (unless `--no-48k24` is specified).
   - Never use `amix=normalize=0`; compensate mix gain explicitly with `,volume=N`.
   - Always insert `aformat=sample_fmts=dbl:channel_layouts=stereo` between `acrossover` (`dblp`) and `sidechaincompress` (`dbl`), and cast back to `fltp` before `amix`.
   - Never rely on FFmpeg's `rubberband` filter; use `pedalboard.PitchShift` / `signalsmith` for instrumental key transposition.
   - FFmpeg `acompressor` `makeup` only accepts `>= 0 dB`; use `vocal_eq_dynamics.output_gain_db` for negative gain trims.
6. **Pure-CPU Unit Tests & Repository Hygiene**:
   - All tests under `tests/` must pass on pure CPU (`pytest -q`) without GPUs, model weights, network access, or API keys (inject mock callables such as `_train_fn`, `_eval_fn`, `_api_fn`, `_plugin_loader`).
   - Never commit audio files, model weights (`.pth`, `.index`, `.bin`, `.onnx`), `workspace/`, `output/`, `cache/`, or private character assets.

## Architecture & 7 Plugin Registries

```text
src/coverharness/
├── cli.py                 # v2.0 CLI: run / train / prep / guide / convert / audit / judge / mix / list-plugins
│                          # + legacy compat: analyze / init-recipe / profile-character / extract-refs / blind-pack
├── interfaces.py          # JobContext and 7 plugin ABCs
├── registry.py            # PluginRegistry + importlib.metadata entry_points auto-discovery
├── schema/                # Pydantic v2 models: config.py, manifest.py, character.py, recipe.py
├── core/                  # orchestrator.py, cache.py, guardrails.py, trainer.py (Stage 0)
├── runtime/               # RUNTIME_BACKENDS: local_4060, colab_l4, colab_a100, colab_worker, ssh_remote
├── separators/            # SEPARATORS: roformer_4stem
├── analyzers/             # ANALYZERS: acoustic_profiler, lyric_aligner (Qwen3 + Silero VAD/RMS fallback)
├── converters/            # CONVERTERS: rvc_applio (alias rvc_v2), yingmusic_svc, seed_vc,
│                          #             phrase_router, hybrid_router + stitch.py, seedvc_bridge.py
├── dsp/                   # DSP_NODES: source_vocal_preprocess, source_soft_gate, breath_controller,
│                          #            vocal_rider, tube_warmth, unvoiced_consonant_clarity,
│                          #            dynamic_resonance_tamer, dynamic_deesser, vocal_eq_dynamics,
│                          #            parallel_vocal_crush, vocal_stereo_doubler, hetero_double_track,
│                          #            stereo_delay_send, studio_reverb_send, vst3_plugin_chain,
│                          #            inst_pitch_shift, section_vi_matcher, sidechain_mix,
│                          #            spectral_unmask_mix, spectral_pocket_mix, two_pass_loudnorm
├── auditors/              # AUDITORS: separation_auditor, pitch_f0_auditor, speaker_similarity_auditor,
│                          #           vocal_roughness_auditor, vocal_artifact_auditor,
│                          #           mix_reference_auditor, post_dsp_speaker_similarity_auditor
│                          #           + legacy_info_only.py (audiobox_mix / singmos / utmos22)
├── judges/                # JUDGES: subagent_handoff, api_audio, noop + blind_packer.py
└── utils/                 # audio.py, f0.py
```

### Adding a New Plugin (Zero Core Edits)

1. Subclass the matching ABC in `src/coverharness/interfaces.py` (`RuntimeBackend`, `SeparatorPlugin`, `AnalyzerPlugin`, `ConverterPlugin`, `DspNodePlugin`, `AuditorPlugin`, or `JudgePlugin`).
2. Either register internally via `@<REGISTRY>.register("my_plugin")` and import in that subpackage's `__init__.py`, **or** expose externally via `[project.entry-points."coverharness.<group>"]` in `pyproject.toml`.
3. Keep all heavy dependencies lazy-imported inside methods and add pure-CPU unit tests.
4. Run `coverharness list-plugins` to confirm registration. See [docs/plugin_development.md](docs/plugin_development.md) for full contracts.

For the complete Agent orchestration SOP (v2.0 state machine, Subagent blind handoff, and legacy `recipe.json` tuning), see [skills/coverharness/SKILL.md](skills/coverharness/SKILL.md).
