# AGENTS.md — CoverHarness Engineering Guidelines

This repository implements **CoverHarness**, an Agent-Native, pluggable AI voice cover harness driven by explicit `song_profile.json` diagnostics, declarative `recipe.json` parameter files, and automated vocal/mix quality gates.

## Core Design Invariants

1. **Zero Black-Box Presets**: All conversion and DSP parameters must be explicitly authored in `recipe.json` after reading `song_profile.json` and `models/<character>/metadata.json`. Never re-introduce hidden genre/language hardcoded branches inside core stages.
2. **Never Skip Quality Gates**:
   - After `coverharness convert`, inspect `vocal_audit.json` (3-way check: `vocal_artifact_auditor`, `vocal_roughness_auditor`, `speaker_similarity_auditor`).
   - After `coverharness mix`, inspect `mix_audit.json`. Deliver only when `passed: true`. If `sparse_to_dense_contrast_delta_db` exceeds threshold, adjust `recipe.json` (e.g. `mix.section_overrides.sparse.vocal_eq_dynamics.output_gain_db`) and re-run `mix` (~30–40s, no re-conversion needed).
3. **Configuration via `coverharness.toml` & Env Vars**: Never hardcode machine-specific drive paths (such as `C:\`, `E:\`, `F:\`, or `/Users/...`). All external engine paths (`applio_dir`, `seed_vc_dir`, `campplus_ckpt`, `ffmpeg`) resolve through `coverharness/env.py`.
4. **FFmpeg 4.x Compatibility Rules**:
   - Never use `amix=normalize=0`; compensate mix gain explicitly with `,volume=N`.
   - Always insert `aformat=sample_fmts=dbl:channel_layouts=stereo` between `acrossover` (`dblp`) and `sidechaincompress` (`dbl`), and cast back to `fltp` before `amix`.
   - Never rely on FFmpeg's `rubberband` filter; use `pedalboard.PitchShift` for instrumental key transposition.
   - FFmpeg `acompressor` `makeup` only accepts `>= 0 dB`; use `vocal_eq_dynamics.output_gain_db` for negative gain trims.
5. **Repository Hygiene**: Never commit audio files, model weights (`.pth`, `.index`, `.bin`, `.onnx`), `workspace/`, `output/`, `cache/`, or private character assets.

## Architecture & 5 Plugin Registries

```text
src/coverharness/
├── env.py               # coverharness.toml + COVERHARNESS_* env loader, cache isolation, FFmpeg lookup
├── registry.py          # PluginRegistry: SEPARATORS / ANALYZERS / CONVERTERS / DSP_NODES / AUDITORS
├── interfaces.py        # JobContext and 5 plugin ABCs
├── recipe.py            # Declarative recipe schema, strict validation, and template generator
├── character.py         # Character acoustic profile, RVC weights, and multi-emotion ref resolver
├── cli.py               # Staged CLI: list-plugins / prep / analyze / init-recipe / convert / mix
├── separators/          # roformer_4stem
├── analyzers/           # acoustic_profiler
├── converters/          # rvc_v2, seed_vc, hybrid_router
├── dsp/                 # source_soft_gate, vocal_rider, tube_warmth, vocal_eq_dynamics,
│                        # studio_reverb_send, stereo_delay_send, inst_pitch_shift,
│                        # sidechain_mix, two_pass_loudnorm
└── auditors/            # vocal_artifact_auditor, vocal_roughness_auditor,
                         # speaker_similarity_auditor, mix_reference_auditor
```

### Adding a New Plugin (Zero Core Edits)

1. Create a module in the target subpackage and subclass the matching ABC in `interfaces.py`.
2. Decorate the class with `@CONVERTERS.register("my_engine")` (or `@DSP_NODES`, `@AUDITORS`, `@SEPARATORS`, `@ANALYZERS`).
3. Import the class in that subpackage's `__init__.py`.
4. Run `coverharness list-plugins` to confirm registration, then reference it directly in `recipe.json`.

For the full Agent orchestration & parameter-tuning SOP, see `skills/coverharness/SKILL.md`.
