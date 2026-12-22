---
name: coverharness
description: Orchestrate the CoverHarness v2.0 AI voice cover pipeline (`coverharness` CLI) — a resumable phrase-level state machine (`manifest.json`) with 7 plugin registries, hybrid Local + Colab/SSH GPU offloading, Qwen3/VAD zero-crossing slicing, phrase-level multi-engine/multi-seed routing (`rvc_applio`, `yingmusic_svc`, `seed_vc`), 6 objective hard gates (`ERes2NetV2-192` / `CAMPPlus` fallback), anti-cheat blind Subagent handoff (`subagent_handoff`), 48kHz/24-bit FLAC mastering, plus legacy `recipe.json` surgical tuning.
---

# coverharness

Act as the studio producer and state-machine orchestrator for **CoverHarness v2.0** (`coverharness` CLI). Prefer the v2.0 resumable phrase-level pipeline (`manifest.json` + `coverharness run`) for end-to-end automated production, and use the legacy `recipe.json` workflow only when performing manual single-song DSP/parameter experiments.

---

## Mode A (Default): CoverHarness v2.0 Automated State Machine (`manifest.json`)

### 0. Select Profile & Inspect Plugins

- Run `coverharness list-plugins` to inspect available characters and all **7 plugin registries** (`runtime_backends`, `separators`, `analyzers`, `converters`, `dsp_nodes`, `auditors`, `judges`).
- Choose a runtime profile:
  - **Lite (Local 8 GB GPU, Zero Cloud / Zero API)**: `--profile profiles/profile_lite.toml` (`local_4060` everywhere, `judge.mode = "noop"`, `seed_vc` belt fallback).
  - **Pro (Local RTX 4060 + Colab A100/L4 + Blind Subagent)**: `--profile profiles/profile_pro.toml` (`colab_a100` train/sep, `colab_l4` multi-seed convert, `local_4060` quick heal/mix, `judge.mode = "subagent_handoff"`).

### 1. Stage 0 (Optional): Automated Character Training (`coverharness train`)

- Wash raw vocal stems (rejects short/silent/clipped/noisy takes, normalizes SR & RMS):
  `coverharness train --character <CHAR> --action wash --raw-dir "<RAW_STEMS_DIR>"`
- Train clean/belt models or evaluate candidate epochs (`150/200/250/300`) via `colab_a100` / `local_4060`:
  - `clean`: `refinegan_klm50_44k` with automatic fallback to `hifigan_klm49_48k` on NaN / loss explosion.
  - `belt`: high-energy subset fine-tuning on `yingmusic_svc` (auto-falls back to `seed_vc` dual-ref when high-energy samples are insufficient).
  - `select-epoch`: ranks candidate checkpoints using `score_audit_card`.

### 2. One-Command Resumable Run (`Stage 1 → Stage 5`)

```bash
coverharness --profile profiles/profile_pro.toml run \
  --source "<URL_OR_LOCAL_AUDIO>" \
  --character <CHAR> \
  --job-dir workspace/<JOB_ID> \
  --lang <zh|ja|en|mixed> \
  --song-style <contrast|rock_high_energy> \
  --seeds 6
```

Or invoke stages individually against `--manifest workspace/<JOB_ID>/manifest.json`:

1. **Stage 1 (`prep`)**: `roformer_4stem` 4-stem separation + `lyric_aligner` (Qwen3 forced alignment with automatic Silero VAD / RMS breath-valley & zero-crossing fallback) + `acoustic_profiler` → writes `manifest.json`.
   - Optional flags: `--dereverb-echo` (tempo-synced vocal echo), `--debleed-inst` (if `inst_vocal_bleed_corr > 0.16`), `--extract-aspiration`, `--lyrics-file <PATH>`.
2. **Stage 2 (`guide`)**: 44.1 kHz float32 pass-through preprocessing (`source_vocal_preprocess`: 80 Hz zero-phase HPF + optional Parselmouth formant compensation + 6 kHz+ consonant envelope).
   - **Hard Language Redline**: Japanese (`--lang ja`) **always hard-skips SoulX-Singer** to prevent foreign accent drift.
3. **Stage 3 (`convert`)**: `phrase_router` routes phrases by language & vocal energy (`contrast`: verse `rvc_applio` / chorus `yingmusic_svc` or `seed_vc`; `rock_high_energy` Japanese: dual-engine competition), draws multiple seeds, and skips identical inputs in 0 s via SHA256 `ContentAddressableCache`.
4. **Stage 4a (`audit`)**: Enforces **6 objective hard gates** + `AttemptLedgerManager` single-phrase auto-healing (max 3 rounds, automatic rollback on consecutive degradation):
   - `separation_auditor` (bandwidth, clipping, instrumental bleed, misrouted lead in harmony)
   - `pitch_f0_auditor` (cent RMSE, off-pitch ratio, octave-jump / crack span detection)
   - `speaker_similarity_auditor` (**ERes2NetV2-192** primary, automatic **CAMPPlus** fallback)
   - `vocal_roughness_auditor` (1–5 kHz vocoder flatness ratio)
   - `vocal_artifact_auditor` (2.5–6.5 kHz harshness, silence tail leakage, dynamic range)
   - `mix_reference_auditor` (LUFS, True Peak, LRA, PSR, stereo phase correlation, V/I contrast, original harmony leak) + `post_dsp_speaker_similarity_auditor` (`dsp_timbre_drift`).
   - **Anti-Goodhart Rule**: `audiobox_mix_auditor`, `singmos_auditor`, and `utmos22_auditor` live in `auditors/legacy_info_only.py`. They log informational metrics only and **must never** block `passed` or drive parameter tuning.
5. **Stage 4b (`judge` — Anti-Cheat Blind Subagent Handshake)**:
   - When `judge.mode = "subagent_handoff"`, `coverharness run` (or `coverharness judge --action pack`) packs only hard-gate-passing takes into `workspace/<JOB_ID>/blind_handoff/<phrase_id>/track_A/B/C.mp3`, stores the answer key outside the blind directory (`blind_keys/<phrase_id>_blind_key.json`), writes a sanitized `handoff_request.json`, and pauses cleanly with `status: "awaiting_subagent_handoff"`.
   - **Orchestrator Action on Pause**:
     1. Spawn a **fresh zero-context multimodal Subagent** and pass **ONLY** `handoff_request.json` and the `track_*.mp3` paths inside `blind_handoff/<phrase_id>/`.
     2. **NEVER** pass `manifest.json`, `recipe.json`, engine names, seeds, audit scores, or `blind_keys/` to the blind Subagent.
     3. The Subagent listens for chest/head transition smoothness, emotional tension, and phrasing naturalness, then writes UTF-8 JSON to `verdict_path` (`selected_label`, optional `double_track_label`, `rankings`).
     4. Resume by re-running the exact same `coverharness --profile ... run --job-dir workspace/<JOB_ID>` command (or `coverharness judge --job-dir workspace/<JOB_ID> --action commit` followed by `coverharness mix --manifest workspace/<JOB_ID>/manifest.json`).
   - Alternative modes: `--judge-mode api_audio` (headless CI/CLI via `google.genai`) or `--judge-mode noop` (offline deterministic top-take selection via `score_audit_card`).
6. **Stage 5 (`mix`)**: Phrase cosine crossfade + cross-engine LTAS spectral matching + optional chorus `hetero_double_track` (Top-1 center + Top-2 stereo micro-double) + vocal/mix DSP chain (including optional `vst3_plugin_chain` and 28-band ERB M/S `spectral_unmask_mix`) + two-pass linear loudness mastering → **48 kHz / 24-bit FLAC** master + `mix_reference_auditor` gate.

---

## Mode B (Legacy Compatibility): Explicit `recipe.json` Surgical Tuning

When working with the legacy `recipe.json` pipeline (`prep` → `analyze` → `init-recipe` → `convert --recipe` → `mix --recipe` → `blind-pack`), follow these acoustic guardrails *(engine parameter tables in `references/applio-rvc-params.md` and `references/seed-vc-params.md`)*:

- **Read `song_profile.json` first**: check `pitch_profile` (`octave_relief_options` for cross-gender `|recommended_vocal_pitch| >= 5`, keeping `inst_pitch` in `[-2, +2]` when possible), `masking_profile.hotspot_bands`, `effort_profile` / `phrase_routing_map`, `sibilance_breath_profile`, `reverb_profile`, and `harmony_profile`.
- **Conversion redlines**:
  - Keep `pre_gate_enabled: false`; never post-pitch-shift RVC output vocals.
  - On `seed_vc`, keep sustained high-note `cfg_rate` restrained at `0.62–0.68` (never `>= 0.75` on sustained ballads) and `rms_mix_rate` at `0.18–0.32`; enable Anchored Style SLERP (`style_blend_alpha: 0.40–0.55`) and Voiced-Island F0 filter (`f0_smooth_cutoff_hz: 10.0`).
  - Use `convert.span_overrides` to patch localized bad spans reported by `pitch_f0_auditor` / `vocal_roughness_auditor` instead of altering whole sections.
- **Harmony & Zero-Original-Leak redline**:
  - When `harmony_profile.convert_harmony_safe: false` and `original_harmony_leak_risk == "high"` (prominent backing `>= -6 dB` or cross-register shift `>= 4.5 st`), **never** use `mix.harmony.source: "original"`. Set `source: "none"` and optionally add `vocal_stereo_doubler` (ADT) on chorus spans so 100% of chorus width comes from the target character.
- **Vocal DSP & Mix Bus guardrails**:
  - `dynamic_resonance_tamer` (`2.0–6.2 kHz`, `max_reduction_db: -3.5`) + `dynamic_deesser` (`threshold_mode: "hybrid"`, `center_hz: "auto"`).
  - If enabling `parallel_vocal_crush`, keep `lp_hz <= 1800 Hz` (strictly chest-only; avoid stacking `2k–4.5kHz` glare).
  - For key-shifted covers (`inst_pitch != 0`), set `mix.balance.preserve_drums: true` to keep drums unshifted.
  - Prefer `sidechain_mode: "multiband_ms"` (`spectral_unmask_mix`) and `master.mode: "linear_true_peak"` (`-14.0 LUFS`, `-1.0 dBTP`).
- **Legacy blind gate**: `coverharness blind-pack --job-dir "<JOB_DIR>" --candidate "<NEW_AUDIO>" [--baseline "<OLD_AUDIO>"]` bundles anonymized `orig_*`, `char_ref_*`, and `candidate_*` / `track_A/B_*` clips for zero-context Subagent review.
