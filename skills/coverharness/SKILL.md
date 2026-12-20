---
name: coverharness
description: Orchestrate the pluggable CoverHarness V3.1 AI voice cover pipeline (`coverharness` CLI) with panoptic acoustic-musicological profiling, F0×H1-H2 phrase ref routing, character ref extraction/profiling, declarative recipes, section & timestamp-span overrides, drum-preserving transposition, parallel vocal compression, and engine-aware MixCritic self-healing quality gates.
---

# coverharness

Act as the studio producer and parameter orchestrator for **CoverHarness V3.1** (`coverharness` CLI). Never rely on blind defaults: always inspect `song_profile.json` (which merges `source_quality`, `separation_audit`, V3.1 panoptic acoustic/musicological profiles, `phrase_routing_map`, `octave_relief_options`, `harmony_profile.convert_harmony_safe`, and `character_vs_song_delta`) and `models/<character>/metadata.json` first, author an explicit song-adapted `recipe.json`, and iterate using structured engine-aware `repair_hints` until every vocal and master quality gate reports `passed: true`.

## Step-by-Step Orchestration Protocol

### 1. Character Profiling, Prep & Panoptic Acoustic Analysis

- **One-time character multi-ref extraction & acoustic profiling**:
  - Auto-extract 5 adaptive studio refs (`soft / mid / default / belt / high`) across the character's own `F0 × H1-H2` quadrants from clean vocal stems and auto-profile:
    `coverharness extract-refs --character <CHAR> --input-dir "<VOCAL_STEMS_DIR>"`
  - Or profile existing refs into `metadata.json["acoustic_profile"]` (non-destructive to hand-tuned `vocal_range`):
    `coverharness profile-character --character <CHAR>`
- **Separate stems & auto-run `separation_auditor`** (`separation_audit.json`, 32-bit float):
  `coverharness prep --source "<URL_OR_LOCAL_AUDIO>" [--dereverb-echo] [--debleed-inst] [--extract-aspiration]`
  - Use `--dereverb-echo` when the original song has prominent tempo-synced vocal delay/echo.
  - Use `--debleed-inst` if `separation_audit.json` reports `inst_vocal_bleed_corr > 0.16`.
  - Use `--extract-aspiration` if you want to strip breaths before VC and re-blend natural original breaths in `breath_controller`.
- **Run V3 Panoptic Analysis**:
  `coverharness analyze --job-dir "<JOB_DIR>" --character <CHAR>`
- Read `<JOB_DIR>/song_profile.json` in full before writing `recipe.json`. Key V3 context blocks:
  - `pitch_profile` + `section_pitch_profiles` + `key_profile`: per-section P10/P50/P90, vibrato rate/extent, low-register drop percentage, `octave_relief_options` (cross-gender near-zero instrumental shift options), musical key/scale.
  - `masking_profile`: 5 critical-band Vocal-vs-Instrumental Mid conflict scores (`warmth_150_350`, `mud_350_600`, `nasal_600_1500`, `presence_1500_3500`, `brilliance_3500_6000`), `hotspot_bands`, and `recommended_max_duck_db`.
  - `effort_profile` + `phrase_routing_map`: overall & per-section (`sparse`/`dense`) `spectral_tilt_db_per_oct`, `h1_h2_db`, `hnr_db`, `formant_centroid_hz`, `effort_label`, plus phrase-level dual-axis (`projected F0 × H1-H2`) recommended `ref_key` buckets.
  - `sibilance_breath_profile`: full-track exact `sibilance_peak_hz`, `sibilance_crest_db`, and `breath_frame_pct` / `breath_to_vocal_db`.
  - `tempo_profile`, `stereo_profile`, `reverb_profile` (`estimated_rt60_sec`, `recommended_ir_preset`), `harmony_profile` (including `polyphony_score` and `convert_harmony_safe`).
  - `reference_master_profile`: original track's ITU-R BS.1770-4 `integrated_lufs`, `lra_lu`, `true_peak_dbtp`, `psr_db`, `phase_corr_full`, `phase_corr_low_150hz`, `ltas_tilt_db`.
  - `character_vs_song_delta`: `formant_centroid_delta_hz`, `spectral_tilt_delta_db_per_oct`, and `recommended_ref_by_section`.

### 2. Author Song-Adaptive `<JOB_DIR>/recipe.json`

- **Pitch & Key (Cross-Gender Octave Relief + 3-Tier Wide-Range Priority)**:
  - **Cross-gender / large shift (`|recommended_vocal_pitch| >= 5` or `|recommended_inst_pitch| >= 3`)**: inspect `pitch_profile.octave_relief_options` first! Prefer a safe option with `inst_pitch` in `[-2, +2]` (ideally `0`, keeping acoustic instruments like piano/strings/guzheng lossless) and `vocal_pitch = inst_pitch ± 12`.
  - **Tier 1 (Physical range first)**: Start from `pitch_profile.recommended_vocal_pitch`. If `below_comfort_min_pct > 15%` and `max_safe_vocal_pitch > recommended_vocal_pitch`, **prefer raising global `pitch` + `inst_pitch` natively to `low_register_relief_pitch`**.
  - **Tier 2 (Pinched wide-range fallback)**: When `wide_range_pinched: true`, apply `section_overrides.sparse` with `f0_method: "crepe"`, low `index_rate` (`0.15–0.25`), and `protect: 0.50`.
  - **Tier 3 (Beyond RVC physical limit)**: Route sparse low verses (or the full track) to `seed_vc` (guided by `phrase_routing_map` and `character_vs_song_delta.recommended_ref_by_section`).
- **Engine Selection, Dual-Axis Auto Ref Routing & Surgical `span_overrides` (`convert`)** *(see `references/applio-rvc-params.md` and `references/seed-vc-params.md`)*:
  - Keep `pre_gate_enabled: false` (default). Never post-pitch-shift RVC output vocals.
  - `rvc_v2` supports `f0_method` (`rmvpe`/`crepe`/`swiftf0`/`fcpe`), `formant_shifting`, `hop_length`, and `split_audio`.
  - `seed_vc` enforces 44.1 kHz SVC (`f0_condition=True`, `auto_f0_adjust=False`); when the character has multi-ref acoustic profiling (`soft / mid / belt / high`), set `"auto_ref_routing": true` (and optional `ref_overrides` per ref key) so phrases automatically match on both `projected F0` and glottal closure `H1-H2` (high belting -> `belt/high`, high breathy falsetto -> `soft`, zero genre hardcoding). Raise `rms_mix_rate` (`0.35–0.50`) when `separation_audit.inst_vocal_bleed_corr < 0.08` to preserve original dynamic power.
  - **Harmony Conversion Safety**: only set `convert.convert_harmony: true` when `harmony_profile.convert_harmony_safe: true` (monophonic clean backing). When `convert_harmony_safe: false` (polyphonic chords/choir), keep `convert_harmony: false` and use shifted original harmony widened to the sides.
  - **`convert.span_overrides`**: When `pitch_f0_auditor` or `vocal_roughness_auditor` reports localized bad spans (`[start_sec, end_sec]`), patch ONLY those exact spans (`[{"start_sec": 42.5, "end_sec": 45.2, "engine": "seed_vc", "params": {...}, "crossfade_ms": 100}]`) instead of altering the entire verse/chorus.
- **Vocal DSP Chain (`mix.vocal_chain` + `mix.section_overrides` + `mix.span_overrides`)**:
  - **`source_soft_gate`**: silence cleanup (`open_threshold=0.007-0.008`, `close_threshold=0.0035-0.004`, `pre_hold_ms=40`, `post_hold_ms=150`, `fade_ms=35`).
  - **`breath_controller`** *(optional, before compression)*: when `sibilance_breath_profile.breath_to_vocal_db > -22 dB`, softly attenuate unvoiced breaths by `-12` to `-18 dB` (preserving natural human breathing instead of hard-gating), or re-blend `aspiration.wav` via `aspiration_reblend_db`.
  - **`vocal_rider`**: disable when `structure.inst_dynamic_contrast_db >= 10 dB`.
  - **`tube_warmth`**: 2×/4× oversampled (`oversample: 2`, default) even-order harmonic warmth (`drive: 1.5-1.7`, `bias: 0.06-0.08`, `mix: 0.15-0.22`, `lp_hz: 7500-8000` on dense sections).
  - **`dynamic_deesser`**: set `center_hz: "auto"` (or pin from `sibilance_breath_profile.sibilance_peak_hz`), `max_reduction_db: -4.0`, and set `vocal_eq_dynamics.deesser_intensity: 0.0`.
  - **`vocal_eq_dynamics` (N-Band Parametric EQ + Controllable Serial Comp)**:
    - Use `mud_hz/mud_db` (`350–500 Hz`, `-1.5 to -3.0 dB` if `mud_350_600` is in `masking_profile.hotspot_bands`), `nasal_hz/nasal_db` (`900–1300 Hz`, `-1.0 to -2.0 dB` if nasal), `warm_db`, `presence_db`, `air_db`, arbitrary `extra_bands`, explicit `comp1_attack_ms/release_ms`, `comp2_attack_ms/release_ms`, and `output_gain_db`.
  - **`parallel_vocal_crush`** *(optional, default `enabled: false`)*: zero-phase `180–4500 Hz` 1176-style parallel compression + oversampled even-harmonic warmth. Enable ONLY on dense rock/power-ballad choruses (or high-note `mix.span_overrides`, `mix: 0.12–0.22`) to add chest thickness and intensity; leave disabled on airy/delicate acoustic or traditional-instrument ballads.
  - **`stereo_delay_send`**: supports `mode: "mono" | "dual" | "pingpong"` with BPM tokens (`delay_left_ms: "auto_bpm_1_8"`, `delay_right_ms: "auto_bpm_1_8d"`) and `duck_enabled: true`.
  - **`studio_reverb_send`**: prefer `engine: "convolution"` (`ir_preset` from `reverb_profile.recommended_ir_preset`, `rt60_sec` from `estimated_rt60_sec`, `pre_delay_ms: "auto_bpm_1_32"`, `wet_mid_cut_db: 2.0`, `duck_enabled: true`, optional `preserve_tail_sec: 1.5` when track ends abruptly on a sung note).
  - **`mix.span_overrides`**: surgical per-phrase DSP tweaks (`[{"start_sec": 82.0, "end_sec": 86.5, "crossfade_ms": 300, "nodes": {"vocal_eq_dynamics": {"presence_db": -2.0}}}]`).
- **Harmony, Drum-Preserving Transposition, Mix Bus & Mastering**:
  - **`mix.harmony`**: explicitly control `source` (`"converted"` / `"original"` / `"none"` / `"auto"`), `gain_db`, `hp_hz` (`150–180`), `lp_hz` (`9000–11000`), `mid_scale` (`0.75–0.85`), `side_scale` (`1.20–1.35`), and `pitch_shift_with_inst: true`.
  - **Drum-Preserving Key Shift**: when `convert.inst_pitch != 0`, set `mix.balance.preserve_drums: true` (separates & caches drums so only harmonic instruments transpose, keeping drum punch intact; optional `inst_pitch_backend: "signalsmith"`).
  - **Mix Bus**: prefer `sidechain_mode: "multiband_ms"` with `max_duck_db` guided by `masking_profile.recommended_max_duck_db`; enable `vi_match_enabled: true` on wide-dynamic songs (using `vi_brightness_offset_db` from `character_vs_song_delta`).
  - **Master**: `mode: "linear_true_peak"`, `glue_comp_enabled: true`, `target_lufs: -14.0`, `target_tp: -1.0`.

### 3. Stage 2–4: Convert, Mix & `MixCritic` Self-Healing Loop

- Run `coverharness convert --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"` and inspect `vocal_audit.json` (4 core auditors + optional `singmos_auditor`).
- Run `coverharness mix --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"` and inspect `mix_audit.json` (`mix_reference_auditor` checking LUFS, True Peak, LRA, **PSR ≥ 6.5 dB**, **full & <150Hz stereo phase correlation**, **post-carve masking**, **post-DSP sibilance**, V/I balance, reverb W/D, LTAS tilt + optional `audiobox_mix_auditor`).
- **Follow top-level `repair_hints[]`**: every failed check emits structured `{param_path, action, suggested_delta, bounds, reason, spans}`. Apply the bounded parameter deltas or `span_overrides` directly, then re-run `mix` (~30–40s) or `convert` (only if vocal-stage issues require patching) until `passed: true`.
- Standalone audit anytime: `coverharness audit --job-dir "<JOB_DIR>" --stage <prep|convert|mix|all> [--recipe "<JOB_DIR>/recipe.json"]`.
