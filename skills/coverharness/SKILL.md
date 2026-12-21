---
name: coverharness
description: Orchestrate the pluggable CoverHarness V4.0 AI voice cover pipeline (`coverharness` CLI) with panoptic acoustic-musicological profiling, F0×H1-H2 phrase ref routing, Seed-VC scientific bridge (Anchored Style SLERP & voiced-island physiological F0 filter), Soothe2-style resonance taming, unvoiced consonant clarity, level-independent de-essing, ERB 28-band M/S spectral unmasking, objective quality gates, and zero-cost blind Subagent audio critique.
---

# coverharness

Act as the studio producer and parameter orchestrator for **CoverHarness V4.0** (`coverharness` CLI). Never rely on blind defaults or proxy metrics alone: always inspect `song_profile.json` and `models/<character>/metadata.json` first, author a restrained song-adapted `recipe.json`, pass objective vocal/mix gates, and complete a **strictly blind zero-context Subagent listening audit** (`coverharness blind-pack` + `blind-audio-critic`) before final delivery.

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
  - `seed_vc` enforces 44.1 kHz SVC (`f0_condition=True`, `auto_f0_adjust=False`) via the self-hosted scientific bridge (`use_scientific_bridge: true`):
    - **Anchored Style SLERP (`style_blend_alpha: 0.40–0.55`)**: decouples global speaker timbre (`style2`, blended toward the spherical centroid of all clean character refs) from per-bucket `mel2/prompt_condition` vocal effort — preserving full soft-to-belt dynamic contrast while eliminating "persona switching" timbre jumps across phrases.
    - **Voiced-Island Physiological F0 Filter (`f0_smooth_cutoff_hz: 10.0`, `f0_glitch_semitones: 1.5`)**: strips >11 Hz RMVPE micro-jitter and isolated subharmonic spikes strictly inside continuous voiced islands while keeping 4.5–7.5 Hz human vibrato >95% intact (zero unvoiced smearing). Use `overlap_frame_len: 32` and `crossfade_sec: 0.14` for seamless long-note continuity.
    - When the character has multi-ref acoustic profiling (`soft / mid / belt / high`), set `"auto_ref_routing": true` (with automatic section-boundary & `max_phrase_sec=16s` energy-valley phrase splitting + sparse-section damping), or provide explicit `custom_ref_spans` (`[{"start_sec": ..., "end_sec": ..., "ref_key": "soft|default|belt"}]`) with optional `ref_overrides` per ref key for surgical multi-bucket single-load routing.
    - **Anti-Goodhart `cfg_rate` & `rms_mix_rate` Redlines**: Keep sustained/high-note `cfg_rate` restrained at **`0.62–0.68`** (never push `>= 0.75` on sustained high ballads — it inflates CAM++ while causing thin, metallic/plastic artifacts!). Keep `rms_mix_rate` moderate (`0.18–0.32`) unless separation is ultra-clean and breath tails remain quiet.
  - **Harmony Conversion Safety & Zero-Original-Leak Redline**:
    - Only set `convert.convert_harmony: true` (`mix.harmony.source: "converted"`) when `harmony_profile.convert_harmony_safe: true` (monophonic clean backing).
    - When `convert_harmony_safe: false` (polyphonic chords/choir/unison stacking), **check `harmony_profile.original_harmony_leak_risk` (`harmony_peak_window_to_vocal_db` & `cross_register_semitones`)**:
      - If **`original_harmony_leak_risk == "high"`** (prominent backing `>= -6 dB` relative to lead OR cross-gender/cross-register `>= 4.5 st` shift), **NEVER use `mix.harmony.source: "original"`** (it creates jarring original-singer ghosting!). Set `mix.harmony.source: "none"` and optionally enable `vocal_stereo_doubler` on chorus/climax via `mix.span_overrides` so 100% of the chorus width comes from the target character's own voice.
      - Only when same-register AND subtle ambient backing (`leak_risk == "low"`) may `source: "original"` be kept, strictly attenuated (`gain_db <= -8.0`, `mid_scale <= 0.65`).
  - **`convert.span_overrides`**: When `pitch_f0_auditor` or `vocal_roughness_auditor` reports localized bad spans (`[start_sec, end_sec]`), patch ONLY those exact spans (`[{"start_sec": 42.5, "end_sec": 45.2, "engine": "seed_vc", "params": {...}, "crossfade_ms": 100}]`) instead of altering the entire verse/chorus.
- **Vocal DSP Chain (`mix.vocal_chain` + `mix.section_overrides` + `mix.span_overrides`)**:
  - **`source_soft_gate`**: silence cleanup (`open_threshold=0.007-0.008`, `close_threshold=0.0035-0.004`, `pre_hold_ms=40`, `post_hold_ms=150`, `fade_ms=35`).
  - **`breath_controller`** *(optional, before compression)*: when `sibilance_breath_profile.breath_to_vocal_db > -22 dB`, softly attenuate unvoiced breaths by `-12` to `-18 dB` (preserving natural human breathing instead of hard-gating), or re-blend `aspiration.wav` via `aspiration_reblend_db`.
  - **`vocal_rider`**: disable when `structure.inst_dynamic_contrast_db >= 10 dB`.
  - **`tube_warmth`**: 2×/4× oversampled (`oversample: 2`, default) even-order harmonic warmth (`drive: 1.5-1.7`, `bias: 0.06-0.08`, `mix: 0.15-0.22`, `lp_hz: 7500-8000` on dense sections).
  - **`unvoiced_consonant_clarity`** *(optional, place BEFORE `dynamic_deesser`)*: restores 3.2–8.8 kHz articulation strictly inside non-periodic unvoiced consonant transients (zero voiced/vowel leakage) when fast high-pitch lyrics sound blurred (`max_boost_db: 3.0–3.5`, `reinject_mix: 0.14–0.18`).
  - **`dynamic_resonance_tamer`** *(Soothe2 / DyERS style, recommended enabled)*: zero-phase WOLA STFT time-smoothed peak detector taming narrowband coherent harshness spikes in `2.0–6.2 kHz` (`threshold_db: 4.5`, `depth: 0.50–0.60`, `max_reduction_db: -3.5`) without dulling airy sheen or rock grit.
  - **`dynamic_deesser`**: use `threshold_mode: "hybrid"` (level-independent sibilance-to-broadband ratio `relative_threshold_db: -11.5` + `noise_floor_db: -52.0`) so quiet breathy outro sibilants are tamed just as reliably as loud chorus belting; set `center_hz: "auto"` and `vocal_eq_dynamics.deesser_intensity: 0.0`.
  - **`vocal_eq_dynamics` (N-Band Parametric EQ + Controllable Serial Comp)**:
    - Use `mud_hz/mud_db` (`350–500 Hz`, `-1.5 to -3.0 dB` if `mud_350_600` is in `masking_profile.hotspot_bands`), `nasal_hz/nasal_db` (`900–1300 Hz`, `-1.0 to -2.0 dB` if nasal), `warm_db`, `presence_db`, `air_db`, arbitrary `extra_bands`, explicit `comp1_attack_ms/release_ms`, `comp2_attack_ms/release_ms`, and `output_gain_db`.
  - **`parallel_vocal_crush`** *(optional, default `enabled: false`)*: zero-phase **`180–1600 Hz` chest-only** 1176-style parallel compression + mild oversampled warmth (`drive: 1.25`, `mix: 0.12`). **NEVER raise `lp_hz` above `1800 Hz` or stack high `drive` with `tube_warmth` and positive `presence_db` on AI vocals** — `2k–4.5kHz` is the AI vocoder metallic glare zone! Leave disabled on airy/delicate acoustic or traditional-instrument ballads.
  - **`vocal_stereo_doubler`** *(optional, default `enabled: false`, place before `stereo_delay_send`)*: mono-compatible ADT stereo micro-doubler (asymmetric Haas delays `13.5/21.5 ms` + quadrature LFO micro-detune + `280–4800 Hz` bandpass + high-Side / `mid_keep: 0.10` injection). Ideal for restoring lush chorus width using 100% the target character's own voice when `mix.harmony.source: "none"` (`wet_level: 0.14–0.22` in chorus `mix.span_overrides`, `0.0` in verses). Preserves `dry_vocal_wav`.
  - **`stereo_delay_send`**: supports `mode: "mono" | "dual" | "pingpong"` with BPM tokens (`delay_left_ms: "auto_bpm_1_8"`, `delay_right_ms: "auto_bpm_1_8d"`) and `duck_enabled: true`.
  - **`studio_reverb_send`**: prefer `engine: "convolution"` (`ir_preset` from `reverb_profile.recommended_ir_preset`, `rt60_sec` from `estimated_rt60_sec`, `pre_delay_ms: "auto_bpm_1_32"` — auto-halved to `<= 45 ms` on slow ballads to prevent paste-on reverb detachment, `wet_mid_cut_db: 2.0`, `duck_enabled: true`, optional `preserve_tail_sec: 1.5` when track ends abruptly on a sung note).
  - **`mix.span_overrides`**: surgical per-phrase DSP tweaks (`[{"start_sec": 82.0, "end_sec": 86.5, "crossfade_ms": 300, "nodes": {"vocal_eq_dynamics": {"presence_db": -2.0}}}]`).
- **Harmony, Drum-Preserving Transposition, Mix Bus & Mastering**:
  - **`mix.harmony`**: explicitly control `source` (`"converted"` / `"original"` / `"none"` / `"auto"`), `gain_db`, `hp_hz` (`150–180`), `lp_hz` (`9000–11000`), `mid_scale` (`0.60–0.85`), `side_scale` (`1.20–1.35`), and `pitch_shift_with_inst: true`. **Never leave `source: "original"` on cross-gender covers or loud backing tracks** — `mix_reference_auditor` enforces an objective Original Harmony Leak gate (`<= -15 dB` cross-register / `<= -10 dB` same-register).
  - **Drum-Preserving Key Shift**: when `convert.inst_pitch != 0`, set `mix.balance.preserve_drums: true` (separates & caches drums so only harmonic instruments transpose, keeping drum punch intact; optional `inst_pitch_backend: "signalsmith"`).
  - **Mix Bus**: prefer `sidechain_mode: "multiband_ms"` (28-band ERB M/S spectral unmasking: Mid `280–7500 Hz` guided by `max_duck_db` + Side `1800–7500 Hz` light guitar/cymbal unmasking via `side_duck_db: 1.2–1.6`, zero low-end stereo loss); enable `vi_match_enabled: true` on wide-dynamic songs (using `vi_brightness_offset_db` from `character_vs_song_delta`).
  - **Master**: `mode: "linear_true_peak"`, `glue_comp_enabled: true`, `target_lufs: -14.0`, `target_tp: -1.0`.

### 3. Stage 2–4: Convert, Mix & `MixCritic` Self-Healing Loop

- Run `coverharness convert --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"` and inspect `vocal_audit.json` (4 core auditors + optional `singmos_auditor`).
- Run `coverharness mix --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"` and inspect `mix_audit.json` (`mix_reference_auditor` checking LUFS, True Peak, LRA, **PSR ≥ 6.5 dB**, **full & <150Hz stereo phase correlation**, **post-carve masking**, **post-DSP sibilance**, **`2.0–4.2kHz` narrowband ear-fatigue delta**, V/I balance, reverb W/D, LTAS tilt + **`post_dsp_speaker_similarity_auditor`** verifying `dry_vocal_wav` post-DSP speaker similarity and `dsp_timbre_drift >= -0.045` so EQ/saturation/resonance taming never erases character timbre + optional `audiobox_mix_auditor`).
- **Follow top-level `repair_hints[]` with controlled single-variable edits**: never stack 5+ aggressive boosts at once, and never treat tiny Audiobox `PQ` deltas (`±0.05`) or high CAM++ alone as proof of better human listenability.
- **Stage 4b: Mandatory Zero-Context Dual-Track Blind Subagent Listening Gate (`blind-pack`)**:
  - `coverharness blind-pack` automatically bundles anonymized target-character reference vocals (`char_ref_*.mp3`, 2–3 tiers) alongside `orig_*.mp3` and the cover clips so every blind review audits **both (1) musicality/mix quality vs `orig_*` AND (2) real character timbre likeness vs `char_ref_*`**.
  - **First cover of a new song (Single-Track Mode)**:
    `coverharness blind-pack --job-dir "<JOB_DIR>" --candidate "<OUTPUT_MP3>"`
    Spawn a fresh zero-context `blind-audio-critic` subagent with ONLY `orig_*.mp3`, `char_ref_*.mp3`, and `candidate_*.mp3` clip paths (never pass `recipe.json`, version labels, or scores). **Mandatory P0 veto redlines**: (a) audible original-singer vocal bleed or unconverted original-singer backing/harmony singing alongside the cover voice; (b) octave cracks, vocoder buzz, or harsh 2–5kHz screeching; (c) wrong-gender/non-character timbre (`LIKENESS < 7.0/10` vs `char_ref_*`). Deliver only when zero `P0` defects exist AND both musicality & character likeness pass.
  - **Refinement / V2+ iteration (Randomized A/B PK Mode — Anti-Regression Veto)**:
    `coverharness blind-pack --job-dir "<JOB_DIR>" --candidate "<NEW_MP3>" --baseline "<OLD_MP3>"`
    Pass ONLY `orig_*`, `char_ref_*`, `track_A_*`, and `track_B_*` to the zero-context blind subagent (keep `blind_audit_key.json` hidden from the subagent). Unmask after verdict: **the new version MUST win on listenability WITHOUT regressing character likeness to replace the baseline!**
- Standalone audit anytime: `coverharness audit --job-dir "<JOB_DIR>" --stage <prep|convert|mix|all> [--recipe "<JOB_DIR>/recipe.json"]`.
