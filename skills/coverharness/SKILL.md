---
name: coverharness
description: Orchestrate the pluggable CoverHarness AI voice cover pipeline (`coverharness` CLI) with acoustic profiling, song-adaptive declarative recipes, section-aware conversion/mixing, and automated separation, vocal & master quality gates.
---

# coverharness

Act as the studio producer and parameter orchestrator for **CoverHarness** (`coverharness` CLI). Never rely on blind defaults: always inspect `separation_audit.json`, `song_profile.json`, and `models/<character>/metadata.json` first, author an explicit song-adapted `recipe.json`, and verify separation, dry-vocal (`vocal_audit.json`), and final-mix (`mix_audit.json`) gates before delivering the final track.

## Step-by-Step Orchestration Protocol

### 1. Prep, Separation Audit & Acoustic Profiling

- Separate stems and run automatic separation quality check (`separation_audit.json`):
  `coverharness prep --source "<URL_OR_LOCAL_AUDIO>"`
  - Inspect `<JOB_DIR>/separation_audit.json`: verify `effective_cutoff_hz >= 15500` (not low-bitrate transcoded), `clipped_pct <= 0.5%`, `inst_vocal_bleed_corr <= 0.16`, and `solo_backing_total_sec < 1.0s`.
- Profile the song against the target vocalist's comfort range:
  `coverharness analyze --job-dir "<JOB_DIR>" --character <CHAR>`
- Read `<JOB_DIR>/song_profile.json` (covering `pitch_profile`, `structure`, `tempo_profile`, `stereo_profile`, `reverb_profile`, `spectral_profile`, `harmony_profile`) and `models/<CHAR>/metadata.json` (`vocal_range`, `acoustic_traits`, `refs`) in full before choosing parameters.

### 2. Author Song-Adaptive `<JOB_DIR>/recipe.json`

- **Pitch & Key (3-Tier Wide-Range Decision Priority)**:
  - **Tier 1 (Physical range first)**: Start from `pitch_profile.recommended_vocal_pitch`. If `below_comfort_min_pct > 15%` and `max_safe_vocal_pitch > recommended_vocal_pitch`, **prefer raising global `pitch` + `inst_pitch` natively to `low_register_relief_pitch`** (`low_register_relief_inst_pitch`), keeping highs safely within `ceiling_hz`. Physical pitch alignment beats inference-parameter tweaking.
  - **Tier 2 (Pinched wide-range fallback)**: Only when `wide_range_pinched: true` (highs are already pinned at `max_safe_vocal_pitch` while lows still exceed `15%` below `comfortable_min_hz`), apply `section_overrides.sparse` with `f0_method: "crepe"`, low `index_rate` (`0.15–0.25`), and `protect: 0.50` to smooth low-register jitter without touching the chorus.
  - **Tier 3 (Beyond RVC physical limit)**: If low verses remain raspy even after Tier 1 + Tier 2, switch sparse verses to `seed_vc` via `hybrid_router` (requires a clean 5–10s `soft` reference clip) or use a cleaner/brighter cover vocal stem as input.
- **Engine Selection & Section Overrides (`convert`)** *(see `references/applio-rvc-params.md` and `references/seed-vc-params.md`)*:
  - Keep `pre_gate_enabled: false` (default) so breath tails and soft consonant attacks are never chopped before voice conversion.
  - Use `rvc_v2` for clean pitch tracking, crisp articulation, and zero diffusion trailing noise on exposed sparse ballads. `rvc_v2` supports fast local-sliced `section_overrides` (±1.5s pad) and formant shifting (`formant_shifting`, `formant_qfrency`, `formant_timbre`):
    - **Hard rule — never post-pitch-shift converted vocals**: Do NOT shift RVC output vocals in post (neither RubberBand/pedalboard nor STFT formant-preserving shifters); post-shifting degrades HiFi-GAN glottal/harmonic texture and breaks speaker identity.
    - **Applio `protect` semantics**: `0.5` disables unvoiced protection (100% RVC conversion on breaths/consonants); lower values preserve *more* of the original singer's breathy/unvoiced texture. Use `0.5` when stripping strong original breathiness or chest rasp, and default to `f0_method: "rmvpe"` for dense/chorus sections (`crepe` for pinched sparse lows; avoid `fcpe` when `torchfcpe` MelModule clipping occurs).
  - Use `seed_vc` (44.1 kHz F0 SVC) when strong breath/high-belt expression is prioritized; map `section_overrides.sparse` to `ref_key: "soft"` with lower `cfg_rate` (0.50–0.58) and `dense` to `ref_key: "belt"`.
  - Use `hybrid_router` (`params.default_engine` + `params.section_engines`, e.g. `sparse -> seed_vc`, `dense -> rvc_v2`) to combine engines across sections with overlapping 120ms cosine crossfades and scoped inference.
  - Set `convert_harmony: true` + `mix.use_pure_instrumental: true` when `harmony_profile.present` is true (note: `cli.py` also enforces pure instrumental automatically when `abs(pitch) >= 6`).
- **Vocal DSP Chain & Section-Aware Mixing (`mix.vocal_chain` + `mix.section_overrides`)**:
  - **`source_soft_gate`** (first node): silence cleanup (`open_threshold=0.007-0.008`, `close_threshold=0.0035-0.004`, `pre_hold_ms=40-45`, `post_hold_ms=140-170`, `fade_ms=35-40`).
  - **`vocal_rider` (Dynamic Contrast Guard)**: If `structure.inst_dynamic_contrast_db >= 10 dB`, set `vocal_rider.enabled: false` so sparse verses do not jump out dry and harsh.
  - **`tube_warmth` (Analog Smoothness)**: Insert before `vocal_eq_dynamics` to soften vocoder dryness via subtle even-order harmonic saturation (`drive: 1.5-1.7`, `bias: 0.06-0.08`, `mix: 0.15-0.22`, `lp_hz: 7500-8000` on dense sections).
  - **`dynamic_deesser` (Auto Sibilance Control)**: Prefer `dynamic_deesser` (`center_hz: "auto"`, `bandwidth_hz: 2600`, `threshold_db: -22`, `ratio: 3.0`, `max_reduction_db: -4.0`) over heavy static FFmpeg `deesser_intensity` (set `deesser_intensity: 0.0` in `vocal_eq_dynamics` when `dynamic_deesser` is enabled) so high-frequency air stays open.
  - **`vocal_eq_dynamics`**: Tone shaping (`highpass_hz`, `warm_db`, `presence_db`, `air_db`), single/dual compression (`soft` or `dual`), and negative/positive level trim via `output_gain_db`.
  - **`stereo_delay_send` (BPM-Synced & Ducked)**: Use BPM tokens from `tempo_profile` (`delay_ms: "auto_bpm_1_8"`, `"auto_bpm_1_8d"`, or `"auto_bpm_1_4"`) with `duck_enabled: true` (`duck_depth_db: 2.5-3.5`) and `hp_hz: 300`, `lp_hz: 3800`.
  - **`studio_reverb_send` (Convolution IR + BPM Pre-Delay + Sidechain Ducking)**:
    - Prefer `engine: "convolution"` with `ir_preset` matched to `reverb_profile.recommended_ir_preset` (`intimate_room` / `vocal_plate` / `warm_chamber` / `studio_hall`), `rt60_sec` informed by `reverb_profile.estimated_rt60_sec`, `pre_delay_ms: "auto_bpm_1_32"` (or `"auto_bpm_1_16"` for ballads), `wet_mid_cut_db: 2.0`, and `duck_enabled: true` (`duck_depth_db: 2.0-3.0`, `duck_release_ms: 220`).
    - Wet level starting ranges by `reverb_profile.inferred_space_style`:
      - `lush_ballad` (`reverb_to_dry_db >= -10.5 dB`): `wet_level 0.20-0.28`, `lp_hz 4500-5200`.
      - `medium_studio` (`-15.5` to `-10.5 dB`): `wet_level 0.14-0.18`, `lp_hz 5000-5800`.
      - `dry_intimate` (`< -15.5 dB`): `wet_level 0.08-0.12`, `lp_hz 5500-6500`.
  - **Section-Aware Mixing (`mix.section_overrides`)**: On exposed sparse intros/verses, override `sparse` nodes (automatically blended with 1.5s cosine crossfade): warmer `tube_warmth` (`drive: 2.0-2.2`, `mix: 0.28-0.36`, `lp_hz: 6500-7000`), warmer/darker `vocal_eq_dynamics` (`warm_db: +1.8 to +2.4`, `presence_db: -1.4 to -1.8`, `output_gain_db: -1.8 to -3.5`), and slightly lusher `studio_reverb_send`.
- **Mix Bus & Mastering (`mix.balance` + `mix.master`)**:
  - **`sidechain_mode`**: Prefer `"multiband_ms"` (`spectral_pocket_mix`: 16-band M/S dynamic STFT carving in 300–5500 Hz, `max_duck_db: 2.0-3.0`) when `stereo_profile.inst_ms_ratio_db > -12 dB`; otherwise `"auto"` (`ms_mid` / `stereo` fallback).
  - **`vi_match_enabled`**: Enable (`true`) on wide-dynamic songs to align per-section K-weighted V/I loudness against the original track; use `vi_brightness_offset_db` (`-1.5` to `+1.5 dB`, e.g. `-0.8` to `-1.5` when a bright female voice covers a dark male original) and `vi_max_adj_db` (`3.0-3.5`).
  - **`master`**: Keep `mode: "linear_true_peak"` (pure linear gain + 4× oversampled true-peak limiter, zero `loudnorm` dynamic pumping), `glue_comp_enabled: true` (`glue_ratio: 1.5-1.7`), `target_lufs: -14.0`, `target_tp: -1.0`.

### 3. Stage 2: Convert and Check 4-Way Dry-Vocal Gate

- Run: `coverharness convert --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"`
- Inspect `<JOB_DIR>/vocal_audit.json`:
  - `vocal_artifact_auditor`: If `harsh_2500_6500_delta_db > 2.5`, attenuate `presence_db` (or lower `index_rate`). If `sibilance_6k_9k_delta_db > 3.5`, verify `dynamic_deesser` is enabled (`sibilance_peak_hz` shows the exact hotspot). If `silence_leak_rms_db > -46.0`, ensure `source_soft_gate` is enabled.
  - `vocal_roughness_auditor`: Inspect `roughness_flatness_ratio` and windowed `bad_spans[]`. If high, strengthen `tube_warmth` and `mix.section_overrides.sparse`, or check if low verses need Tier 1/2/3 relief.
  - `pitch_f0_auditor`: Check `pitch_rmse_cents <= 45`, `off_pitch_frame_pct <= 12%`, and zero `octave_jump_spans`. If octave jumps occur, switch `f0_method` (`rmvpe` <-> `crepe`) or adjust `pitch`.
  - `speaker_similarity_auditor`: Check overall (`>= 0.58`) and `sparse` (`>= 0.54`) CAMPPlus cosine similarity. If `sparse` drops noticeably, raise `section_overrides.sparse.index_rate` or adjust formant shift.

### 4. Stage 3 & 4: Mix, Master Gate & Standalone Audit

- Run: `coverharness mix --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"`
- Inspect `<JOB_DIR>/mix_audit.json`. Iterate `mix` (~30–40s per pass) until `passed: true`:
  - Check `measured_lufs` (`target ± 0.8 LUFS`) and `measured_true_peak_dbtp` (`<= target + 0.35 dBTP`).
  - If `sparse_to_dense_contrast_delta_db < -3.0` or `section_vi_delta_sparse_db > 2.5`, lower `mix.section_overrides.sparse.vocal_eq_dynamics.output_gain_db` or enable `vi_match_enabled: true`.
  - If `reverb_wd_delta_vs_orig_db > 2.5`, reduce `studio_reverb_send.wet_level` or strengthen `duck_depth_db`.
  - If `|ltas_tilt_delta_db| > 4.0`, adjust `warm_db` / `presence_db` / `air_db` to align macro tonal tilt with the original track.
- Standalone re-audit (without re-running separation/conversion/mixing):
  `coverharness audit --job-dir "<JOB_DIR>" --stage <prep|convert|mix|all> [--recipe "<JOB_DIR>/recipe.json"]`
