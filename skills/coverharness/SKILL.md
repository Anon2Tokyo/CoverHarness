---
name: coverharness
description: Orchestrate the pluggable CoverHarness AI voice cover pipeline (`coverharness` CLI) with acoustic profiling, song-adaptive declarative recipes, section-aware conversion/mixing, and automated vocal & master quality gates.
---

# coverharness

Act as the studio producer and parameter orchestrator for **CoverHarness** (`coverharness` CLI). Never rely on blind defaults: always inspect `song_profile.json` and `models/<character>/metadata.json` first, author an explicit song-adapted `recipe.json`, and verify both dry-vocal (`vocal_audit.json`) and final-mix (`mix_audit.json`) gates before delivering the final track.

## Step-by-Step Orchestration Protocol

### 1. Prep and Acoustic Profiling

- Separate stems (if not already separated):
  `coverharness prep --source "<URL_OR_LOCAL_AUDIO>"`
- Profile the song against the target vocalist's comfort range:
  `coverharness analyze --job-dir "<JOB_DIR>" --character <CHAR>`
- Read `<JOB_DIR>/song_profile.json` and `models/<CHAR>/metadata.json` in full before choosing parameters.

### 2. Author Song-Adaptive `<JOB_DIR>/recipe.json`

- **Pitch & Key**:
  - Start from `pitch_profile.recommended_vocal_pitch` and `recommended_inst_pitch` so `projected_p90_hz` stays within the vocalist's ceiling.
  - If `below_comfort_min_pct > 20%`, the low verse sits near the vocalist's thin lower register—compensate with subtle `formant_shifting` in sparse verses and low-mid warmth (`warm_db`).
- **Engine Selection & Section Overrides (`convert`)**:
  - Keep `pre_gate_enabled: false` (default) so breath tails and soft consonant attacks are never chopped before voice conversion.
  - Use `rvc_v2` for clean pitch tracking, crisp articulation, and zero diffusion trailing noise on exposed sparse ballads. `rvc_v2` supports fast local-sliced `section_overrides` (±1.5s pad), formant shifting (`formant_shifting`, `formant_qfrency`, `formant_timbre`), and **in-range pitch borrowing (`in_range_pitch_offset`)**:
    - When a low verse drops below `comfortable_min_hz` (`below_comfort_min_pct > 20%`) and sounds raspy/coarse, set `section_overrides.sparse.in_range_pitch_offset: 3` or `4` (infers in the vocalist's comfort zone, then RubberBand-shifts back `-3`/`-4` semitones to stay perfectly in key with the chorus). For extreme high choruses nearing `ceiling_hz`, use `-2` to `-4`.
    - **Applio `protect` semantics**: `0.5` disables source protection (100% RVC conversion on breaths/consonants); lower values preserve *more* of the original singer's breathy/unvoiced texture. Use `0.5` when stripping strong original breathiness or chest rasp, and pair with higher `dereverb_blend` (`0.90-1.0`) and `f0_method: "fcpe"` on low breathy verses.
  - Use `seed_vc` when strong breath/high-belt expression is prioritized; map `section_overrides.sparse` to `ref_key: "soft"` with lower `cfg_rate` (0.50–0.58) and `dense` to `ref_key: "belt"`.
  - Use `hybrid_router` (`params.default_engine` + `params.section_engines`, e.g. `sparse -> rvc_v2`, `dense -> seed_vc`) to combine clean quiet intros with expressive choruses on the same track.
  - Set `convert_harmony: true` + `mix.use_pure_instrumental: true` when `harmony_profile.present` is true.
- **Vocal DSP Chain & Section-Aware Mixing (`mix.vocal_chain` + `mix.section_overrides`)**:
  - Place `source_soft_gate` first for silence cleanup (`open_threshold=0.007-0.008`, `close_threshold=0.0035-0.004`, `pre_hold_ms=40-45`, `post_hold_ms=140-170`, `fade_ms=35-40`).
  - **Dynamic Contrast Guard**: If `structure.inst_dynamic_contrast_db >= 10 dB`, set `vocal_rider.enabled: false` so sparse verses do not jump out dry and harsh.
  - **Analog Smoothness (`tube_warmth`)**: Insert `tube_warmth` before `vocal_eq_dynamics` to soften vocoder dryness via subtle even-order harmonic saturation (`drive: 1.5-1.7`, `bias: 0.06-0.08`, `mix: 0.15-0.22`, `lp_hz: 7500-8000` on dense sections).
  - **Section-Aware Mixing (`mix.section_overrides`)**: On exposed sparse intros/verses, override `sparse` nodes (automatically blended with 1.5s cosine crossfade): warmer `tube_warmth` (`drive: 2.0-2.2`, `mix: 0.30-0.36`, `lp_hz: 6500-7000`), warmer/darker `vocal_eq_dynamics` (`warm_db: +2.0 to +2.4`, `presence_db: -1.4 to -1.8`, `output_gain_db: -2.0 to -3.6` to compensate wet/saturation loudness), and lusher `studio_reverb_send` (`room_size: 0.75-0.80`, `wet_level: 0.28-0.34`, `pre_delay_ms: 34-38`, `lp_hz: 4400-4600`).
  - **Space Matching (`studio_reverb_send` + `stereo_delay_send`)**:
    - `lush_ballad` (`reverb_to_dry_db >= -10.5 dB`): `room_size 0.66-0.76`, `wet_level 0.20-0.28`, `pre_delay_ms 30-36`, `lp_hz 4500-5200`.
    - `medium_studio` (`-15.5` to `-10.5 dB`): `room_size 0.52-0.60`, `wet_level 0.14-0.18`, `pre_delay_ms 24-30`.
    - `dry_intimate` (`< -15.5 dB`): `room_size 0.38-0.46`, `wet_level 0.08-0.12`, `pre_delay_ms 18-24`.

### 3. Stage 2: Convert and Check 3-Way Dry-Vocal Gate

- Run: `coverharness convert --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"`
- Inspect `<JOB_DIR>/vocal_audit.json`:
  - `vocal_artifact_auditor`: If `harsh_2500_6500_delta_db > 2.5`, attenuate presence in `vocal_eq_dynamics` (or lower `index_rate`). If `silence_leak_rms_db > -46.0`, verify `source_soft_gate` is enabled.
  - `vocal_roughness_auditor`: Inspect `roughness_flatness_ratio` (1–5 kHz flatness vs source). If `> 1.85`, strengthen `tube_warmth` and `mix.section_overrides.sparse`.
  - `speaker_similarity_auditor`: Check overall and `sparse`/`dense` CAMPPlus cosine similarity. If `sparse` drops noticeably, raise `section_overrides.sparse.index_rate` or adjust formant shift.

### 4. Stage 3 & 4: Mix and Pass Final Master Gate

- Run: `coverharness mix --job-dir "<JOB_DIR>" --recipe "<JOB_DIR>/recipe.json"`
- Inspect `<JOB_DIR>/mix_audit.json`. Iterate `mix` (~30–40s per pass) until `passed: true`:
  - If `sparse_to_dense_contrast_delta_db < -3.0`, lower `mix.section_overrides.sparse.vocal_eq_dynamics.output_gain_db` or shift `balance` toward the instrumental.
  - Verify `measured_lufs` is within `-14.0 ± 0.8 LUFS` and `measured_true_peak_dbtp <= -0.8 dBTP`.
