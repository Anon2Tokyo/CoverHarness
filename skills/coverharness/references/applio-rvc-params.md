# Applio RVC v2 Parameter Reference

Verified against official Applio documentation (`docs.applio.org/getting-started/inference/` & `docs.applio.org/reference/cli/`) and empirical CoverHarness dogfooding.

## Core Inference Parameters

| Parameter | CLI Flag | Semantics & Verified Behavior | Recommended Range |
| :--- | :--- | :--- | :--- |
| `pitch` | `--pitch` | Semitone transpose applied to extracted F0 before synthesis. **Primary lever** for fitting the song into the model's trained vocal range. | Use `pitch_profile.low_register_relief_pitch` when `below_comfort_min_pct > 15%`, capped at `max_safe_vocal_pitch`. |
| `f0_method` | `--f0-method` | Pitch extraction algorithm. `rmvpe` is fast, noise-robust, and crisp (best default for choruses/rock). `crepe` produces smoother F0 contours on exposed quiet/low-register solo vocals with less jitter. Avoid `fcpe` if `torchfcpe.mel_extractor.MelModule` logs input clipping. | `rmvpe` (base/dense); `crepe` (sparse low-register fallback when `wide_range_pinched: true`). |
| `index_rate` | `--index-rate` | Retrieval blend ratio from the `.index` feature bank (`0.0–1.0`). Higher values pull timbre closer to training features, **but** when a song drops below the corpus's `comfortable_min_hz`, high `index_rate` forces out-of-range low notes to match mid/high training frames, increasing raspiness and metallic artifacts. | `0.45–0.55` (in-range base/dense); **`0.15–0.25`** (low-register sparse fallback). |
| `protect` | `--protect` | Unvoiced consonant & breath protection (`0.0–0.5`). **In Applio, `0.5` disables protection** (100% RVC conversion on breaths/consonants); **lower values enable stronger protection** (preserving more of the original singer's unvoiced/breathy texture). | `0.40–0.45` (natural consonants); **`0.50`** (strip heavy original breathiness/chest rasp). |
| `volume_envelope` | `--volume-envelope` | RMS envelope mix (`0.0–1.0`). Lower values follow the source vocal's micro-dynamics more closely; higher values flatten dynamics toward the model's output envelope (can raise silence-floor noise if too high). | `0.20–0.25` |
| `formant_shifting` | `--formant-shifting` | Optional vocal-tract formant warp (`formant_qfrency`, `formant_timbre`). Keep `false` by default; only use subtle adjustments (`0.95–1.03`) when timbre is consistently too dark or too thin across the whole song. | `false` (default) |

## Hard Red Lines

1. **Never post-pitch-shift RVC-converted vocals**: Shifting converted vocal waveforms after HiFi-GAN synthesis (whether via RubberBand/pedalboard or STFT cepstral formant-preserving shifters) destroys harmonic phase and glottal timbre, breaking speaker identity even if spectral centroid looks preserved. Always shift natively via `pitch` + `inst_pitch`.
2. **Never enable hard pre-gating before RVC (`pre_gate_enabled: false`)**: Pre-gating chops soft breath attacks and consonant tails before F0 extraction; clean silence tails after conversion with `source_soft_gate`.
3. **Wide-range songs (3-tier priority)**:
   - **Tier 1 (Physical range first)**: Raise global `pitch` + `inst_pitch` natively up to `max_safe_vocal_pitch` (`low_register_relief_pitch`).
   - **Tier 2 (Pinched range fallback)**: Only when `wide_range_pinched: true` (highs already at `max_safe_vocal_pitch` while lows still fall below `comfortable_min_hz`), apply `section_overrides.sparse` with `f0_method: "crepe"`, `index_rate: 0.15–0.25`, `protect: 0.50`.
   - **Tier 3 (Beyond RVC physical limit)**: Route sparse low verses via `hybrid_router` to `seed_vc`, or swap to a cleaner/brighter cover vocal stem as input.
