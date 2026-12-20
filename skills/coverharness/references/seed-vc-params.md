# Seed-VC Parameter Reference

Verified against Seed-VC (200M 44.1 kHz F0-conditioned singing voice conversion) documentation and CoverHarness `seed_vc` / `hybrid_router` integration. Note: the upstream `Plachtaa/seed-vc` repository was archived in November 2025 (read-only), so pin working dependencies in your local environment.

## Core Singing Conversion Parameters

| Parameter | Semantics | Recommended Range |
| :--- | :--- | :--- |
| `ref_key` | Key into `models/<CHAR>/metadata.json` -> `seedvc.refs` (5–10s clean, dry reference clip). Match vocal intensity to the section: use a soft/clean clip for sparse intros and a belt/power clip for dense choruses. | `"soft"` (sparse), `"belt"` (dense) |
| `diffusion_steps` | Number of diffusion denoising steps. Too low sounds muffled/noisy; diminishing returns above 50. | `30–50` (default `35–40`) |
| `cfg_rate` | Classifier-free guidance scale controlling timbre adherence vs. naturalness. High CFG can introduce hiss or over-sharpened artifacts on quiet ballads. | `0.50–0.58` (sparse), `0.65–0.75` (dense) |
| `f0_condition` | Preserves source melody F0 contour (mandatory `true` for singing voice conversion; uses the 200M 44.1 kHz model). | `true` |
| `semi_tone_shift` | Manual pitch shift in semitones (±12), aligned with `pitch_profile` and `inst_pitch`. | Same as `convert.pitch` |

## When to Prefer `seed_vc` or `hybrid_router`

- **Exposed low-register verses where RVC still sounds raspy at `max_safe_vocal_pitch`**: Diffusion-based zero-shot SVC generalizes more smoothly outside a single RVC model's narrow F0 corpus. Use `hybrid_router` with `section_engines: {"sparse": "seed_vc", "dense": "rvc_v2"}` when you have a clean 5–10s `soft` reference clip for the character.
- **High-emotion breath/belt passages**: `seed_vc` preserves nuanced breathy phrasing well when paired with a matching reference clip, though it is slower and can leave slight diffusion floor noise in silence (always follow with `source_soft_gate`).
