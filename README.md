# CoverHarness

**The Agent-Native, Pluggable Harness for AI Voice Covers.**

[English](README.md) | [中文](README_zh.md)

CoverHarness replaces opaque, one-click AI cover scripts with a **transparent, modular, AI-Agent-orchestrated audio engineering harness**. Instead of guessing static presets, an AI Agent inspects a song's full acoustic profile (`song_profile.json`) and target vocalist profile (`metadata.json`), authors an explicit declarative `recipe.json`, routes sections across voice conversion engines (`rvc_v2`, `seed_vc`, `hybrid_router`), runs section-aware DSP mixing, and iterates against automated vocal and mastering quality gates until `PASS`.

---

## Why CoverHarness?

- **Zero Black-Box Presets**: Every pitch shift, formant adjustment, index rate, tube saturation drive, EQ band, reverb wet send, and sidechain threshold is explicitly declared in `recipe.json`.
- **5 Pluggable Registries (`@register`)**: Swap or add Separators, Analyzers, Converters, DSP Nodes, and Auditors without touching core orchestration code.
- **Section-Aware Conversion & Mixing**: Automatically segments songs into `sparse` (exposed piano/guitar intros & verses) and `dense` (full-band choruses). Supports local-sliced RVC inference with formant shifting, multi-engine routing (`hybrid_router`: e.g. `sparse -> rvc_v2`, `dense -> seed_vc`), and `mix.section_overrides` with 1.5s cosine crossfades.
- **Closed-Loop Quality Gates**:
  - **Dry-Vocal 3-Way Audit**: `vocal_artifact_auditor` (harshness & silence leak), `vocal_roughness_auditor` (1–5 kHz vocoder spectral flatness ratio), and `speaker_similarity_auditor` (CAMPPlus cosine similarity overall + per section).
  - **Final Mix Audit**: `mix_reference_auditor` (integrated LUFS, True Peak dBTP, LRA, and sparse-to-dense dynamic contrast vs the original track).
- **Agent-Native First-Class Assets**: Ships with `AGENTS.md` and `skills/coverharness/SKILL.md` so Coding Agents (Claude Code, Cursor, Codex, Gemini) can operate and tune covers autonomously.

---

## Architecture

```text
Source Audio / URL
   │
   ▼  Stage 1a/1b: `coverharness prep` (roformer_4stem)
4 Stems (Lead Dry, Lead Wet, Harmony, Pure Instrumental)
   │
   ▼  Stage 1c: `coverharness analyze` (acoustic_profiler)
song_profile.json  +  models/<character>/metadata.json
   │
   ▼  AI Agent / Producer authors declarative `recipe.json`
   │
   ▼  Stage 2: `coverharness convert` (rvc_v2 | seed_vc | hybrid_router)
Converted Vocals  ──►  vocal_audit.json (Artifacts + Roughness + CAMPPlus Similarity)
   │
   ▼  Stage 3: `coverharness mix` (Declarative DSP Chain + Section Overrides)
MP3 / FLAC Master ──►  mix_audit.json (LUFS / True Peak / Sparse-Dense Contrast)
                            │
                            └─► If WARNING: Agent tweaks `recipe.json` & re-runs `mix` (~35s)
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/Anon2Tokyo/CoverHarness.git
cd CoverHarness
pip install -e ".[sep,dev]"
```

Verify all built-in plugins are registered:

```bash
coverharness list-plugins
```

### 2. Configure Backends (`coverharness.toml`)

Copy `examples/coverharness.example.toml` to `coverharness.toml` in your working directory (or configure via `COVERHARNESS_*` environment variables):

- `ffmpeg` / `ffprobe` (auto-detected from `PATH` or `[binaries]`)
- `applio_dir` (local [Applio](https://github.com/IAHispano/Applio) / RVC v2 installation for `rvc_v2`)
- `seed_vc_dir` (local [Seed-VC](https://github.com/Plachtaa/seed-vc) installation for `seed_vc` and optional CAMPPlus weights)

Place each target voice under `models/<character>/` following `examples/character_metadata.example.json`.

### 3. Run Staged Workflow

```bash
# 1. Separate stems
coverharness prep --source "path/to/song.flac"

# 2. Run acoustic profiling against target vocalist
coverharness analyze --job-dir workspace/<job_id> --character example_vocalist

# 3. Generate a starter recipe (then let your AI Agent tailor it from song_profile.json)
coverharness init-recipe --character example_vocalist --engine rvc_v2 --job-dir workspace/<job_id>

# 4. Convert vocals + run 3-way dry-vocal audit
coverharness convert --job-dir workspace/<job_id> --recipe workspace/<job_id>/recipe.json

# 5. Run section-aware DSP mix + master audit
coverharness mix --job-dir workspace/<job_id> --recipe workspace/<job_id>/recipe.json
```

---

## Extending CoverHarness with Custom Plugins

Add any new converter, DSP node, or auditor in 15 lines without modifying core files:

```python
from pathlib import Path
from typing import Any, Dict
from coverharness.interfaces import DspNodePlugin, JobContext
from coverharness.registry import DSP_NODES


@DSP_NODES.register("my_custom_saturator")
class MyCustomSaturator(DspNodePlugin):
    description = "Custom harmonic saturator node"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        # Read inputs["vocal_wav"], process audio, write output wav
        return {**inputs, "vocal_wav": Path(inputs["vocal_wav"])}
```

Import it in `src/coverharness/dsp/__init__.py`, confirm with `coverharness list-plugins`, and declare `"node": "my_custom_saturator"` in any `recipe.json`.

---

## Running Tests

CPU-only unit tests (no GPU or voice weights required):

```bash
pytest
```

---

## Disclaimer

CoverHarness is an open-source audio orchestration, acoustic analysis, and DSP framework. It **does not** distribute any pretrained voice models, character weights, or copyrighted audio/video assets. Users are solely responsible for ensuring they have the legal rights and authorization for any source tracks and voice models used with this software.

## License

[MIT](LICENSE)
