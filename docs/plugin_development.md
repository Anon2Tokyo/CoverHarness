# CoverHarness v2.0 Plugin Development Guide

CoverHarness v2.0 exposes **7 pluggable registries** built on `PluginRegistry` (`coverharness/registry.py`) and automatically discovered via `importlib.metadata.entry_points`. Third-party packages can add new compute backends, separators, analyzers, converters, DSP nodes, auditors, or blind judges without modifying any core file.

---

## 1. The 7 Plugin Registries & ABC Contracts

All abstract base classes live in `src/coverharness/interfaces.py`.

| Registry Name | Entry Point Group | ABC Base Class | Required Methods |
| :--- | :--- | :--- | :--- |
| `RUNTIME_BACKENDS` | `coverharness.runtime_backends` | `RuntimeBackend` | `is_available() -> bool`, `submit(job_spec) -> dict`, `release() -> None` |
| `SEPARATORS` | `coverharness.separators` | `SeparatorPlugin` | `separate(ctx, params) -> dict[str, Path]` |
| `ANALYZERS` | `coverharness.analyzers` | `AnalyzerPlugin` | `analyze(ctx, character_profile=None, params=None) -> dict` |
| `CONVERTERS` | `coverharness.converters` | `ConverterPlugin` | `convert(ctx, source_wav, output_wav, character_profile, convert_cfg, sections=None) -> Path` |
| `DSP_NODES` | `coverharness.dsp_nodes` | `DspNodePlugin` | `process(ctx, inputs, params) -> dict` |
| `AUDITORS` | `coverharness.auditors` | `AuditorPlugin` | `audit(ctx, targets, params=None) -> dict` |
| `JUDGES` | `coverharness.judges` | `JudgePlugin` | `judge_phrase(ctx, phrase, candidates, params=None) -> dict` |

---

## 2. Implementing a Built-in or External Plugin

Example: custom DSP node plugin:

```python
from pathlib import Path
from typing import Any, Dict

from coverharness.interfaces import DspNodePlugin, JobContext
from coverharness.registry import DSP_NODES


@DSP_NODES.register("my_custom_saturator")
class MyCustomSaturator(DspNodePlugin):
    description = "Custom harmonic saturator node"

    def process(self, ctx: JobContext, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        # Lazy-import heavy DSP/ML dependencies inside methods only!
        import numpy as np
        import soundfile as sf

        in_wav = Path(inputs["vocal_wav"])
        out_wav = ctx.job_dir / f"dsp_{inputs.get('_step_idx', 0):02d}_custom_sat.wav"
        y, sr = sf.read(str(in_wav), dtype="float32")
        drive = float(params.get("drive", 1.5))
        sf.write(str(out_wav), np.tanh(y * drive).astype(np.float32), sr, subtype="FLOAT")
        return {**inputs, "vocal_wav": out_wav}
```

Example: custom blind judge plugin:

```python
from typing import Any, Dict, List, Optional

from coverharness.interfaces import JobContext, JudgePlugin
from coverharness.registry import JUDGES


@JUDGES.register("my_judge")
class MyJudge(JudgePlugin):
    description = "Custom candidate selection judge"

    def judge_phrase(
        self,
        ctx: JobContext,
        phrase: Any,
        candidates: List[Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        top = candidates[0]
        return {
            "status": "committed",
            "judge_backend": "my_judge",
            "phrase_id": phrase.phrase_id,
            "selected_take_id": top.take_id,
            "double_track_take_id": None,
        }
```

---

## 3. Declaring External Plugins via `entry_points`

In your external package's `pyproject.toml`:

```toml
[project.entry-points."coverharness.runtime_backends"]
my_cluster = "my_pkg.runtime:MyClusterBackend"

[project.entry-points."coverharness.separators"]
my_sep = "my_pkg.separators:MySeparator"

[project.entry-points."coverharness.analyzers"]
my_analyzer = "my_pkg.analyzers:MyAnalyzer"

[project.entry-points."coverharness.converters"]
my_vc = "my_pkg.converters:MyConverter"

[project.entry-points."coverharness.dsp_nodes"]
my_custom_saturator = "my_pkg.dsp:MyCustomSaturator"

[project.entry-points."coverharness.auditors"]
my_auditor = "my_pkg.auditors:MyAuditor"

[project.entry-points."coverharness.judges"]
my_judge = "my_pkg.judges:MyJudge"
```

When CoverHarness is imported, `discover_all_entry_points()` scans all 7 entry-point groups idempotently. Verify discovery with:

```bash
coverharness list-plugins
```

---

## 4. Engineering & Pure-CPU Testing Rules

1. **Zero import side effects**: Never create directories, modify `os.environ`, probe GPUs, or call `init_environment()` at module import time.
2. **Lazy-import heavy libraries**: Always import `torch`, `pedalboard`, `librosa`, `soxr`, `parselmouth`, `transformers`, etc. inside functions or methods—never at module top level.
3. **No conflicting registrations**: `PluginRegistry.register_class()` raises `ValueError` on conflicting names unless `overwrite=True` is explicitly requested.
4. **Pure-CPU unit tests**: Tests must run under `pytest` without requiring GPUs, model weights, network access, or external API keys. Inject mock callables (e.g. `_train_fn`, `_eval_fn`, `converter_override`, `auditor_fn`) for end-to-end verification.
5. **No machine-specific paths**: Resolve all paths through `CoverHarnessConfig` (`coverharness/schema/config.py`).
6. **FFmpeg 4.x compatibility**: Keep DSP filter graphs compatible with FFmpeg 4.x (no `amix=normalize=0`, cast formats cleanly between `acrossover` and `sidechaincompress`).
