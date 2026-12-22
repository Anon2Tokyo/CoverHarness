# CoverHarness v2.0 Plugin Development Guide

CoverHarness v2.0 supports 7 pluggable registries discovered via `importlib.metadata` entry points.

## Categories

- `coverharness.runtime_backends` (`RuntimeBackend`)
- `coverharness.separators` (`SeparatorPlugin`)
- `coverharness.analyzers` (`AnalyzerPlugin`)
- `coverharness.converters` (`ConverterPlugin`)
- `coverharness.dsp_nodes` (`DspNodePlugin`)
- `coverharness.auditors` (`AuditorPlugin`)
- `coverharness.judges` (`JudgePlugin`)

(Full specification and examples will be finalized in task8.)
