"""Pure-CPU unit tests for 7-category PluginRegistry, ABCs, and entry_points discovery (task1)."""

from __future__ import annotations

import importlib.metadata
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from coverharness.interfaces import JobContext, JudgePlugin, RuntimeBackend
from coverharness.registry import (
    ALL_REGISTRIES,
    ANALYZERS,
    AUDITORS,
    CONVERTERS,
    DSP_NODES,
    JUDGES,
    RUNTIME_BACKENDS,
    SEPARATORS,
    PluginRegistry,
    discover_all_entry_points,
)


class _FakeEntryPoint:
    def __init__(self, name: str, loader_obj: Any = None, error: Optional[Exception] = None) -> None:
        self.name = name
        self._loader_obj = loader_obj
        self._error = error

    def load(self) -> Any:
        if self._error is not None:
            raise self._error
        if callable(self._loader_obj) and not isinstance(self._loader_obj, type):
            return self._loader_obj()
        return self._loader_obj


def test_seven_registries_and_job_context_extensions(tmp_path: Path):
    expected_keys = {
        "runtime_backends",
        "separators",
        "analyzers",
        "converters",
        "dsp_nodes",
        "auditors",
        "judges",
    }
    assert set(ALL_REGISTRIES.keys()) == expected_keys
    assert ALL_REGISTRIES["runtime_backends"] is RUNTIME_BACKENDS
    assert ALL_REGISTRIES["separators"] is SEPARATORS
    assert ALL_REGISTRIES["analyzers"] is ANALYZERS
    assert ALL_REGISTRIES["converters"] is CONVERTERS
    assert ALL_REGISTRIES["dsp_nodes"] is DSP_NODES
    assert ALL_REGISTRIES["auditors"] is AUDITORS
    assert ALL_REGISTRIES["judges"] is JUDGES

    ctx = JobContext(job_dir=tmp_path, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe")
    assert ctx.config is None
    assert ctx.manifest_path == tmp_path / "manifest.json"


def test_runtime_backend_and_judge_plugin_abcs():
    class _IncompleteRuntime(RuntimeBackend):
        def is_available(self) -> bool:
            return True

    class _IncompleteJudge(JudgePlugin):
        plugin_name = "bad_judge"

    with pytest.raises(TypeError):
        _IncompleteRuntime()  # type: ignore[abstract]

    with pytest.raises(TypeError):
        _IncompleteJudge()  # type: ignore[abstract]

    class _CompleteRuntime(RuntimeBackend):
        def is_available(self) -> bool:
            return True

        def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
            return {"ok": True, "job": job_spec}

        def release(self) -> None:
            self.released = True

    class _CompleteJudge(JudgePlugin):
        def judge_phrase(
            self,
            ctx: JobContext,
            phrase: Any,
            candidates: List[Any],
            params: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            return {"winner": candidates[0] if candidates else None}

    rt = _CompleteRuntime()
    assert rt.is_available() is True
    assert rt.submit({"id": "j1"})["ok"] is True
    rt.release()
    assert rt.released is True

    jg = _CompleteJudge()
    assert jg.judge_phrase(JobContext(job_dir=Path("."), ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe"), "p1", ["t1"]) == {
        "winner": "t1"
    }


def test_registry_has_unregister_overwrite_and_idempotence():
    reg: PluginRegistry[Any] = PluginRegistry("test_cat")

    class _A:
        """Plugin A."""

    class _B:
        """Plugin B."""

    reg.register_class("alpha", _A)
    assert reg.has("ALPHA") is True
    assert reg.get("alpha") is _A
    assert getattr(_A, "plugin_name") == "alpha"

    # Same class re-registration is idempotent
    reg.register("alpha")(_A)
    assert reg.get("alpha") is _A

    # Different class rejected by default
    with pytest.raises(ValueError):
        reg.register_class("alpha", _B)

    # Explicit overwrite succeeds
    reg.register_class("alpha", _B, overwrite=True)
    assert reg.get("alpha") is _B
    assert reg.describe_all()["alpha"] == "Plugin B."

    # Empty name rejected eagerly
    with pytest.raises(ValueError):
        reg.register("   ")

    # Unregister returns removed class and then None
    assert reg.unregister("alpha") is _B
    assert reg.has("alpha") is False
    assert reg.unregister("alpha") is None


def test_load_entry_points_and_discover_all_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    class _ExtRuntime(RuntimeBackend):
        def is_available(self) -> bool:
            return True

        def submit(self, job_spec: Dict[str, Any]) -> Dict[str, Any]:
            return {"status": "done"}

        def release(self) -> None:
            return None

    class _ExtJudge(JudgePlugin):
        def judge_phrase(
            self,
            ctx: JobContext,
            phrase: Any,
            candidates: List[Any],
            params: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            return {"status": "ok"}

    class _SelfRegisteredJudge(JudgePlugin):
        def judge_phrase(
            self,
            ctx: JobContext,
            phrase: Any,
            candidates: List[Any],
            params: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            return {"status": "self_reg"}

    def _load_self_registered() -> type:
        JUDGES.register_class("mock_self_judge", _SelfRegisteredJudge)
        return _SelfRegisteredJudge

    fake_groups = {
        "coverharness.runtime_backends": [
            _FakeEntryPoint("mock_ext_rt", _ExtRuntime),
            _FakeEntryPoint("broken_ep", error=RuntimeError("missing optional dependency")),
        ],
        "coverharness.judges": [
            _FakeEntryPoint("mock_ext_judge", _ExtJudge),
            _FakeEntryPoint("mock_self_judge", _load_self_registered),
        ],
    }

    def _fake_entry_points(*, group: Optional[str] = None) -> List[_FakeEntryPoint]:
        if group is None:
            return []
        return fake_groups.get(group, [])

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_entry_points)

    try:
        with caplog.at_level(logging.WARNING):
            loaded_rt = RUNTIME_BACKENDS.load_entry_points()
            assert loaded_rt == ["mock_ext_rt"]
            assert RUNTIME_BACKENDS.has("mock_ext_rt")
            assert RUNTIME_BACKENDS.get("mock_ext_rt") is _ExtRuntime
            assert any("broken_ep" in rec.message for rec in caplog.records)

            # Second call is completely idempotent
            assert RUNTIME_BACKENDS.load_entry_points() == []

            # discover_all_entry_points discovers remaining groups
            discovered = discover_all_entry_points()
            assert set(discovered.keys()) == set(ALL_REGISTRIES.keys())
            assert discovered["runtime_backends"] == []
            assert set(discovered["judges"]) == {"mock_ext_judge", "mock_self_judge"}
            assert JUDGES.get("mock_ext_judge") is _ExtJudge
            assert JUDGES.get("mock_self_judge") is _SelfRegisteredJudge

            # Re-running discover_all_entry_points stays idempotent
            discovered_again = discover_all_entry_points()
            assert all(val == [] for val in discovered_again.values())
    finally:
        RUNTIME_BACKENDS.unregister("mock_ext_rt")
        JUDGES.unregister("mock_ext_judge")
        JUDGES.unregister("mock_self_judge")


def test_load_entry_points_conflict_warns_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    reg: PluginRegistry[Any] = PluginRegistry("custom_test")

    class _Orig:
        plugin_name = "dup"

    class _Other:
        plugin_name = "dup"

    reg.register_class("dup", _Orig)
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda *, group=None: [_FakeEntryPoint("dup", _Other)],
    )

    with caplog.at_level(logging.WARNING):
        loaded = reg.load_entry_points()
    assert loaded == []
    assert reg.get("dup") is _Orig
    assert any("dup" in rec.message for rec in caplog.records)
