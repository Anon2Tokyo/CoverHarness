from typing import Any, Dict

from ..schema.manifest import AuditScoreCard
from .legacy_info_only import AudioboxMixAuditor, SingMosAuditor, Utmos22Auditor
from .mix_auditor import MixReferenceAuditor
from .pitch_auditor import PitchF0Auditor
from .roughness_auditor import VocalRoughnessAuditor
from .separation_auditor import SeparationAuditor
from .similarity_auditor import PostDspSpeakerSimilarityAuditor, SpeakerSimilarityAuditor
from .vocal_auditor import VocalArtifactAuditor

_INFO_ONLY_AUDITOR_NAMES = frozenset({"audiobox_mix_auditor", "singmos_auditor", "utmos22_auditor"})


def _span_count(value: Any) -> int:
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, (int, float)):
        return int(value)
    return 0


def aggregate_six_gate_scorecard(reports: Dict[str, Dict[str, Any]]) -> AuditScoreCard:
    """从 6 项硬排雷门禁报告字典聚合生成 AuditScoreCard（自动忽略 info_only 报告）。"""
    sim_metrics = ((reports.get("speaker_similarity_auditor") or {}).get("metrics")) or {}
    pitch_metrics = ((reports.get("pitch_f0_auditor") or {}).get("metrics")) or {}
    rough_metrics = ((reports.get("vocal_roughness_auditor") or {}).get("metrics")) or {}
    vocal_metrics = ((reports.get("vocal_artifact_auditor") or {}).get("metrics")) or {}

    speaker_similarity = float(
        sim_metrics.get("overall_cosine_similarity", sim_metrics.get("speaker_similarity", 0.0)) or 0.0
    )
    f0_rmse_cents = float(
        pitch_metrics.get("pitch_rmse_cents", pitch_metrics.get("f0_rmse_cents", 0.0)) or 0.0
    )
    octave_jump_spans = _span_count(pitch_metrics.get("octave_jump_spans", 0))
    roughness_bad_spans = _span_count(
        rough_metrics.get("bad_spans", rough_metrics.get("roughness_bad_spans", 0))
    )
    sibilance_crest_db = float(
        vocal_metrics.get("sibilance_6k_9k_crest_db", vocal_metrics.get("sibilance_crest_db", -90.0))
        if vocal_metrics.get("sibilance_6k_9k_crest_db", vocal_metrics.get("sibilance_crest_db")) is not None
        else -90.0
    )
    silence_leak_rms_db = float(
        vocal_metrics.get("silence_leak_rms_db", -90.0)
        if vocal_metrics.get("silence_leak_rms_db") is not None
        else -90.0
    )

    passed = True
    for name, rep in reports.items():
        if not isinstance(rep, dict):
            continue
        if rep.get("info_only") or name in _INFO_ONLY_AUDITOR_NAMES:
            continue
        if not bool(rep.get("passed", True)):
            passed = False
            break

    return AuditScoreCard(
        speaker_similarity=speaker_similarity,
        f0_rmse_cents=f0_rmse_cents,
        octave_jump_spans=octave_jump_spans,
        roughness_bad_spans=roughness_bad_spans,
        sibilance_crest_db=sibilance_crest_db,
        silence_leak_rms_db=silence_leak_rms_db,
        passed=passed,
    )


__all__ = [
    "VocalArtifactAuditor",
    "VocalRoughnessAuditor",
    "PitchF0Auditor",
    "SeparationAuditor",
    "SpeakerSimilarityAuditor",
    "PostDspSpeakerSimilarityAuditor",
    "MixReferenceAuditor",
    "AudioboxMixAuditor",
    "SingMosAuditor",
    "Utmos22Auditor",
    "aggregate_six_gate_scorecard",
]
