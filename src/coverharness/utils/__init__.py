"""CoverHarness v2.0 stateless utility layer (F0 and audio helpers)."""

from .audio import (
    apply_ltas_match,
    audio_artifact_from_file,
    compute_ltas_db,
    find_nearest_zero_crossing,
    free_cuda_cache,
    get_audio_duration,
    is_url,
    log_banner,
    resample_audio,
    resolve_ffmpeg,
    sanitize_filename,
    sha256_file,
)
from .f0 import _suppress_isolated_octave_glitches, estimate_vibrato, extract_f0_contour

__all__ = [
    # audio helpers
    "log_banner",
    "sanitize_filename",
    "is_url",
    "resolve_ffmpeg",
    "get_audio_duration",
    "free_cuda_cache",
    "sha256_file",
    "audio_artifact_from_file",
    "resample_audio",
    "find_nearest_zero_crossing",
    "compute_ltas_db",
    "apply_ltas_match",
    # f0 helpers
    "extract_f0_contour",
    "estimate_vibrato",
    "_suppress_isolated_octave_glitches",
]
