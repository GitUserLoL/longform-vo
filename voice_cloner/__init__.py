"""Local voice cloning and long-form VO rendering on top of Qwen3-TTS."""

from .chunker import DEFAULT_STYLE, Chunk, chunk_script, estimate_duration, styles_used
from .engine import (
    DEFAULT_MODEL,
    INSTRUCT_PRESETS,
    MODELS,
    SAMPLING_DEFAULTS,
    SMALL_MODEL,
    SUPPORTED_LANGUAGES,
    VoiceClonerEngine,
)

__version__ = "0.2.0"

__all__ = [
    "Chunk",
    "chunk_script",
    "estimate_duration",
    "styles_used",
    "DEFAULT_STYLE",
    "VoiceClonerEngine",
    "MODELS",
    "DEFAULT_MODEL",
    "SMALL_MODEL",
    "SUPPORTED_LANGUAGES",
    "INSTRUCT_PRESETS",
    "SAMPLING_DEFAULTS",
]
