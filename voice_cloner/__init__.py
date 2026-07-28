"""Local voice cloning and long-form VO rendering on top of Qwen3-TTS."""

from .chunker import Chunk, chunk_script, estimate_duration
from .engine import DEFAULT_MODEL, SMALL_MODEL, SUPPORTED_LANGUAGES, VoiceClonerEngine

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "chunk_script",
    "estimate_duration",
    "VoiceClonerEngine",
    "DEFAULT_MODEL",
    "SMALL_MODEL",
    "SUPPORTED_LANGUAGES",
]
