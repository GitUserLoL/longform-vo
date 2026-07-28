"""Qwen3-TTS wrapper tuned for Apple Silicon and long-form narration.

The upstream examples assume CUDA + FlashAttention 2. Neither exists on a Mac,
so this module resolves the right device/dtype/attention combination, keeps the
model resident across requests, and caches the expensive per-voice clone prompt.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

# Let unimplemented MPS kernels fall back to CPU instead of hard-failing. This
# must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import audio as audio_utils  # noqa: E402
from .chunker import Chunk, chunk_script  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
SMALL_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

SUPPORTED_LANGUAGES = [
    "Auto", "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
]


@dataclass
class DeviceConfig:
    device: str
    dtype: torch.dtype
    attn_implementation: str

    @property
    def label(self) -> str:
        return f"{self.device} / {str(self.dtype).replace('torch.', '')} / {self.attn_implementation}"


def resolve_device(prefer: str | None = None) -> DeviceConfig:
    """Pick the best available backend.

    Apple Silicon runs through MPS in bfloat16 — the 1.7B model needs roughly
    3.5 GB of unified memory that way, versus ~7 GB in float32. FlashAttention 2
    is CUDA-only, so we use PyTorch's SDPA kernels instead.
    """
    if prefer and prefer != "auto":
        device = prefer
    elif torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        device = "cpu"

    if device.startswith("cuda"):
        return DeviceConfig(device, torch.bfloat16, "flash_attention_2")
    if device == "mps":
        return DeviceConfig(device, torch.bfloat16, "sdpa")
    # CPU kernels for bf16 are slow and patchy; float32 is the safe choice.
    return DeviceConfig("cpu", torch.float32, "sdpa")


@dataclass
class GenerationProgress:
    index: int
    total: int
    text: str
    seconds_elapsed: float


@dataclass
class VoiceClonerEngine:
    """Loads the model once and serves many generations."""

    model_name: str = DEFAULT_MODEL
    device_preference: str | None = None
    _model: object | None = field(default=None, repr=False)
    _config: DeviceConfig | None = field(default=None, repr=False)
    _prompt_cache: dict[str, object] = field(default_factory=dict, repr=False)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device_label(self) -> str:
        return self._config.label if self._config else "not loaded"

    def load(self, log: Callable[[str], None] = print) -> None:
        """Load weights onto the resolved device (downloads on first run)."""
        if self._model is not None:
            return

        from qwen_tts import Qwen3TTSModel

        config = resolve_device(self.device_preference)
        log(f"Loading {self.model_name} on {config.label} …")
        started = time.time()

        try:
            model = Qwen3TTSModel.from_pretrained(
                self.model_name,
                device_map=config.device,
                dtype=config.dtype,
                attn_implementation=config.attn_implementation,
            )
        except Exception as exc:  # noqa: BLE001 - surface the real cause, then retry safely
            if config.device != "mps":
                raise
            log(f"bfloat16/SDPA load failed on MPS ({exc}); retrying in float32/eager.")
            config = DeviceConfig("mps", torch.float32, "eager")
            model = Qwen3TTSModel.from_pretrained(
                self.model_name,
                device_map=config.device,
                dtype=config.dtype,
                attn_implementation=config.attn_implementation,
            )

        self._model = model
        self._config = config
        log(f"Model ready in {time.time() - started:.1f}s on {config.label}.")

    def unload(self) -> None:
        self._model = None
        self._prompt_cache.clear()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def build_prompt(
        self,
        voice_id: str,
        ref_audio: str,
        ref_text: str,
        x_vector_only: bool = False,
    ) -> object:
        """Extract and cache the speaker prompt for a voice profile.

        Feature extraction is the slow part of cloning, so it runs once per
        voice and is reused for every chunk of every take.
        """
        cache_key = f"{voice_id}:{x_vector_only}:{hash(ref_text)}"
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached

        assert self._model is not None, "call load() first"
        prompt = self._model.create_voice_clone_prompt(
            ref_audio=ref_audio,
            ref_text=ref_text,
            x_vector_only_mode=x_vector_only,
        )
        self._prompt_cache[cache_key] = prompt
        return prompt

    def invalidate_voice(self, voice_id: str) -> None:
        for key in [k for k in self._prompt_cache if k.startswith(f"{voice_id}:")]:
            self._prompt_cache.pop(key, None)

    def generate_chunks(
        self,
        chunks: Iterable[Chunk],
        prompt: object,
        language: str = "English",
        on_progress: Callable[[GenerationProgress], None] | None = None,
        **generate_kwargs,
    ) -> tuple[list[np.ndarray], int]:
        """Generate each chunk against a shared voice prompt.

        Chunks are generated one at a time rather than batched: batching pads
        every item to the longest sequence, which on unified memory costs more
        than it saves and makes progress reporting useless.
        """
        assert self._model is not None, "call load() first"
        chunks = list(chunks)
        waves: list[np.ndarray] = []
        sample_rate = 24000
        started = time.time()

        # We render offline, so hand the model the whole chunk at once rather
        # than letting it simulate streaming text arrival.
        generate_kwargs.setdefault("non_streaming_mode", True)
        # Long narration is where codec loops show up; a light penalty is cheap
        # insurance against a chunk degenerating into repeated phonemes.
        generate_kwargs.setdefault("repetition_penalty", 1.05)

        for index, chunk in enumerate(chunks):
            wavs, sample_rate = self._model.generate_voice_clone(
                text=chunk.text,
                language=language,
                voice_clone_prompt=prompt,
                **generate_kwargs,
            )
            waves.append(audio_utils.to_mono(np.asarray(wavs[0], dtype=np.float32)))
            if on_progress:
                on_progress(
                    GenerationProgress(
                        index=index + 1,
                        total=len(chunks),
                        text=chunk.text,
                        seconds_elapsed=time.time() - started,
                    )
                )

        return waves, sample_rate

    def render_script(
        self,
        script: str,
        prompt: object,
        language: str = "English",
        max_chars: int = 220,
        sentence_pause: float = 0.28,
        paragraph_pause: float = 0.62,
        on_progress: Callable[[GenerationProgress], None] | None = None,
        **generate_kwargs,
    ) -> tuple[np.ndarray, int, list[Chunk]]:
        """Full long-form path: chunk → generate → stitch."""
        chunks = chunk_script(
            script,
            max_chars=max_chars,
            sentence_pause=sentence_pause,
            paragraph_pause=paragraph_pause,
        )
        if not chunks:
            return np.zeros(0, dtype=np.float32), 24000, []

        waves, sample_rate = self.generate_chunks(
            chunks, prompt, language=language, on_progress=on_progress, **generate_kwargs
        )
        take = audio_utils.stitch(
            waves, [c.pause_after for c in chunks], sample_rate
        )
        return take, sample_rate, chunks
