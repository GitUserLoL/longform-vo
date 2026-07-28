"""Qwen3-TTS wrapper tuned for Apple Silicon and long-form narration.

The upstream examples assume CUDA + FlashAttention 2. Neither exists on a Mac,
so this module resolves the right device/dtype/attention combination, keeps
models resident across requests, and caches the expensive per-voice prompts.

Three model variants are supported, because they have genuinely different
capabilities:

    base          clones a voice from a reference clip.  No `instruct`.
    customvoice   9 preset speakers, styled by a text instruction.
    voicedesign   invents a voice from a text description.

Emotion for a *cloned* voice therefore comes from the reference recording, not
from an instruction string — see `voice_cloner.profiles`. The instruct-driven
models are exposed for preset and designed voices, including the design →
clone workflow that turns a described voice into a reusable one.
"""

from __future__ import annotations

import gc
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
from .chunker import DEFAULT_STYLE, Chunk, chunk_script  # noqa: E402

MODELS: dict[str, dict[str, str]] = {
    "base": {"1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-Base"},
    "customvoice": {
        "1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "0.6B": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    },
    "voicedesign": {"1.7B": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"},
}

DEFAULT_MODEL = MODELS["base"]["1.7B"]
SMALL_MODEL = MODELS["base"]["0.6B"]

SUPPORTED_LANGUAGES = [
    "Auto", "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
]

#: Ready-made instructions for the instruct-capable models. Free text works
#: too — these exist so the UI has sensible starting points.
INSTRUCT_PRESETS: list[tuple[str, str]] = [
    ("Excited", "Speak with bright, high energy and genuine enthusiasm."),
    ("Warm", "Speak warmly and closely, as if smiling at a friend."),
    ("Serious", "Speak slowly and low, with weight and gravity."),
    ("Urgent", "Speak quickly and with pressure, like this matters right now."),
    ("Sad", "Speak quietly and heavily, with a downward, subdued tone."),
    ("Angry", "Speak with hard, forceful anger."),
    ("Calm narration", "Speak in an even, unhurried documentary narration style."),
    ("Whisper", "Speak in a soft, breathy near-whisper."),
]

#: The nine preset speakers the CustomVoice model ships with. Each can speak any
#: supported language, but sounds best in its native one.
CUSTOM_VOICE_SPEAKERS: list[dict[str, str]] = [
    {"name": "Ryan", "description": "Dynamic male voice with strong rhythmic drive.", "language": "English"},
    {"name": "Aiden", "description": "Sunny American male voice with a clear midrange.", "language": "English"},
    {"name": "Vivian", "description": "Bright, slightly edgy young female voice.", "language": "Chinese"},
    {"name": "Serena", "description": "Warm, gentle young female voice.", "language": "Chinese"},
    {"name": "Uncle_Fu", "description": "Seasoned male voice with a low, mellow timbre.", "language": "Chinese"},
    {"name": "Dylan", "description": "Youthful Beijing male voice, clear and natural.", "language": "Chinese (Beijing)"},
    {"name": "Eric", "description": "Lively Chengdu male voice, slightly husky.", "language": "Chinese (Sichuan)"},
    {"name": "Ono_Anna", "description": "Playful Japanese female voice, light and nimble.", "language": "Japanese"},
    {"name": "Sohee", "description": "Warm Korean female voice with rich emotion.", "language": "Korean"},
]

#: The model's own default is 8192 codec tokens — at 12 Hz that is 11 minutes of
#: audio for a single chunk. A chunk that never emits an end token will happily
#: run that long, which looks exactly like a hang. Cap it from the text length
#: instead, with generous headroom for slow delivery.
CHARS_PER_SECOND = 15.0
FRAMES_PER_SECOND = 12.0
RUNAWAY_HEADROOM = 3.0
MIN_NEW_TOKENS = 256
MAX_NEW_TOKENS = 2048


def token_budget(text: str) -> int:
    """A generation ceiling proportional to how much speech `text` should be."""
    expected_seconds = max(len(text), 1) / CHARS_PER_SECOND
    frames = expected_seconds * FRAMES_PER_SECOND * RUNAWAY_HEADROOM
    return int(min(max(frames, MIN_NEW_TOKENS), MAX_NEW_TOKENS))


#: ComfyUI-style generation controls, with the ranges that behave sensibly here.
SAMPLING_DEFAULTS: dict[str, float] = {
    "temperature": 0.9,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.05,
}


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


class GenerationCancelled(RuntimeError):
    """Raised when a render is stopped on request rather than by failure."""


@dataclass
class GenerationProgress:
    index: int
    total: int
    text: str
    style: str
    seconds_elapsed: float


def clean_sampling(params: dict | None) -> dict:
    """Drop unset values so the model's own defaults survive."""
    return {k: v for k, v in (params or {}).items() if v is not None}


@dataclass
class VoiceClonerEngine:
    """Loads models once and serves many generations."""

    model_name: str = DEFAULT_MODEL
    size: str = "1.7B"
    device_preference: str | None = None
    #: How many model variants may sit in memory at once. Each 1.7B variant is
    #: ~3.5 GB of weights plus working buffers, and unified memory is shared with
    #: everything else on the machine — two resident at once on 24 GB is enough
    #: to push the system into swap, at which point generation slows by orders of
    #: magnitude rather than failing outright. The modes are used one at a time,
    #: so evicting is nearly free: you pay a reload only when switching modes.
    max_resident_models: int = 1
    _models: dict[str, object] = field(default_factory=dict, repr=False)
    _config: DeviceConfig | None = field(default=None, repr=False)
    _prompt_cache: dict[str, object] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------ model access

    @property
    def is_loaded(self) -> bool:
        return bool(self._models)

    @property
    def device_label(self) -> str:
        return self._config.label if self._config else "not loaded"

    @property
    def loaded_kinds(self) -> list[str]:
        return sorted(self._models)

    def model_id(self, kind: str) -> str:
        """Resolve a kind to a Hugging Face id, honouring an explicit override."""
        if kind == "base" and self.model_name not in MODELS["base"].values():
            return self.model_name  # user pointed at a custom checkpoint
        variants = MODELS[kind]
        return variants.get(self.size) or next(iter(variants.values()))

    def load(self, kind: str = "base", log: Callable[[str], None] = print) -> object:
        """Load one model variant onto the resolved device (downloads on first use)."""
        if kind in self._models:
            return self._models[kind]
        if kind not in MODELS:
            raise ValueError(f"Unknown model kind {kind!r}; expected one of {sorted(MODELS)}.")

        from qwen_tts import Qwen3TTSModel

        # Make room before allocating, not after — loading a second model and
        # then freeing the first still peaks at both being resident.
        self._evict_for(kind, log)

        config = self._config or resolve_device(self.device_preference)
        model_id = self.model_id(kind)
        log(f"Loading {model_id} on {config.label} …")
        started = time.time()

        def _build(cfg: DeviceConfig):
            return Qwen3TTSModel.from_pretrained(
                model_id,
                device_map=cfg.device,
                dtype=cfg.dtype,
                attn_implementation=cfg.attn_implementation,
            )

        try:
            model = _build(config)
        except Exception as exc:  # noqa: BLE001 - surface the cause, then retry safely
            if config.device != "mps":
                raise
            log(f"bfloat16/SDPA load failed on MPS ({exc}); retrying in float32/eager.")
            config = DeviceConfig("mps", torch.float32, "eager")
            model = _build(config)

        self._models[kind] = model
        self._config = config
        log(f"{kind} ready in {time.time() - started:.1f}s on {config.label}.")
        return model

    def _evict_for(self, incoming: str, log: Callable[[str], None] = print) -> None:
        """Drop resident models so that loading `incoming` stays within budget."""
        if self.max_resident_models <= 0:
            return
        # Oldest first — dict preserves insertion order.
        for kind in [k for k in self._models if k != incoming]:
            if len(self._models) < self.max_resident_models:
                break
            log(f"Freeing {kind} to make room for {incoming}.")
            self.unload(kind)

    def unload(self, kind: str | None = None) -> None:
        """Free one model, or all of them, and drop dependent caches."""
        if kind is None:
            self._models.clear()
            self._prompt_cache.clear()
        else:
            self._models.pop(kind, None)
            if kind == "base":
                self._prompt_cache.clear()
        # Python frees the weights, but the allocator holds the device pages
        # until told otherwise, which defeats the point of evicting.
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def supported_speakers(self) -> list[dict[str, str]]:
        """Preset speakers offered by the CustomVoice model.

        Answered from the published roster unless that model is already
        resident — populating a dropdown is not worth triggering a 3.5 GB
        download and a cold load.
        """
        model = self._models.get("customvoice")
        if model is not None:
            try:
                names = list(model.get_supported_speakers())
                known = {s["name"]: s for s in CUSTOM_VOICE_SPEAKERS}
                return [known.get(n, {"name": n, "description": "", "language": ""}) for n in names]
            except Exception:  # noqa: BLE001 - never let a UI lookup break the request
                pass
        return CUSTOM_VOICE_SPEAKERS

    # ----------------------------------------------------------------- prompts

    def build_prompt(
        self,
        voice_id: str,
        ref_audio: str,
        ref_text: str,
        style: str = DEFAULT_STYLE,
        x_vector_only: bool = False,
    ) -> object:
        """Extract and cache the speaker prompt for one style of one voice.

        Feature extraction is the slow part of cloning, so it runs once per
        (voice, style) and is reused for every chunk of every take.
        """
        cache_key = f"{voice_id}:{style}:{x_vector_only}:{hash(ref_text)}"
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached

        model = self.load("base")
        prompt = model.create_voice_clone_prompt(
            ref_audio=ref_audio,
            ref_text=ref_text,
            x_vector_only_mode=x_vector_only,
        )
        self._prompt_cache[cache_key] = prompt
        return prompt

    def build_style_prompts(self, profile, styles: Iterable[str] | None = None) -> dict[str, object]:
        """Build one prompt per emotional take on a profile.

        Only the styles actually needed are built, so a script that never says
        `[excited]` does not pay to extract the excited reference.
        """
        wanted = set(styles) if styles is not None else set(profile.takes)
        prompts: dict[str, object] = {}
        for style in wanted:
            take = profile.take_for(style)
            if not take or not take.exists():
                continue
            prompts[style] = self.build_prompt(
                voice_id=profile.id,
                ref_audio=str(take.audio_file),
                ref_text=take.ref_text,
                style=take.style,
            )
        return prompts

    def invalidate_voice(self, voice_id: str) -> None:
        for key in [k for k in self._prompt_cache if k.startswith(f"{voice_id}:")]:
            self._prompt_cache.pop(key, None)

    # -------------------------------------------------------------- generation

    def generate_chunks(
        self,
        chunks: Iterable[Chunk],
        prompts: dict[str, object],
        language: str = "English",
        on_progress: Callable[[GenerationProgress], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        **generate_kwargs,
    ) -> tuple[list[np.ndarray], int]:
        """Generate each chunk against the prompt for its style.

        Chunks are generated one at a time rather than batched: batching pads
        every item to the longest sequence, which on unified memory costs more
        than it saves and makes progress reporting useless.
        """
        model = self.load("base")
        chunks = list(chunks)
        waves: list[np.ndarray] = []
        sample_rate = 24000
        started = time.time()

        # We render offline, so hand the model the whole chunk at once rather
        # than letting it simulate streaming text arrival.
        generate_kwargs.setdefault("non_streaming_mode", True)
        # Long narration is where codec loops show up; a light penalty is cheap
        # insurance against a chunk degenerating into repeated phonemes.
        generate_kwargs.setdefault("repetition_penalty", SAMPLING_DEFAULTS["repetition_penalty"])

        fallback = prompts.get(DEFAULT_STYLE) or next(iter(prompts.values()), None)
        if fallback is None:
            raise ValueError("No usable reference take for this voice.")

        for index, chunk in enumerate(chunks):
            if should_cancel and should_cancel():
                raise GenerationCancelled(f"Cancelled after chunk {index} of {len(chunks)}.")
            per_chunk = dict(generate_kwargs)
            per_chunk.setdefault("max_new_tokens", token_budget(chunk.text))
            wavs, sample_rate = model.generate_voice_clone(
                text=chunk.text,
                language=language,
                voice_clone_prompt=prompts.get(chunk.style, fallback),
                **per_chunk,
            )
            waves.append(audio_utils.to_mono(np.asarray(wavs[0], dtype=np.float32)))
            if on_progress:
                on_progress(
                    GenerationProgress(
                        index=index + 1,
                        total=len(chunks),
                        text=chunk.text,
                        style=chunk.style,
                        seconds_elapsed=time.time() - started,
                    )
                )

        return waves, sample_rate

    def render_script(
        self,
        script: str,
        prompts: dict[str, object],
        language: str = "English",
        max_chars: int = 220,
        sentence_pause: float = 0.28,
        paragraph_pause: float = 0.62,
        default_style: str = DEFAULT_STYLE,
        on_progress: Callable[[GenerationProgress], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        **generate_kwargs,
    ) -> tuple[np.ndarray, int, list[Chunk]]:
        """Full long-form path: chunk → generate per style → stitch."""
        chunks = chunk_script(
            script,
            max_chars=max_chars,
            sentence_pause=sentence_pause,
            paragraph_pause=paragraph_pause,
            default_style=default_style,
        )
        if not chunks:
            return np.zeros(0, dtype=np.float32), 24000, []

        waves, sample_rate = self.generate_chunks(
            chunks, prompts, language=language, on_progress=on_progress,
            should_cancel=should_cancel, **generate_kwargs
        )
        take = audio_utils.stitch(waves, [c.pause_after for c in chunks], sample_rate)
        return take, sample_rate, chunks

    # ------------------------------------------------- instruct-driven models

    def render_custom_voice(
        self,
        script: str,
        speaker: str,
        instruct: str | None = None,
        language: str = "English",
        max_chars: int = 220,
        sentence_pause: float = 0.28,
        paragraph_pause: float = 0.62,
        on_progress: Callable[[GenerationProgress], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        **generate_kwargs,
    ) -> tuple[np.ndarray, int, list[Chunk]]:
        """Long-form render with a preset speaker, styled by a text instruction.

        `[tag]` directions in the script become per-chunk instructions here,
        rather than selecting a reference take — this is the one path where an
        emotion really can be described in words.
        """
        model = self.load("customvoice")
        chunks = chunk_script(script, max_chars, sentence_pause, paragraph_pause)
        if not chunks:
            return np.zeros(0, dtype=np.float32), 24000, []

        generate_kwargs.setdefault("non_streaming_mode", True)
        generate_kwargs.setdefault("repetition_penalty", SAMPLING_DEFAULTS["repetition_penalty"])

        waves: list[np.ndarray] = []
        sample_rate = 24000
        started = time.time()

        for index, chunk in enumerate(chunks):
            if should_cancel and should_cancel():
                raise GenerationCancelled(f"Cancelled after chunk {index} of {len(chunks)}.")
            # A `[tag]` overrides the global instruction for that stretch.
            chunk_instruct = instruct
            if chunk.style and chunk.style != DEFAULT_STYLE:
                chunk_instruct = f"Speak in a {chunk.style.replace('-', ' ')} tone."

            per_chunk = dict(generate_kwargs)
            per_chunk.setdefault("max_new_tokens", token_budget(chunk.text))
            wavs, sample_rate = model.generate_custom_voice(
                text=chunk.text,
                language=language,
                speaker=speaker,
                instruct=chunk_instruct or None,
                **per_chunk,
            )
            waves.append(audio_utils.to_mono(np.asarray(wavs[0], dtype=np.float32)))
            if on_progress:
                on_progress(
                    GenerationProgress(index + 1, len(chunks), chunk.text, chunk.style,
                                       time.time() - started)
                )

        take = audio_utils.stitch(waves, [c.pause_after for c in chunks], sample_rate)
        return take, sample_rate, chunks

    def design_voice(
        self,
        text: str,
        instruct: str,
        language: str = "English",
        **generate_kwargs,
    ) -> tuple[np.ndarray, int]:
        """Invent a voice from a natural-language description.

        Useful on its own, and as step one of design → clone: the clip this
        returns can be registered as a voice take and reused like any other.
        """
        model = self.load("voicedesign")
        generate_kwargs.setdefault("non_streaming_mode", True)
        generate_kwargs.setdefault("max_new_tokens", token_budget(text))
        wavs, sample_rate = model.generate_voice_design(
            text=text, language=language, instruct=instruct, **generate_kwargs
        )
        return audio_utils.to_mono(np.asarray(wavs[0], dtype=np.float32)), sample_rate
