"""Audio post-processing for stitching generated chunks into one take.

Each chunk comes back from the model with its own leading/trailing silence and
its own loudness. Left alone, a stitched take has uneven gaps and audible level
jumps at every join. These helpers trim, level-match, and crossfade the seams.
"""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf


def to_mono(wav: np.ndarray) -> np.ndarray:
    """Collapse any channel layout to a 1-D float32 array."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        # soundfile/torch may hand back (channels, n) or (n, channels).
        wav = wav.mean(axis=0) if wav.shape[0] < wav.shape[-1] else wav.mean(axis=-1)
    return wav


def trim_silence(
    wav: np.ndarray,
    sample_rate: int,
    threshold_db: float = -45.0,
    keep_ms: float = 40.0,
) -> np.ndarray:
    """Strip near-silence from both ends, leaving a short natural cushion.

    The cushion matters: trimming hard to the first sample of speech clips
    plosives and makes the join sound abrupt.
    """
    wav = to_mono(wav)
    if wav.size == 0:
        return wav

    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav

    # Frame-wise RMS at ~10 ms resolution.
    frame = max(1, int(sample_rate * 0.01))
    padded = np.pad(wav, (0, (-len(wav)) % frame))
    frames = padded.reshape(-1, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    threshold = peak * (10.0 ** (threshold_db / 20.0))

    loud = np.nonzero(rms > threshold)[0]
    if loud.size == 0:
        return wav

    keep = int(sample_rate * keep_ms / 1000.0)
    start = max(0, loud[0] * frame - keep)
    end = min(len(wav), (loud[-1] + 1) * frame + keep)
    return wav[start:end]


def rms_db(wav: np.ndarray) -> float:
    """Signal RMS in dBFS; -inf-safe."""
    wav = to_mono(wav)
    if wav.size == 0:
        return -120.0
    value = float(np.sqrt(np.mean(wav**2)))
    return 20.0 * np.log10(max(value, 1e-9))


def match_loudness(chunks: list[np.ndarray], target_db: float | None = None) -> list[np.ndarray]:
    """Level chunks to a common RMS so the take doesn't breathe between joins.

    The target defaults to the median chunk level, which keeps the result close
    to what the model actually produced instead of pushing everything up.
    """
    levels = [rms_db(c) for c in chunks]
    speaking = [lvl for lvl in levels if lvl > -60.0]
    if not speaking:
        return chunks
    target = target_db if target_db is not None else float(np.median(speaking))

    out: list[np.ndarray] = []
    for chunk, level in zip(chunks, levels):
        if level <= -60.0:
            out.append(chunk)
            continue
        gain = 10.0 ** ((target - level) / 20.0)
        # Clamp so one quiet chunk can't be blown up into distortion.
        gain = float(np.clip(gain, 0.5, 2.0))
        out.append(chunk * gain)
    return out


def apply_edge_fade(wav: np.ndarray, sample_rate: int, ms: float = 8.0) -> np.ndarray:
    """Short fade in/out to kill the click at a splice point."""
    wav = to_mono(wav).copy()
    n = min(int(sample_rate * ms / 1000.0), len(wav) // 2)
    if n <= 0:
        return wav
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    wav[:n] *= ramp
    wav[-n:] *= ramp[::-1]
    return wav


def peak_normalize(wav: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """Scale so the loudest sample sits at `target_db`, with a hard safety clip."""
    wav = to_mono(wav)
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return wav
    target = 10.0 ** (target_db / 20.0)
    return np.clip(wav * (target / peak), -1.0, 1.0)


def stitch(
    chunks: list[np.ndarray],
    pauses: list[float],
    sample_rate: int,
    *,
    trim: bool = True,
    level_match: bool = True,
    normalize: bool = True,
    lead_in_ms: float = 120.0,
    tail_ms: float = 220.0,
) -> np.ndarray:
    """Join generated chunks into a single continuous take.

    `pauses[i]` is the silence in seconds inserted after `chunks[i]`.
    """
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    processed = [to_mono(c) for c in chunks]
    if trim:
        processed = [trim_silence(c, sample_rate) for c in processed]
    if level_match:
        processed = match_loudness(processed)
    processed = [apply_edge_fade(c, sample_rate) for c in processed]

    segments: list[np.ndarray] = [np.zeros(int(sample_rate * lead_in_ms / 1000.0), dtype=np.float32)]
    for i, chunk in enumerate(processed):
        segments.append(chunk)
        pause = pauses[i] if i < len(pauses) else 0.0
        if pause > 0:
            segments.append(np.zeros(int(sample_rate * pause), dtype=np.float32))
    segments.append(np.zeros(int(sample_rate * tail_ms / 1000.0), dtype=np.float32))

    take = np.concatenate(segments).astype(np.float32)
    return peak_normalize(take) if normalize else np.clip(take, -1.0, 1.0)


def encode_wav(wav: np.ndarray, sample_rate: int, subtype: str = "PCM_16") -> bytes:
    """Serialize to WAV bytes for HTTP delivery."""
    buffer = io.BytesIO()
    sf.write(buffer, to_mono(wav), sample_rate, format="WAV", subtype=subtype)
    return buffer.getvalue()
