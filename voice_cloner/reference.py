"""Cut a usable reference clip out of a long recording.

The material people actually have is minutes of themselves talking plus a plain
transcript with no timestamps. Cloning wants 10-20 seconds and a transcript
matching that slice word for word.

Aligning the two needs no markers, forced alignment, or speech-recognition pass.
Two facts carry it: the transcript runs in the same order as the audio, and
sentence boundaries show up as pauses. So sentence position maps to time by
character count, and each cut is then snapped to a real pause in the waveform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import peak_normalize, rms_db, to_mono, trim_silence
from .chunker import split_sentences

#: Reference clips longer than this slow every chunk of every render without
#: improving the clone, because the reference is prepended as context each time.
IDEAL_SECONDS = 18.0
MIN_SECONDS = 8.0
MAX_USEFUL_SECONDS = 30.0


def find_pauses(
    wav: np.ndarray,
    sr: int,
    min_gap: float = 0.22,
    threshold_db: float = -38.0,
) -> list[tuple[float, float]]:
    """Locate silences, which in read speech land on sentence and clause breaks.

    Returns (centre, duration) pairs in seconds, ordered by time.
    """
    frame = max(1, int(sr * 0.01))
    usable = len(wav) // frame * frame
    if usable == 0:
        return []
    rms = np.sqrt(np.mean(wav[:usable].reshape(-1, frame) ** 2, axis=1) + 1e-12)
    peak = float(np.max(np.abs(wav))) or 1.0
    quiet = rms <= peak * (10.0 ** (threshold_db / 20.0))

    pauses: list[tuple[float, float]] = []
    run_start: int | None = None
    for i, is_quiet in enumerate(np.append(quiet, False)):
        if is_quiet and run_start is None:
            run_start = i
        elif not is_quiet and run_start is not None:
            duration = (i - run_start) * 0.01
            if duration >= min_gap:
                pauses.append(((run_start + i) / 2 * 0.01, duration))
            run_start = None
    return pauses


def snap(time_s: float, pauses: list[tuple[float, float]], tolerance: float = 1.6) -> float:
    """Move a time estimate to the nearest real pause, if one is close enough."""
    candidates = [(abs(c - time_s), c) for c, _ in pauses if abs(c - time_s) <= tolerance]
    return min(candidates)[1] if candidates else time_s


def speech_bounds(wav: np.ndarray, sr: int, threshold_db: float = -45.0) -> tuple[float, float]:
    """Where speech actually starts and ends, ignoring lead-in and trailing room.

    Mapping transcript position to time assumes the clock starts when talking
    does; counting a long silent lead-in would skew every estimate after it.
    """
    frame = max(1, int(sr * 0.01))
    usable = len(wav) // frame * frame
    if usable == 0:
        return 0.0, len(wav) / sr
    rms = np.sqrt(np.mean(wav[:usable].reshape(-1, frame) ** 2, axis=1) + 1e-12)
    peak = float(np.max(np.abs(wav)))
    if peak <= 0:
        return 0.0, len(wav) / sr

    loud = np.flatnonzero(rms > peak * (10.0 ** (threshold_db / 20.0)))
    if loud.size == 0:
        return 0.0, len(wav) / sr
    return loud[0] * frame / sr, min((loud[-1] + 1) * frame / sr, len(wav) / sr)


@dataclass
class Slice:
    """One candidate reference clip and the transcript that belongs to it."""

    first_sentence: int  # 1-based, inclusive
    last_sentence: int  # 1-based, inclusive
    start: float
    end: float
    duration: float
    transcript: str
    level_db: float
    warning: str = ""


class ReferenceRecording:
    """A long recording plus its transcript, ready to be sliced."""

    def __init__(self, wav: np.ndarray, sr: int, transcript: str):
        self.wav = to_mono(np.asarray(wav, dtype=np.float32))
        self.sr = sr
        self.sentences = split_sentences(" ".join(transcript.split()))
        self.pauses = find_pauses(self.wav, sr)
        self.speech_start, self.speech_end = speech_bounds(self.wav, sr)

        lengths = [len(s) for s in self.sentences] or [1]
        self.cumulative = np.cumsum([0] + lengths)
        self.total_chars = max(int(self.cumulative[-1]), 1)
        self.span = max(self.speech_end - self.speech_start, 1e-6)

    @property
    def total_seconds(self) -> float:
        return len(self.wav) / self.sr

    def char_to_time(self, char_index: int) -> float:
        return self.speech_start + self.span * (char_index / self.total_chars)

    def time_to_sentence(self, t: float) -> int:
        """0-based index of the sentence in progress at time `t`."""
        chars = (t - self.speech_start) / self.span * self.total_chars
        return int(np.clip(np.searchsorted(self.cumulative, chars) - 1, 0, len(self.sentences) - 1))

    def propose(self, seconds: float = IDEAL_SECONDS, start: float | None = None) -> Slice:
        """Pick a sensible default window.

        Openings tend to carry throat-clearing and an unsettled voice, so the
        default skips the first couple of seconds of speech.
        """
        if not self.sentences:
            return self.slice_sentences(1, 1)
        begin = start if start is not None else min(
            self.speech_start + 2.0, max(self.total_seconds - seconds, 0.0)
        )
        first = self.time_to_sentence(begin)
        last = first
        while last + 1 < len(self.sentences):
            span = self.char_to_time(self.cumulative[last + 2]) - self.char_to_time(self.cumulative[first])
            if span > seconds:
                break
            last += 1
        return self.slice_sentences(first + 1, last + 1)

    def slice_sentences(self, first: int, last: int) -> Slice:
        """Build the clip covering 1-based sentences `first`..`last` inclusive."""
        if not self.sentences:
            return Slice(1, 1, 0.0, self.total_seconds, self.total_seconds, "", -120.0,
                         "The transcript is empty.")

        lo = int(np.clip(first - 1, 0, len(self.sentences) - 1))
        hi = int(np.clip(last - 1, lo, len(self.sentences) - 1))

        start = snap(self.char_to_time(self.cumulative[lo]), self.pauses)
        end = snap(self.char_to_time(self.cumulative[hi + 1]), self.pauses)
        start = max(0.0, min(start, self.total_seconds))
        end = max(start + 0.5, min(end, self.total_seconds))

        audio = self.render_slice(start, end)
        duration = len(audio) / self.sr

        warning = ""
        if duration < MIN_SECONDS:
            warning = f"Only {duration:.1f}s — add more sentences; 10-20s clones best."
        elif duration > MAX_USEFUL_SECONDS:
            warning = (
                f"{duration:.1f}s is longer than needed. The reference is prepended to "
                "every chunk, so this slows each render without improving the clone."
            )

        return Slice(
            first_sentence=lo + 1,
            last_sentence=hi + 1,
            start=start,
            end=end,
            duration=duration,
            transcript=" ".join(self.sentences[lo:hi + 1]),
            level_db=rms_db(audio),
            warning=warning,
        )

    def render_slice(self, start: float, end: float) -> np.ndarray:
        """The actual audio for a time window, trimmed and levelled."""
        clip = self.wav[int(start * self.sr):int(end * self.sr)]
        if clip.size == 0:
            return clip
        return peak_normalize(trim_silence(clip, self.sr, keep_ms=60), target_db=-3.0)
