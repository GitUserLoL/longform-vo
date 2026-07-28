#!/usr/bin/env python
"""Cut a clean reference clip out of a long recording, with a matching transcript.

You usually have the wrong shape of material for cloning: several minutes of
yourself talking, and a plain transcript with no timestamps. Cloning wants
10-20 seconds and a transcript that matches that slice word for word.

This finds a good window and works out which sentences fall inside it, without
needing markers, forced alignment, or a speech-recognition pass. It relies on
two facts: the transcript is in the same order as the audio, and sentence
boundaries show up as pauses.

    ./prepare_reference.py --audio me.m4a --transcript me.txt

Then listen to the clip it writes and read the transcript it prints. If they
match, you have a reference. If they drift, nudge it with --start or --sentences.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_cloner.audio import peak_normalize, rms_db, to_mono, trim_silence  # noqa: F401
from voice_cloner.chunker import split_sentences


def find_pauses(wav: np.ndarray, sr: int, min_gap: float = 0.22, threshold_db: float = -38.0):
    """Locate silences, which in read speech land on sentence and clause breaks.

    Returns (centre, duration) pairs in seconds, longest-pause-friendly ordering
    preserved by time.
    """
    frame = max(1, int(sr * 0.01))
    usable = len(wav) // frame * frame
    frames = wav[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak = float(np.max(np.abs(wav))) or 1.0
    quiet = rms <= peak * (10.0 ** (threshold_db / 20.0))

    pauses = []
    run_start = None
    for i, is_quiet in enumerate(np.append(quiet, False)):
        if is_quiet and run_start is None:
            run_start = i
        elif not is_quiet and run_start is not None:
            duration = (i - run_start) * 0.01
            if duration >= min_gap:
                pauses.append(((run_start + i) / 2 * 0.01, duration))
            run_start = None
    return pauses


def snap(time_s: float, pauses, tolerance: float = 1.6) -> float:
    """Move a time estimate to the nearest real pause, if one is close enough."""
    candidates = [(abs(c - time_s), c) for c, _ in pauses if abs(c - time_s) <= tolerance]
    return min(candidates)[1] if candidates else time_s


def speech_bounds(wav: np.ndarray, sr: int, threshold_db: float = -45.0) -> tuple[float, float]:
    """Where speech actually starts and ends, ignoring lead-in and trailing room.

    Mapping transcript position to time assumes the clock starts when talking
    does; counting a long silent lead-in would skew every estimate later.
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Slice a reference clip and its transcript out of a longer recording.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio", required=True, help="Your recording (wav/mp3/m4a/flac)")
    parser.add_argument("--transcript", required=True, help="Plain transcript file, no timestamps")
    parser.add_argument("--out", default="voices/reference.wav",
                        help="Where to write the clip (voices/ is git-ignored)")
    parser.add_argument("--seconds", type=float, default=18.0, help="Target clip length")
    parser.add_argument("--start", type=float, default=None,
                        help="Start here (seconds) instead of auto-picking")
    parser.add_argument("--sentences", default=None, metavar="A-B",
                        help="Use transcript sentences A to B (1-based) and find their audio")
    parser.add_argument("--list-sentences", action="store_true",
                        help="Number the transcript sentences and exit")
    args = parser.parse_args()

    text = Path(args.transcript).read_text().strip()
    sentences = split_sentences(" ".join(text.split()))
    if not sentences:
        print("The transcript is empty.", file=sys.stderr)
        return 1

    if args.list_sentences:
        for i, s in enumerate(sentences, 1):
            print(f"{i:>3}. {s}")
        return 0

    import librosa

    wav, sr = librosa.load(args.audio, sr=None, mono=True)
    wav = to_mono(np.asarray(wav, dtype=np.float32))
    total = len(wav) / sr
    pauses = find_pauses(wav, sr)
    speech_start, speech_end = speech_bounds(wav, sr)

    # Characters are a better clock than words: they track syllables more closely.
    lengths = [len(s) for s in sentences]
    cumulative = np.cumsum([0] + lengths)
    total_chars = cumulative[-1]
    speech_span = max(speech_end - speech_start, 1e-6)

    def char_to_time(char_index: int) -> float:
        return speech_start + speech_span * (char_index / total_chars)

    def time_to_sentence(t: float) -> int:
        """Index of the sentence in progress at time t."""
        chars = (t - speech_start) / speech_span * total_chars
        return int(np.clip(np.searchsorted(cumulative, chars) - 1, 0, len(sentences) - 1))

    # ------------------------------------------------ decide which sentences
    if args.sentences:
        try:
            lo_s, hi_s = (int(x) for x in args.sentences.split("-"))
        except ValueError:
            print("--sentences wants a range like 2-5", file=sys.stderr)
            return 1
        first, last = max(1, lo_s) - 1, min(len(sentences), hi_s) - 1
    else:
        # Skip the first couple of seconds — openings tend to carry throat-clearing
        # and an unsettled voice.
        begin = args.start if args.start is not None else min(speech_start + 2.0, max(total - args.seconds, 0))
        first = time_to_sentence(begin)
        last = first
        while last + 1 < len(sentences):
            span = char_to_time(cumulative[last + 2]) - char_to_time(cumulative[first])
            if span > args.seconds:
                break
            last += 1

    start_t = snap(char_to_time(cumulative[first]), pauses)
    end_t = snap(char_to_time(cumulative[last + 1]), pauses)
    start_t = max(0.0, min(start_t, total))
    end_t = max(start_t + 1.0, min(end_t, total))

    clip = wav[int(start_t * sr):int(end_t * sr)]
    clip = peak_normalize(trim_silence(clip, sr, keep_ms=60), target_db=-3.0)
    duration = len(clip) / sr

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, clip, sr, subtype="PCM_16")

    chosen = " ".join(sentences[first:last + 1])
    transcript_path = out_path.with_suffix(".txt")
    transcript_path.write_text(chosen + "\n")

    print(f"Recording   {total:.1f}s, speech from {speech_start:.1f}s to {speech_end:.1f}s")
    print(f"Sentences   {len(sentences)} total, using {first + 1}-{last + 1}")
    print(f"Pauses      {len(pauses)} detected (used to snap the cut points)")
    print(f"Clip        {start_t:.1f}s → {end_t:.1f}s  ({duration:.1f}s after trimming)")
    print(f"Level       {rms_db(clip):.1f} dBFS RMS")
    print()
    print(f"Wrote {out_path}")
    print(f"Wrote {transcript_path}")
    print()
    print("Transcript for this clip:")
    print(f"  {chosen}")
    print()

    if duration < 8:
        print("! Short for a reference. Raise --seconds.")
    elif duration > 30:
        print("! Longer than needed. Every generation carries this as context; lower --seconds.")
    print("Play the clip and read along. If the words drift, adjust with --sentences A-B")
    print("(run --list-sentences to see the numbering).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
