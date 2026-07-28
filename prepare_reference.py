#!/usr/bin/env python
"""Cut a clean reference clip out of a long recording, with a matching transcript.

The same job the web UI's "Long recording" tab does, for scripting and batches.

    ./prepare_reference.py --audio me.m4a --transcript me.txt

Then listen to the clip it writes and read the transcript it prints. If they
match, you have a reference. If they drift, nudge it with --sentences.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf

from voice_cloner.reference import IDEAL_SECONDS, ReferenceRecording

# Re-exported so `from prepare_reference import find_pauses` keeps working.
from voice_cloner.reference import find_pauses, snap, speech_bounds  # noqa: F401


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Slice a reference clip and its transcript out of a longer recording.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--audio", required=True, help="Your recording (wav/mp3/m4a/flac)")
    parser.add_argument("--transcript", required=True, help="Plain transcript file, no timestamps")
    parser.add_argument("--out", default="voices/reference.wav",
                        help="Where to write the clip (voices/ is git-ignored)")
    parser.add_argument("--seconds", type=float, default=IDEAL_SECONDS, help="Target clip length")
    parser.add_argument("--start", type=float, default=None,
                        help="Start here (seconds) instead of auto-picking")
    parser.add_argument("--sentences", default=None, metavar="A-B",
                        help="Use transcript sentences A to B (1-based) and find their audio")
    parser.add_argument("--list-sentences", action="store_true",
                        help="Number the transcript sentences and exit")
    args = parser.parse_args()

    text = Path(args.transcript).read_text().strip()
    if not text:
        print("The transcript is empty.", file=sys.stderr)
        return 1

    if args.list_sentences:
        from voice_cloner.chunker import split_sentences

        for i, sentence in enumerate(split_sentences(" ".join(text.split())), 1):
            print(f"{i:>3}. {sentence}")
        return 0

    import librosa

    wav, sr = librosa.load(args.audio, sr=None, mono=True)
    recording = ReferenceRecording(wav, sr, text)

    if args.sentences:
        try:
            lo, hi = (int(x) for x in args.sentences.split("-"))
        except ValueError:
            print("--sentences wants a range like 2-5", file=sys.stderr)
            return 1
        chosen = recording.slice_sentences(lo, hi)
    else:
        chosen = recording.propose(seconds=args.seconds, start=args.start)

    audio = recording.render_slice(chosen.start, chosen.end)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, audio, sr, subtype="PCM_16")

    transcript_path = out_path.with_suffix(".txt")
    transcript_path.write_text(chosen.transcript + "\n")

    print(f"Recording   {recording.total_seconds:.1f}s, speech from "
          f"{recording.speech_start:.1f}s to {recording.speech_end:.1f}s")
    print(f"Sentences   {len(recording.sentences)} total, using "
          f"{chosen.first_sentence}-{chosen.last_sentence}")
    print(f"Pauses      {len(recording.pauses)} detected (used to snap the cut points)")
    print(f"Clip        {chosen.start:.1f}s → {chosen.end:.1f}s ({chosen.duration:.1f}s trimmed)")
    print(f"Level       {chosen.level_db:.1f} dBFS RMS")
    print()
    print(f"Wrote {out_path}")
    print(f"Wrote {transcript_path}")
    print()
    print("Transcript for this clip:")
    print(f"  {chosen.transcript}")
    print()
    if chosen.warning:
        print(f"! {chosen.warning}")
    print("Play the clip and read along. If the words drift, adjust with --sentences A-B")
    print("(run --list-sentences to see the numbering).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
