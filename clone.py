#!/usr/bin/env python
"""Command-line VO rendering, for batch jobs and scripting.

    ./clone.py --ref my_voice.wav \
               --ref-text "exactly what I said in that clip" \
               --script script.txt \
               --out narration.wav
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import soundfile as sf

from voice_cloner.chunker import estimate_duration
from voice_cloner.engine import DEFAULT_MODEL, SMALL_MODEL, GenerationProgress, VoiceClonerEngine


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clone a voice and render a script to a WAV file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ref", required=True, help="Reference audio: file path, URL, or base64")
    parser.add_argument("--ref-text", required=True, help="Exact transcript of the reference audio")
    parser.add_argument("--script", help="Path to the script file (omit to read stdin)")
    parser.add_argument("--text", help="Inline text instead of --script")
    parser.add_argument("--out", default="output.wav", help="Output WAV path")
    parser.add_argument("--language", default="English")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"HF id or path (small: {SMALL_MODEL})")
    parser.add_argument("--device", default=None, help="auto | mps | cpu | cuda:0")
    parser.add_argument("--max-chars", type=int, default=220, help="Target characters per chunk")
    parser.add_argument("--sentence-pause", type=float, default=0.28)
    parser.add_argument("--paragraph-pause", type=float, default=0.62)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Set for reproducible takes")
    args = parser.parse_args()

    if args.text:
        script = args.text
    elif args.script:
        script = Path(args.script).read_text()
    elif not sys.stdin.isatty():
        script = sys.stdin.read()
    else:
        parser.error("Provide --script, --text, or pipe the script on stdin.")

    if not script.strip():
        parser.error("The script is empty.")

    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)

    engine = VoiceClonerEngine(model_name=args.model, device_preference=args.device)
    engine.load()

    print(f"Building voice prompt from {args.ref} …")
    prompt = engine.build_prompt("cli", args.ref, args.ref_text)

    print(f"Script: ~{estimate_duration(script):.0f}s of speech")

    def on_progress(p: GenerationProgress) -> None:
        rate = p.seconds_elapsed / max(p.index, 1)
        remaining = rate * (p.total - p.index)
        bar_width = 24
        filled = int(bar_width * p.index / p.total)
        bar = "█" * filled + "·" * (bar_width - filled)
        print(
            f"\r  [{bar}] {p.index}/{p.total}  ~{remaining:5.0f}s left  {p.text[:44]:<44}",
            end="",
            flush=True,
        )

    started = time.time()
    generate_kwargs = {}
    if args.temperature is not None:
        generate_kwargs["temperature"] = args.temperature

    take, sample_rate, chunks = engine.render_script(
        script=script,
        prompt=prompt,
        language=args.language,
        max_chars=args.max_chars,
        sentence_pause=args.sentence_pause,
        paragraph_pause=args.paragraph_pause,
        on_progress=on_progress,
        **generate_kwargs,
    )
    print()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, take, sample_rate, subtype="PCM_16")

    duration = len(take) / sample_rate
    elapsed = time.time() - started
    print(
        f"Wrote {out_path} — {duration:.1f}s of audio from {len(chunks)} chunks "
        f"in {elapsed:.0f}s ({elapsed / duration:.2f}x realtime)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
