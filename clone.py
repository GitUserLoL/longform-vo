#!/usr/bin/env python
"""Command-line VO rendering, for batch jobs and scripting.

Clone from a saved voice profile, including its emotional takes:

    ./clone.py --voice george-1a2b3c4d --script script.txt --out narration.wav

Or from a one-off reference clip:

    ./clone.py --ref my_voice.wav --ref-text "exactly what I said" \
               --text "Hello there." --out hello.wav

Preset speaker with a spoken-style instruction (no cloning):

    ./clone.py --speaker Ryan --instruct "Excited and fast" --script s.txt

Invent a voice from a description:

    ./clone.py --design "Gravelly older man, unhurried" --text "Once upon a time."
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import soundfile as sf

from voice_cloner import profiles as profile_store
from voice_cloner.chunker import estimate_duration, styles_used
from voice_cloner.engine import (
    DEFAULT_MODEL,
    SMALL_MODEL,
    GenerationProgress,
    VoiceClonerEngine,
    clean_sampling,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clone a voice and render a script to a WAV file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Emotion tags like [excited] in the script switch between a voice's takes.",
    )

    source = parser.add_argument_group("voice source (pick one)")
    source.add_argument("--voice", help="Saved profile id — uses all its emotional takes")
    source.add_argument("--ref", help="One-off reference audio: path, URL, or base64")
    source.add_argument("--ref-text", help="Exact transcript of --ref")
    source.add_argument("--speaker", help="Preset CustomVoice speaker (instruct-capable)")
    source.add_argument("--design", metavar="DESCRIPTION", help="Invent a voice from a description")
    source.add_argument("--list-voices", action="store_true", help="List saved profiles and exit")
    source.add_argument("--list-speakers", action="store_true", help="List preset speakers and exit")

    text = parser.add_argument_group("what to say")
    text.add_argument("--script", help="Path to the script file (omit to read stdin)")
    text.add_argument("--text", help="Inline text instead of --script")
    text.add_argument("--out", default="output.wav", help="Output WAV path")
    text.add_argument("--language", default="English")
    text.add_argument("--instruct", help="Spoken-style instruction (--speaker / --design only)")
    text.add_argument("--style", default="neutral", help="Starting style before any [tag]")

    shape = parser.add_argument_group("pacing")
    shape.add_argument("--max-chars", type=int, default=220, help="Target characters per chunk")
    shape.add_argument("--sentence-pause", type=float, default=0.28)
    shape.add_argument("--paragraph-pause", type=float, default=0.62)

    sampling = parser.add_argument_group("sampling")
    sampling.add_argument("--temperature", type=float, default=None)
    sampling.add_argument("--top-p", type=float, default=None)
    sampling.add_argument("--top-k", type=int, default=None)
    sampling.add_argument("--repetition-penalty", type=float, default=None)
    sampling.add_argument("--max-new-tokens", type=int, default=None)
    sampling.add_argument("--seed", type=int, default=None, help="Set for reproducible takes")

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--model", default=DEFAULT_MODEL, help=f"HF id or path (small: {SMALL_MODEL})")
    runtime.add_argument("--size", default="1.7B", choices=["1.7B", "0.6B"])
    runtime.add_argument("--device", default=None, help="auto | mps | cpu | cuda:0")
    return parser


def read_script(args, parser) -> str:
    if args.text:
        return args.text
    if args.script:
        return Path(args.script).read_text()
    if not sys.stdin.isatty():
        return sys.stdin.read()
    parser.error("Provide --script, --text, or pipe the script on stdin.")


def make_reporter():
    def on_progress(p: GenerationProgress) -> None:
        rate = p.seconds_elapsed / max(p.index, 1)
        remaining = rate * (p.total - p.index)
        width = 24
        filled = int(width * p.index / p.total)
        bar = "█" * filled + "·" * (width - filled)
        style = f" [{p.style}]" if p.style and p.style != "neutral" else ""
        print(
            f"\r  [{bar}] {p.index}/{p.total}{style}  ~{remaining:5.0f}s left  {p.text[:40]:<40}",
            end="",
            flush=True,
        )

    return on_progress


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_voices:
        for p in profile_store.list_profiles():
            styles = ", ".join(p.styles) or "no takes"
            print(f"{p.id:<28} {p.name:<28} styles: {styles}")
        return 0

    engine = VoiceClonerEngine(model_name=args.model, size=args.size, device_preference=args.device)

    if args.list_speakers:
        for name in engine.supported_speakers():
            print(name)
        return 0

    sampling = clean_sampling(
        {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": args.max_new_tokens,
        }
    )
    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    # ---------------------------------------------------------- design a voice
    if args.design:
        text = args.text or read_script(args, parser)
        print(f"Designing voice: {args.design}")
        wav, sample_rate = engine.design_voice(
            text=text, instruct=args.design, language=args.language, **sampling
        )
        sf.write(out_path, wav, sample_rate, subtype="PCM_16")
        print(f"Wrote {out_path} — {len(wav) / sample_rate:.1f}s in {time.time() - started:.0f}s.")
        return 0

    script = read_script(args, parser)
    if not script.strip():
        parser.error("The script is empty.")
    print(f"Script: ~{estimate_duration(script):.0f}s of speech")

    # ------------------------------------------------- preset speaker + instruct
    if args.speaker:
        take, sample_rate, chunks = engine.render_custom_voice(
            script=script,
            speaker=args.speaker,
            instruct=args.instruct,
            language=args.language,
            max_chars=args.max_chars,
            sentence_pause=args.sentence_pause,
            paragraph_pause=args.paragraph_pause,
            on_progress=make_reporter(),
            **sampling,
        )
    # ------------------------------------------------------------------- clone
    else:
        if args.voice:
            profile = profile_store.get_profile(args.voice)
            if not profile:
                parser.error(f"No saved voice with id {args.voice!r}. Try --list-voices.")
            wanted = styles_used(script, args.style)
            missing = [s for s in wanted if s not in profile.takes]
            if missing:
                print(f"  note: no take for {', '.join(missing)} — falling back to {profile.styles[0]}")
            prompts = engine.build_style_prompts(profile, styles=wanted)
        elif args.ref:
            if not args.ref_text:
                parser.error("--ref also needs --ref-text (the exact transcript).")
            print(f"Building voice prompt from {args.ref} …")
            prompts = {args.style: engine.build_prompt("cli", args.ref, args.ref_text, args.style)}
        else:
            parser.error("Provide one of --voice, --ref, --speaker, or --design.")

        if not prompts:
            parser.error("That voice has no usable reference takes.")

        take, sample_rate, chunks = engine.render_script(
            script=script,
            prompts=prompts,
            language=args.language,
            max_chars=args.max_chars,
            sentence_pause=args.sentence_pause,
            paragraph_pause=args.paragraph_pause,
            default_style=args.style,
            on_progress=make_reporter(),
            **sampling,
        )

    print()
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
