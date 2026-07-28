# Voice Cloner

A local voice-cloning studio for **long-form voiceover**, built on
[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS). Record 10–20 seconds of
yourself, paste a script, get a continuous 1–2 minute VO take back as a WAV.

Everything runs on your own machine. No API keys, no uploads, no per-character
billing.

```
┌─ reference clip + transcript ──┐
│  "The quick brown fox…"        │──▶ speaker prompt (built once, cached)
└────────────────────────────────┘             │
                                               ▼
┌─ your script ──────────────────┐    ┌─ chunk → generate → stitch ─┐
│  Paragraph one. Two sentences. │───▶│  trim · level-match · fade  │──▶ take.wav
│                                │    │  sentence + paragraph gaps  │
│  Paragraph two…                │    └─────────────────────────────┘
└────────────────────────────────┘
```

## Why not just call the model directly?

Qwen3-TTS is excellent per-utterance, but a 1–2 minute script handed to it in
one call drifts in pitch and pace, and sometimes loops. This project handles the
long-form problem specifically:

- **Sentence-aware chunking** — splits on sentence boundaries (never mid-clause),
  packing short sentences together so you get fewer, longer, more natural chunks.
- **A cached speaker prompt** — reference features are extracted once per voice,
  not once per chunk, so the timbre stays locked across the whole take and the
  per-chunk cost drops.
- **Seam repair** — each chunk is trimmed of its own leading/trailing silence,
  RMS-matched to the median chunk so the level doesn't breathe, and edge-faded so
  the joins don't click.
- **Deliberate pacing** — sentence gaps and paragraph gaps are separate, tunable
  values. Blank lines in your script become the longer pause.

## Requirements

| | |
|---|---|
| **OS** | macOS 13+ (Apple Silicon), or Linux with an NVIDIA GPU |
| **Memory** | 16 GB unified / 8 GB VRAM minimum. 24 GB is comfortable |
| **Disk** | ~8 GB (≈2 GB dependencies, ~3.5 GB model weights) |
| **Python** | 3.10–3.13 |

Apple Silicon runs through PyTorch **MPS** in bfloat16. FlashAttention 2 is
CUDA-only, so SDPA kernels are used instead — this is handled automatically.

## Setup

```bash
git clone https://github.com/<you>/voice-cloner.git
cd voice-cloner
./setup.sh
```

`setup.sh` creates `.venv`, installs dependencies (~2 GB of PyTorch), and
installs the SoX binary via Homebrew if it's missing. Model weights download
automatically the first time you render.

## Use the web UI

```bash
./run.sh
```

Open **http://127.0.0.1:8765**.

1. **Create a voice.** Click *+ New voice*. The app shows you a passage to read
   aloud and pre-fills the transcript to match — this matters, because cloning
   quality depends on the transcript matching the recording word for word. Or
   switch to *Upload* and bring your own clip (then type its transcript yourself).
2. **Paste your script.** Blank lines between paragraphs become longer pauses.
   The word counter estimates the finished runtime.
3. **Render.** *Quick test* does a short single-chunk sample to check the voice
   before you commit; *Render VO* does the full take. Progress is per-chunk with
   a time estimate.

Renders land in `outputs/` and are listed in the UI.

> Microphone recording needs a secure context. `127.0.0.1` counts as secure, so
> it works out of the box. If you serve this to another machine on your network,
> the browser will block the mic unless you add HTTPS.

### Recording a good reference

The reference clip is the single biggest lever on output quality.

- **10–20 seconds.** Three is the documented minimum, but it shows.
- **Read the way you want the output to sound.** The clone copies pace, energy,
  and mood, not just timbre. A flat reference gives a flat read.
- **One speaker, no music, no reverb.** Close mic, quiet room.
- **Transcribe it exactly** — every word, including stumbles if you kept them.

## Use the CLI

For batch jobs and scripting:

```bash
./clone.py \
  --ref voices/my-voice.wav \
  --ref-text "The quick brown fox jumps over the lazy dog." \
  --script script.txt \
  --out narration.wav
```

Reads stdin when `--script` is omitted, so it pipelines:

```bash
cat chapter-*.txt | ./clone.py --ref ref.wav --ref-text "…" --out audiobook.wav
```

Useful flags: `--language`, `--max-chars`, `--sentence-pause`,
`--paragraph-pause`, `--temperature`, `--seed` (for reproducible takes),
`--model` (swap in the 0.6B model for ~2× speed at some quality cost),
`--device` (`mps` / `cpu` / `cuda:0`).

## Use it as a library

```python
from voice_cloner import VoiceClonerEngine

engine = VoiceClonerEngine()
engine.load()

prompt = engine.build_prompt("me", "ref.wav", "Exact transcript of ref.wav.")
take, sample_rate, chunks = engine.render_script(
    script=open("script.txt").read(),
    prompt=prompt,
    language="English",
)
```

## Tuning

| Setting | Default | Raise it when | Lower it when |
|---|---|---|---|
| Chunk size | 220 chars | The read sounds choppy or over-punctuated | Long sentences drift in pitch or loop |
| Sentence pause | 0.28s | The read feels rushed | It sounds hesitant |
| Paragraph pause | 0.62s | You want beats between sections | Paragraphs should flow together |
| Temperature | model default | The read is monotone | You get odd pronunciations or instability |

If one chunk comes out wrong, re-rendering is cheap — generation is sampled, so
each take differs. Set `--seed` when you need to reproduce one exactly.

## Models

| Model | Size | Notes |
|---|---|---|
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | ~3.5 GB | Default. Best cloning quality |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | ~1.3 GB | ~2× faster, lighter on memory |

Both support English, Chinese, Japanese, Korean, German, French, Russian,
Portuguese, Spanish, and Italian, including cross-lingual cloning — you can
clone from an English reference and render in another language.

The `-CustomVoice` and `-VoiceDesign` variants (preset speakers, and voices
described in natural language) aren't wired into this UI, since it's built
around cloning a specific person. They work through the same engine if you want
them.

## Project layout

```
app.py                 FastAPI server + REST API
clone.py               CLI entry point
voice_cloner/
  engine.py            Model loading, device resolution, prompt cache
  chunker.py           Script → sentence-aware chunks
  audio.py             Trim, level-match, fade, stitch
  profiles.py          Voice profile store
web/                   Vanilla HTML/CSS/JS front end (no build step)
voices/                Your reference recordings   — git-ignored
outputs/               Rendered takes              — git-ignored
```

`voices/` and `outputs/` are git-ignored, as are all audio files anywhere in the
tree. Nothing you record or render can be committed by accident.

## Consent

Clone your own voice, or a voice you have explicit permission to clone. Cloning
someone without their consent is a good way to hurt people, and in many
jurisdictions it's illegal. Disclose synthetic speech when the listener would
reasonably assume it's a real recording.

## License

MIT for this project's code — see [LICENSE](LICENSE).

Qwen3-TTS models and the `qwen-tts` package are Apache-2.0, © the Qwen team at
Alibaba Cloud. The model weights are downloaded from Hugging Face at runtime and
are not redistributed here.
