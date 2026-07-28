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
- **Emotion that survives the whole take** — see below.

## Emotion and style control

There is one thing worth understanding before you plan around it.

**The cloning model has no `instruct` parameter.** Qwen3-TTS ships three
variants, and only two of them accept a written style instruction:

| Model | Clones your voice | Accepts "say it angrily" |
|---|---|---|
| `-Base` | ✅ | ❌ |
| `-CustomVoice` | ❌ (9 preset speakers) | ✅ |
| `-VoiceDesign` | ❌ (invents a voice) | ✅ |

So for **your own voice**, emotion cannot be typed — it is copied from the
reference recording. This project makes that the feature rather than the
limitation.

### Emotion takes

A voice holds several **takes**: the same person, recorded in different
deliveries. Record yourself neutral, then excited, then serious, and you have
three emotional registers of your own voice. Each take is a separate reference
clip with its own transcript.

This beats a text instruction on fidelity — it is genuinely you sounding
excited, not a model's idea of excitement applied to your timbre.

### Directing a script

Tag sections and the renderer switches takes mid-script:

```
Welcome back to the channel. Today we're looking at something unusual.

[excited] And I mean genuinely unusual — I have never seen a build like this!

[serious] But there is a catch, and it is one you need to understand
before you spend any money.

[neutral] Let's go through it step by step.
```

A style change always forces a chunk boundary, since each style is a different
reference prompt. Tags never get spoken, and never count toward the runtime
estimate. Ask for a style you haven't recorded and it renders in your default
voice with a warning rather than failing halfway through a long job.

In the web UI, the tag buttons above the script box insert these at the cursor
for whichever takes the selected voice actually has.

### The instruct-driven modes

For the cases where a written instruction *is* supported, both other models are
wired in:

- **Preset speaker** — one of nine built-in voices plus a free-text instruction
  ("Speak with bright, high energy"). Per-section `[tags]` become per-section
  instructions here instead of take switches.
- **Design a voice** — describe a voice in words and the model invents one.
  Save it and it becomes a normal voice profile, so the invented voice gets the
  same long-form chunking, tagging, and stitching as a cloned one. This is the
  upstream "design → clone" workflow, done for you.

### Generation controls

Temperature, top-p, top-k, repetition penalty, max new tokens, and seed are all
exposed — in the UI under *Sampling*, and as CLI flags. Set a seed when you need
a take to be reproducible; leave it blank and every render differs, which makes
re-rolling a bad chunk cheap.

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

Prefer an editor? The repo ships VS Code config — see [Running from VS Code](#running-from-vs-code).

1. **Create a voice.** Click *+ New voice*. The app shows you a passage to read
   aloud and pre-fills the transcript to match — this matters, because cloning
   quality depends on the transcript matching the recording word for word. Or
   switch to *Upload* and bring your own clip (then type its transcript yourself).
2. **Add emotion takes.** Expand the voice and click *+ Add emotion take*. Name
   the emotion (`excited`, `serious`, …) and record the same kind of passage in
   that delivery. Do this once per register you expect to need.
3. **Paste your script.** Blank lines between paragraphs become longer pauses.
   Use the tag buttons to direct sections. The word counter estimates runtime.
4. **Render.** *Quick test* does a short sample to check the voice before you
   commit; *Render VO* does the full take. Progress is per-chunk with a time
   estimate.

Renders land in `outputs/` and are listed in the UI.

> Microphone recording needs a secure context. `127.0.0.1` counts as secure, so
> it works out of the box. If you serve this to another machine on your network,
> the browser will block the mic unless you add HTTPS.

### Already have a long recording?

If what you have is a few minutes of yourself talking plus a plain transcript
with no timestamps, use the **Long recording** tab when creating a voice or
adding a take. Drop in the audio and the transcript, press *Find a reference
clip*, and it proposes a window — showing you the clip to play, the sentences
inside it, and the exact stretch of audio it used. Nudge the sentence range if
it drifted, then save it like any other voice.

No markers, forced alignment, or speech-recognition pass involved: the
transcript is in the same order as the audio, so sentence position maps to time
by character count, and each cut is then snapped to a real pause in the
waveform. On a 62-second test recording that lands within ~0.3s of the true
boundary anywhere in the file.

The same thing from the CLI, for batches:

```bash
./prepare_reference.py --audio me.m4a --transcript me.txt --out voices/me.wav
./prepare_reference.py --audio me.m4a --transcript me.txt --list-sentences
./prepare_reference.py --audio me.m4a --transcript me.txt --sentences 4-9
```

**Don't just use the whole recording.** The full reference is prepended as
context to *every* chunk, so it slows the entire render without improving the
clone. Measured on the 1.7B model:

| Reference length | Time per chunk |
|---|---|
| 11s | 6.4s |
| 22s | 8.8s |
| 62s | 9.6s — **1.5× slower than 11s** |

10–20 seconds is the sweet spot.

### Recording a good reference

The reference clip is the single biggest lever on output quality.

- **10–20 seconds.** Three is the documented minimum, but it shows.
- **Read the way you want the output to sound.** The clone copies pace, energy,
  and mood, not just timbre. A flat reference gives a flat read. This is exactly
  why emotion takes work.
- **One speaker, no music, no reverb.** Close mic, quiet room.
- **Transcribe it exactly** — every word, including stumbles if you kept them.
- **Keep the mic, room, and distance identical across takes.** Otherwise your
  "excited" take also sounds like a different room, and the switch is audible.

## Running from VS Code

Open the folder in VS Code (**File → Open Folder**), accept the recommended
extensions prompt, and press **F5**. The *Web UI* configuration starts the
server and opens your browser once it's actually accepting connections.

Everything else is in the Command Palette under **Tasks: Run Task**:

| Task | Does |
|---|---|
| Setup (create .venv, install deps) | First-time install |
| Start web UI | Runs it without the debugger — faster |
| Run tests | The pytest suite |
| List saved voices | Voice ids for the CLI |
| Download all model weights | Resumable; safe to re-run |

Run/Debug configurations (**F5**, or the Run and Debug sidebar):

- **Web UI** / **Web UI (preload model)** — the app, with breakpoints
- **CLI: render from a saved voice** — prompts for voice id, script, output
- **CLI: cut a reference from a long recording** — prompts for audio + transcript
- **Tests: all** / **Tests: current file**

Notes:

- Use **Run Without Debugging** (`⌃F5`) for normal use. Under the debugger,
  stepping through PyTorch is slow — `justMyCode` is on to keep it out of torch
  internals, but plain running is still quicker.
- To view the app inside the editor instead of a browser window, Command
  Palette → **Simple Browser: Show** → `http://127.0.0.1:8765`. Microphone
  recording will not work there — browsers only grant mic access to a real
  browsing context, so record in Chrome/Safari (or use the *Upload* / *Long
  recording* tabs, which need no mic).
- `settings.json` points the interpreter at `.venv`. If imports show as
  unresolved, run *Setup* first, then Command Palette → **Python: Select
  Interpreter** → `./.venv/bin/python`.
- If `code .` doesn't work in your terminal, that CLI isn't installed: Command
  Palette → **Shell Command: Install 'code' command in PATH**.

## Use the CLI

Render from a saved voice, emotion takes and all:

```bash
./clone.py --voice george-1a2b3c4d --script script.txt --out narration.wav
```

`--list-voices` shows the ids and which styles each one has. For a one-off clip
that isn't a saved profile:

```bash
./clone.py --ref my_voice.wav --ref-text "exactly what I said" \
           --text "Hello there." --out hello.wav
```

Preset speaker with a written emotion instruction:

```bash
./clone.py --speaker Ryan --instruct "Excited and fast" --script s.txt --out vo.wav
```

Invent a voice from a description:

```bash
./clone.py --design "Gravelly older man, unhurried" --text "Once upon a time." --out v.wav
```

Reads stdin when `--script` is omitted, so it pipelines:

```bash
cat chapter-*.txt | ./clone.py --voice george-1a2b3c4d --out audiobook.wav
```

Other flags: `--language`, `--style` (starting style before any tag),
`--max-chars`, `--sentence-pause`, `--paragraph-pause`, `--temperature`,
`--top-p`, `--top-k`, `--repetition-penalty`, `--max-new-tokens`, `--seed`,
`--size 0.6B` (~2× faster, some quality cost), `--device` (`mps`/`cpu`/`cuda:0`).

## Use it as a library

```python
from voice_cloner import VoiceClonerEngine
from voice_cloner import profiles

engine = VoiceClonerEngine()
profile = profiles.get_profile("george-1a2b3c4d")

# One prompt per emotion take, built once and reused across the whole script.
prompts = engine.build_style_prompts(profile)

take, sample_rate, chunks = engine.render_script(
    script="Calm intro.\n\n[excited] Big reveal!",
    prompts=prompts,
    language="English",
)
```

## Tuning

| Setting | Default | Raise it when | Lower it when |
|---|---|---|---|
| Chunk size | 220 chars | The read sounds choppy or over-punctuated | Long sentences drift in pitch or loop |
| Sentence pause | 0.28s | The read feels rushed | It sounds hesitant |
| Paragraph pause | 0.62s | You want beats between sections | Paragraphs should flow together |
| Temperature | 0.9 | The read is monotone | You get odd pronunciations or instability |
| Top-p | 0.9 | Delivery is too samey | Output wanders off-script |
| Repetition penalty | 1.05 | A chunk loops or stutters | Natural repeated words get mangled |

If one chunk comes out wrong, re-rendering is cheap — generation is sampled, so
each take differs. Set a seed when you need to reproduce one exactly.

## Speed

Measured on an M4 Pro (14-core, 24 GB), 1.7B model, MPS/bfloat16:

| | |
|---|---|
| Model load (first time in a session) | ~33 s |
| Speaker prompt per emotion take | ~10 s, cached afterwards |
| Generation | **~1.3× realtime** |

So a 2-minute VO renders in roughly 2.5 minutes, plus a one-off ~45 s of startup.
The 0.6B model is roughly twice as fast. Weights download once (~3.5 GB per
model) and are cached in `~/.cache/huggingface`.

## Models

| Model | Size | Used by | Notes |
|---|---|---|---|
| `Qwen3-TTS-12Hz-1.7B-Base` | ~3.5 GB | Clone mine | Default. Best cloning quality |
| `Qwen3-TTS-12Hz-0.6B-Base` | ~1.3 GB | `--size 0.6B` | ~2× faster, lighter on memory |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | ~3.5 GB | Preset speaker | 9 speakers, instruct-capable |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` | ~3.5 GB | Design a voice | Invents a voice from a description |

Models load lazily — the first time you use a mode, its weights download. Only
the modes you actually use cost disk. `POST /api/model/unload` frees them again
if you're tight on memory.

Hugging Face connections stall on multi-GB files often enough to be irritating.
`fetch-models.sh` retries with resume until it's done, and is safe to re-run:

```bash
./fetch-models.sh Qwen/Qwen3-TTS-12Hz-1.7B-Base Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

All support English, Chinese, Japanese, Korean, German, French, Russian,
Portuguese, Spanish, and Italian, including cross-lingual cloning — you can
clone from an English reference and render in another language.

## Project layout

```
app.py                 FastAPI server + REST API
clone.py               CLI entry point
prepare_reference.py   CLI for the reference cutter (same logic as the UI tab)
voice_cloner/
  engine.py            Model loading, device resolution, prompt cache,
                       per-style routing, instruct-driven modes
  chunker.py           Script → sentence-aware chunks + [style] tags
  reference.py         Align a plain transcript to a long recording, cut a clip
  audio.py             Trim, level-match, fade, stitch
  profiles.py          Voice profiles and their emotion takes
web/                   Vanilla HTML/CSS/JS front end (no build step)
tests/                 Chunking, tagging, stitching, and slicing tests
voices/                Your reference recordings   — git-ignored
outputs/               Rendered takes              — git-ignored
```

Run the tests with:

```bash
.venv/bin/python -m pytest tests/ -q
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
