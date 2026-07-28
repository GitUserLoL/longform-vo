"""Local web app for cloning a voice and rendering long-form VO.

Run with:  ./run.sh          (or)  .venv/bin/python app.py
Then open: http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import io
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from voice_cloner import audio as audio_utils
from voice_cloner import profiles as profile_store
from voice_cloner.chunker import DEFAULT_STYLE, chunk_script, estimate_duration, styles_used
from voice_cloner.passages import PASSAGES, rate_note, speaking_rate
from voice_cloner.reference import IDEAL_SECONDS, ReferenceRecording
from voice_cloner.engine import (
    DEFAULT_MODEL,
    GenerationCancelled,
    INSTRUCT_PRESETS,
    SAMPLING_DEFAULTS,
    SUPPORTED_LANGUAGES,
    GenerationProgress,
    VoiceClonerEngine,
    clean_sampling,
)

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
OUTPUT_DIR = ROOT / "outputs"

# Set by main() so the startup hook can announce the real address.
SERVER_URL = ""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Printed once the server is genuinely accepting connections, on stdout, so
    # editors watching for a ready-signal (VS Code's serverReadyAction) can
    # reliably open a browser at the right moment.
    if SERVER_URL:
        print(f"Voice Cloner ready on {SERVER_URL}", flush=True)
    yield


app = FastAPI(title="Voice Cloner", docs_url="/api/docs", lifespan=lifespan)
engine = VoiceClonerEngine(model_name=DEFAULT_MODEL)

# One generation at a time — a single model instance on one accelerator.
generation_lock = threading.Lock()
load_lock = threading.Lock()


# ---------------------------------------------------------------- job tracking


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | loading | running | done | error
    message: str = ""
    current: int = 0
    total: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    audio_path: str | None = None
    error: str | None = None
    chunks: list[dict] = field(default_factory=list)
    duration_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    cancel_requested: bool = False

    def as_dict(self) -> dict:
        elapsed = (self.finished_at or time.time()) - self.started_at
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
            "current": self.current,
            "total": self.total,
            "elapsed": round(elapsed, 1),
            "error": self.error,
            "chunks": self.chunks,
            "warnings": self.warnings,
            "duration_seconds": round(self.duration_seconds, 2),
            "cancel_requested": self.cancel_requested,
            "audio_url": f"/api/jobs/{self.id}/audio" if self.audio_path else None,
        }


JOBS: dict[str, Job] = {}


def _run_job(job: Job, fn) -> None:
    try:
        with load_lock:
            if not engine.is_loaded:
                job.status = "loading"
                job.message = "Loading model (first run downloads ~3.5 GB) …"
        job.status = "running"
        with generation_lock:
            fn(job)
        job.status = "done"
        job.message = "Complete"
    except GenerationCancelled as exc:
        job.status = "cancelled"
        job.message = str(exc)
    except Exception as exc:  # noqa: BLE001 - report failures to the browser
        job.status = "error"
        job.error = f"{type(exc).__name__}: {exc}"
        job.message = "Failed"
    finally:
        job.finished_at = time.time()


def _start_job(kind: str, fn) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], kind=kind)
    JOBS[job.id] = job
    threading.Thread(target=_run_job, args=(job, fn), daemon=True).start()
    return job


def _progress_reporter(job: Job):
    def on_progress(progress: GenerationProgress) -> None:
        job.current = progress.index
        job.total = progress.total
        per_chunk = progress.seconds_elapsed / max(progress.index, 1)
        remaining = per_chunk * (progress.total - progress.index)
        style = f" · {progress.style}" if progress.style != DEFAULT_STYLE else ""
        job.message = f"Chunk {progress.index}/{progress.total}{style} · ~{remaining:.0f}s left"

    return on_progress


def _save_take(job: Job, take: np.ndarray, sample_rate: int, chunks, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = OUTPUT_DIR / f"{stem.replace('/', '-')}-{stamp}.wav"
    sf.write(out_path, take, sample_rate, subtype="PCM_16")
    job.audio_path = str(out_path)
    job.chunks = [{"text": c.text, "style": c.style} for c in chunks]
    job.duration_seconds = len(take) / float(sample_rate)


def _decode_upload(raw: bytes, minimum_seconds: float = 3.0) -> tuple[bytes, float]:
    """Turn whatever the browser sent into a clean mono WAV."""
    if not raw:
        raise HTTPException(400, "Empty audio upload.")
    try:
        import librosa

        wav, sample_rate = librosa.load(io.BytesIO(raw), sr=None, mono=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not decode audio: {exc}") from exc

    duration = len(wav) / float(sample_rate)
    if duration < minimum_seconds:
        raise HTTPException(
            400, f"Reference is {duration:.1f}s; needs at least {minimum_seconds:.0f}s (10-20s is best)."
        )

    wav = audio_utils.peak_normalize(audio_utils.trim_silence(wav, sample_rate), target_db=-3.0)
    buffer = io.BytesIO()
    sf.write(buffer, wav, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), len(wav) / float(sample_rate)


def _profile_dict(p) -> dict:
    return {
        "id": p.id,
        "name": p.name,
        "language": p.language,
        "created_at": p.created_at,
        "notes": p.notes,
        "styles": p.styles,
        "takes": [
            {
                "style": t.style,
                "ref_text": t.ref_text,
                "duration_seconds": round(t.duration_seconds, 1),
                "wpm": round(speaking_rate(len(t.ref_text.split()), t.duration_seconds)),
                "pace_note": rate_note(len(t.ref_text.split()), t.duration_seconds),
                "audio_url": f"/api/voices/{p.id}/takes/{t.style}/audio",
                "missing": not t.exists(),
            }
            for t in sorted(p.takes.values(), key=lambda t: (t.style != DEFAULT_STYLE, t.style))
        ],
    }


# ------------------------------------------------------------------- endpoints


def _memory_snapshot() -> dict:
    """Free RAM and swap use, so runaway memory is visible before it bites."""
    try:
        import shutil  # noqa: F401  (kept local; this is best-effort only)
        import subprocess

        swap = subprocess.run(
            ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=2
        ).stdout
        used = re.search(r"used\s*=\s*([\d.]+)M", swap)
        total = re.search(r"total\s*=\s*([\d.]+)M", swap)
        return {
            "swap_used_mb": round(float(used.group(1))) if used else None,
            "swap_total_mb": round(float(total.group(1))) if total else None,
        }
    except Exception:  # noqa: BLE001 - diagnostics must never break the request
        return {}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text())


@app.get("/api/status")
def status() -> dict:
    return {
        "model": engine.model_name,
        "loaded": engine.is_loaded,
        "loaded_kinds": engine.loaded_kinds,
        "device": engine.device_label,
        "languages": SUPPORTED_LANGUAGES,
        "suggested_styles": [{"name": n, "hint": h} for n, h in profile_store.SUGGESTED_STYLES],
        "instruct_presets": [{"name": n, "text": t} for n, t in INSTRUCT_PRESETS],
        "passages": [{"title": t, "text": x, "covers": c} for t, x, c in PASSAGES],
        "sampling_defaults": SAMPLING_DEFAULTS,
        "voice_count": len(profile_store.list_profiles()),
        "max_resident_models": engine.max_resident_models,
        "memory": _memory_snapshot(),
    }


@app.post("/api/model/unload")
def unload_model(kind: str | None = None) -> dict:
    engine.unload(kind)
    return {"loaded_kinds": engine.loaded_kinds}


@app.get("/api/speakers")
def speakers() -> dict:
    """Preset speakers for the instruct-capable CustomVoice model."""
    return {"speakers": engine.supported_speakers()}


# --------------------------------------------------------------------- voices


@app.get("/api/voices")
def list_voices() -> dict:
    return {"voices": [_profile_dict(p) for p in profile_store.list_profiles()]}


@app.post("/api/voices")
async def create_voice(
    name: str = Form(...),
    ref_text: str = Form(...),
    language: str = Form("English"),
    style: str = Form(DEFAULT_STYLE),
    audio: UploadFile = File(...),
) -> dict:
    if not ref_text.strip():
        raise HTTPException(400, "A transcript of the reference audio is required.")
    wav_bytes, duration = _decode_upload(await audio.read())
    profile = profile_store.create_profile(
        name=name,
        audio_bytes=wav_bytes,
        ref_text=ref_text,
        language=language,
        style=profile_store.normalize_style(style),
        duration_seconds=duration,
    )
    words = len(ref_text.split())
    return _profile_dict(profile) | {
        "wpm": round(speaking_rate(words, duration)),
        "pace_note": rate_note(words, duration),
    }


@app.post("/api/voices/{voice_id}/takes")
async def add_take(
    voice_id: str,
    ref_text: str = Form(...),
    style: str = Form(...),
    audio: UploadFile = File(...),
) -> dict:
    """Add an emotional take — the same person, delivered differently."""
    if not ref_text.strip():
        raise HTTPException(400, "A transcript of the reference audio is required.")
    wav_bytes, duration = _decode_upload(await audio.read())
    profile = profile_store.add_take(
        voice_id,
        audio_bytes=wav_bytes,
        ref_text=ref_text,
        style=profile_store.normalize_style(style),
        duration_seconds=duration,
    )
    if not profile:
        raise HTTPException(404, "Voice not found.")
    engine.invalidate_voice(voice_id)
    words = len(ref_text.split())
    return _profile_dict(profile) | {
        "wpm": round(speaking_rate(words, duration)),
        "pace_note": rate_note(words, duration),
    }


@app.get("/api/voices/{voice_id}/takes/{style}/audio")
def take_audio(voice_id: str, style: str) -> FileResponse:
    profile = profile_store.get_profile(voice_id)
    take = profile.takes.get(profile_store.normalize_style(style)) if profile else None
    if not take or not take.exists():
        raise HTTPException(404, "Take not found.")
    return FileResponse(take.audio_file, media_type="audio/wav")


@app.delete("/api/voices/{voice_id}/takes/{style}")
def remove_take(voice_id: str, style: str) -> dict:
    profile = profile_store.delete_take(voice_id, style)
    if not profile:
        raise HTTPException(404, "Voice not found.")
    engine.invalidate_voice(voice_id)
    return _profile_dict(profile)


class VoiceUpdate(BaseModel):
    name: str | None = None
    language: str | None = None
    notes: str | None = None
    ref_text: str | None = None
    style: str | None = None


@app.patch("/api/voices/{voice_id}")
def update_voice(voice_id: str, body: VoiceUpdate) -> dict:
    profile = profile_store.update_profile(voice_id, **body.model_dump())
    if not profile:
        raise HTTPException(404, "Voice not found.")
    engine.invalidate_voice(voice_id)  # transcript changed -> prompt is stale
    return _profile_dict(profile)


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str) -> dict:
    if not profile_store.delete_profile(voice_id):
        raise HTTPException(404, "Voice not found.")
    engine.invalidate_voice(voice_id)
    return {"deleted": voice_id}


# ---------------------------------------------------------- long-recording cut

# Uploaded long takes, held between analyse/adjust calls so a 90-second file is
# decoded once instead of on every slider nudge. Bounded, and cleared on commit.
REFERENCE_SESSIONS: dict[str, ReferenceRecording] = {}
MAX_REFERENCE_SESSIONS = 8


def _slice_dict(chosen) -> dict:
    return {
        "first_sentence": chosen.first_sentence,
        "last_sentence": chosen.last_sentence,
        "start": round(chosen.start, 2),
        "end": round(chosen.end, 2),
        "duration": round(chosen.duration, 2),
        "transcript": chosen.transcript,
        "level_db": round(chosen.level_db, 1),
        "warning": chosen.warning,
    }


@app.post("/api/reference/analyze")
async def analyze_reference(
    transcript: str = Form(...),
    seconds: float = Form(IDEAL_SECONDS),
    audio: UploadFile = File(...),
) -> dict:
    """Decode a long recording and propose a reference window inside it."""
    if not transcript.strip():
        raise HTTPException(400, "The transcript is required.")

    raw = await audio.read()
    if not raw:
        raise HTTPException(400, "Empty audio upload.")
    try:
        import librosa

        wav, sample_rate = librosa.load(io.BytesIO(raw), sr=None, mono=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not decode audio: {exc}") from exc

    recording = ReferenceRecording(wav, sample_rate, transcript)
    if not recording.sentences:
        raise HTTPException(400, "No sentences found in the transcript.")

    # Drop the oldest sessions rather than growing without bound.
    while len(REFERENCE_SESSIONS) >= MAX_REFERENCE_SESSIONS:
        REFERENCE_SESSIONS.pop(next(iter(REFERENCE_SESSIONS)))

    session_id = uuid.uuid4().hex[:12]
    REFERENCE_SESSIONS[session_id] = recording
    chosen = recording.propose(seconds=seconds)

    return {
        "id": session_id,
        "total_seconds": round(recording.total_seconds, 1),
        "speech_start": round(recording.speech_start, 1),
        "speech_end": round(recording.speech_end, 1),
        "pause_count": len(recording.pauses),
        "sentences": recording.sentences,
        "proposal": _slice_dict(chosen),
    }


class SliceRequest(BaseModel):
    id: str
    first_sentence: int
    last_sentence: int


@app.post("/api/reference/slice")
def slice_reference(body: SliceRequest) -> dict:
    recording = REFERENCE_SESSIONS.get(body.id)
    if not recording:
        raise HTTPException(404, "That upload has expired — re-upload the recording.")
    chosen = recording.slice_sentences(body.first_sentence, body.last_sentence)
    return _slice_dict(chosen) | {
        "audio_url": f"/api/reference/{body.id}/clip"
                     f"?first={chosen.first_sentence}&last={chosen.last_sentence}"
    }


@app.get("/api/reference/{session_id}/clip")
def reference_clip(session_id: str, first: int, last: int) -> Response:
    """The sliced audio itself, for previewing and for saving as a voice."""
    recording = REFERENCE_SESSIONS.get(session_id)
    if not recording:
        raise HTTPException(404, "That upload has expired — re-upload the recording.")
    chosen = recording.slice_sentences(first, last)
    audio = recording.render_slice(chosen.start, chosen.end)
    return Response(
        content=audio_utils.encode_wav(audio, recording.sr),
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="reference.wav"'},
    )


@app.delete("/api/reference/{session_id}")
def drop_reference(session_id: str) -> dict:
    REFERENCE_SESSIONS.pop(session_id, None)
    return {"dropped": session_id}


# --------------------------------------------------------------------- render


class Sampling(BaseModel):
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    max_new_tokens: int | None = None
    seed: int | None = None


class RenderRequest(BaseModel):
    voice_id: str | None = None
    script: str = ""
    language: str = "English"
    max_chars: int = 220
    sentence_pause: float = 0.28
    paragraph_pause: float = 0.62
    default_style: str = DEFAULT_STYLE
    sampling: Sampling = Sampling()
    filename: str | None = None


def _apply_seed(seed: int | None) -> None:
    if seed is not None:
        import torch

        torch.manual_seed(seed)


@app.post("/api/plan")
def plan(body: RenderRequest) -> dict:
    """Preview how a script will be split and styled, without generating."""
    chunks = chunk_script(
        body.script,
        max_chars=body.max_chars,
        sentence_pause=body.sentence_pause,
        paragraph_pause=body.paragraph_pause,
        default_style=body.default_style,
    )
    wanted = styles_used(body.script, body.default_style)
    available: list[str] = []
    if body.voice_id:
        profile = profile_store.get_profile(body.voice_id)
        available = profile.styles if profile else []

    missing = [s for s in wanted if available and s not in available]
    return {
        "chunk_count": len(chunks),
        "chunks": [
            {"text": c.text, "chars": len(c.text), "pause_after": c.pause_after, "style": c.style}
            for c in chunks
        ],
        "estimated_seconds": round(estimate_duration(body.script), 1),
        "styles_used": wanted,
        "styles_available": available,
        "styles_missing": missing,
    }


@app.post("/api/render")
def render(body: RenderRequest) -> dict:
    if not body.voice_id:
        raise HTTPException(400, "No voice selected.")
    profile = profile_store.get_profile(body.voice_id)
    if not profile or not profile.exists():
        raise HTTPException(404, "Voice not found.")
    if not body.script.strip():
        raise HTTPException(400, "Script is empty.")

    sampling = clean_sampling(body.sampling.model_dump())
    seed = sampling.pop("seed", None)
    wanted = styles_used(body.script, body.default_style)
    missing = [s for s in wanted if s not in profile.takes]

    def work(job: Job) -> None:
        if missing:
            job.warnings.append(
                f"No take recorded for: {', '.join(missing)} — those sections use "
                f"'{profile.styles[0]}' instead."
            )
        job.message = "Preparing voice prompts …"
        _apply_seed(seed)
        prompts = engine.build_style_prompts(profile, styles=wanted)
        if not prompts:
            raise ValueError("This voice has no usable reference takes.")

        take, sample_rate, chunks = engine.render_script(
            script=body.script,
            prompts=prompts,
            language=body.language,
            max_chars=body.max_chars,
            sentence_pause=body.sentence_pause,
            paragraph_pause=body.paragraph_pause,
            default_style=body.default_style,
            on_progress=_progress_reporter(job),
            should_cancel=lambda: job.cancel_requested,
            **sampling,
        )
        _save_take(job, take, sample_rate, chunks, body.filename or profile.id)

    return _start_job("render", work).as_dict()


@app.post("/api/preview")
def preview(body: RenderRequest) -> dict:
    """Short single-shot generation for checking a voice before a full render."""
    body.script = body.script.strip()[:300] or "This is a quick test of the cloned voice."
    return render(body)


class CustomVoiceRequest(RenderRequest):
    speaker: str = "Ryan"
    instruct: str | None = None


@app.post("/api/custom-voice/render")
def render_custom_voice(body: CustomVoiceRequest) -> dict:
    """Render with a preset speaker, styled by a natural-language instruction.

    This is the path where emotion genuinely can be described in words — the
    CustomVoice model accepts `instruct`, while the cloning model does not.
    """
    if not body.script.strip():
        raise HTTPException(400, "Script is empty.")

    sampling = clean_sampling(body.sampling.model_dump())
    seed = sampling.pop("seed", None)

    def work(job: Job) -> None:
        job.message = "Loading CustomVoice model …"
        _apply_seed(seed)
        take, sample_rate, chunks = engine.render_custom_voice(
            script=body.script,
            speaker=body.speaker,
            instruct=body.instruct,
            language=body.language,
            max_chars=body.max_chars,
            sentence_pause=body.sentence_pause,
            paragraph_pause=body.paragraph_pause,
            on_progress=_progress_reporter(job),
            should_cancel=lambda: job.cancel_requested,
            **sampling,
        )
        _save_take(job, take, sample_rate, chunks, body.filename or f"custom-{body.speaker}")

    return _start_job("custom-voice", work).as_dict()


class DesignRequest(BaseModel):
    text: str
    instruct: str
    language: str = "English"
    sampling: Sampling = Sampling()
    #: When set, the designed clip is registered as a voice under this name.
    save_as: str | None = None
    style: str = DEFAULT_STYLE


@app.post("/api/design")
def design_voice(body: DesignRequest) -> dict:
    """Invent a voice from a text description, optionally saving it as a voice.

    Saving runs the documented design → clone workflow: the designed clip
    becomes a reference take, so the invented voice is reusable and gets the
    same long-form chunking as any cloned one.
    """
    if not body.instruct.strip():
        raise HTTPException(400, "A voice description is required.")
    if not body.text.strip():
        raise HTTPException(400, "Some text to speak is required.")

    sampling = clean_sampling(body.sampling.model_dump())
    seed = sampling.pop("seed", None)

    def work(job: Job) -> None:
        job.message = "Loading VoiceDesign model …"
        job.total = 1
        _apply_seed(seed)
        wav, sample_rate = engine.design_voice(
            text=body.text, instruct=body.instruct, language=body.language, **sampling
        )
        job.current = 1

        if body.save_as:
            buffer = io.BytesIO()
            sf.write(buffer, wav, sample_rate, format="WAV", subtype="PCM_16")
            profile_store.create_profile(
                name=body.save_as,
                audio_bytes=buffer.getvalue(),
                ref_text=body.text,
                language=body.language,
                style=profile_store.normalize_style(body.style),
                duration_seconds=len(wav) / float(sample_rate),
                notes=f"Designed voice. Instruction: {body.instruct}",
            )
            job.warnings.append(f"Saved as voice '{body.save_as}' — now usable for long-form renders.")

        from voice_cloner.chunker import Chunk

        _save_take(job, wav, sample_rate, [Chunk(body.text, 0.0, True)], f"design-{body.style}")

    return _start_job("design", work).as_dict()


# ----------------------------------------------------------------- jobs/output


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    """Ask a running render to stop at the next chunk boundary."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    job.cancel_requested = True
    if job.status in {"queued", "loading", "running"}:
        job.message = "Stopping after this chunk …"
    return job.as_dict()


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return JSONResponse(job.as_dict())


@app.get("/api/jobs/{job_id}/audio")
def job_audio(job_id: str) -> FileResponse:
    job = JOBS.get(job_id)
    if not job or not job.audio_path:
        raise HTTPException(404, "No audio for this job.")
    path = Path(job.audio_path)
    if not path.is_file():
        raise HTTPException(404, "Output file is missing.")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@app.get("/api/outputs")
def list_outputs() -> dict:
    if not OUTPUT_DIR.is_dir():
        return {"outputs": []}
    files = sorted(OUTPUT_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    return {
        "outputs": [
            {
                "name": f.name,
                "size_kb": round(f.stat().st_size / 1024),
                "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
                "url": f"/api/outputs/{f.name}",
            }
            for f in files[:50]
        ]
    }


@app.get("/api/outputs/{name}")
def get_output(name: str) -> FileResponse:
    path = (OUTPUT_DIR / name).resolve()
    # Keep path traversal out of a server that binds to localhost by default.
    if OUTPUT_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "Output not found.")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Qwen3-TTS voice cloning studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or local path")
    parser.add_argument("--size", default="1.7B", choices=["1.7B", "0.6B"])
    parser.add_argument("--device", default=None, help="auto | mps | cpu | cuda:0")
    parser.add_argument("--preload", action="store_true", help="Load weights at startup")
    parser.add_argument("--max-resident-models", type=int, default=1,
                        help="Model variants kept in memory at once. Raise only with RAM to spare.")
    args = parser.parse_args()

    engine.model_name = args.model
    engine.size = args.size
    engine.device_preference = args.device
    engine.max_resident_models = args.max_resident_models
    if args.preload:
        engine.load("base")

    import uvicorn

    global SERVER_URL
    SERVER_URL = f"http://{args.host}:{args.port}"
    print(f"\n  Voice Cloner → {SERVER_URL}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
