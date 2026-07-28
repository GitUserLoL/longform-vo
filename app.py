"""Local web app for cloning a voice and rendering long-form VO.

Run with:  ./run.sh          (or)  .venv/bin/python app.py
Then open: http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import io
import threading
import time
import uuid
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
from voice_cloner.chunker import chunk_script, estimate_duration
from voice_cloner.engine import (
    DEFAULT_MODEL,
    SUPPORTED_LANGUAGES,
    GenerationProgress,
    VoiceClonerEngine,
)

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
OUTPUT_DIR = ROOT / "outputs"

app = FastAPI(title="Voice Cloner", docs_url="/api/docs")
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
    chunk_texts: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0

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
            "chunk_texts": self.chunk_texts,
            "duration_seconds": round(self.duration_seconds, 2),
            "audio_url": f"/api/jobs/{self.id}/audio" if self.audio_path else None,
        }


JOBS: dict[str, Job] = {}


def _ensure_model(job: Job) -> None:
    with load_lock:
        if not engine.is_loaded:
            job.status = "loading"
            job.message = "Loading model (first run downloads ~3.5 GB) …"
            engine.load(log=lambda msg: setattr(job, "message", msg))


def _run_job(job: Job, fn) -> None:
    try:
        _ensure_model(job)
        job.status = "running"
        with generation_lock:
            fn(job)
        job.status = "done"
        job.message = "Complete"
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


# ------------------------------------------------------------------- endpoints


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text())


@app.get("/api/status")
def status() -> dict:
    return {
        "model": engine.model_name,
        "loaded": engine.is_loaded,
        "device": engine.device_label,
        "languages": SUPPORTED_LANGUAGES,
        "voice_count": len(profile_store.list_profiles()),
    }


@app.post("/api/model/load")
def load_model() -> dict:
    job = _start_job("load", lambda _job: None)
    return job.as_dict()


@app.get("/api/voices")
def list_voices() -> dict:
    return {
        "voices": [
            {
                "id": p.id,
                "name": p.name,
                "ref_text": p.ref_text,
                "language": p.language,
                "created_at": p.created_at,
                "duration_seconds": round(p.duration_seconds, 1),
                "notes": p.notes,
                "audio_url": f"/api/voices/{p.id}/audio",
                "missing": not p.exists(),
            }
            for p in profile_store.list_profiles()
        ]
    }


@app.post("/api/voices")
async def create_voice(
    name: str = Form(...),
    ref_text: str = Form(...),
    language: str = Form("English"),
    audio: UploadFile = File(...),
) -> dict:
    raw = await audio.read()
    if not raw:
        raise HTTPException(400, "Empty audio upload.")
    if not ref_text.strip():
        raise HTTPException(400, "A transcript of the reference audio is required.")

    # Normalize whatever the browser sent (webm/m4a/mp3/wav) into mono WAV.
    try:
        import librosa

        wav, sample_rate = librosa.load(io.BytesIO(raw), sr=None, mono=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not decode audio: {exc}") from exc

    duration = len(wav) / float(sample_rate)
    if duration < 3.0:
        raise HTTPException(400, f"Reference is {duration:.1f}s; needs at least 3s (10-20s is best).")

    wav = audio_utils.peak_normalize(audio_utils.trim_silence(wav, sample_rate), target_db=-3.0)
    buffer = io.BytesIO()
    sf.write(buffer, wav, sample_rate, format="WAV", subtype="PCM_16")

    profile = profile_store.create_profile(
        name=name,
        audio_bytes=buffer.getvalue(),
        ref_text=ref_text,
        language=language,
        duration_seconds=len(wav) / float(sample_rate),
    )
    return {"id": profile.id, "name": profile.name, "duration_seconds": profile.duration_seconds}


@app.get("/api/voices/{voice_id}/audio")
def voice_audio(voice_id: str) -> FileResponse:
    profile = profile_store.get_profile(voice_id)
    if not profile or not profile.exists():
        raise HTTPException(404, "Voice not found.")
    return FileResponse(profile.audio_file, media_type="audio/wav")


class VoiceUpdate(BaseModel):
    name: str | None = None
    ref_text: str | None = None
    language: str | None = None
    notes: str | None = None


@app.patch("/api/voices/{voice_id}")
def update_voice(voice_id: str, body: VoiceUpdate) -> dict:
    profile = profile_store.update_profile(voice_id, **body.model_dump())
    if not profile:
        raise HTTPException(404, "Voice not found.")
    engine.invalidate_voice(voice_id)  # transcript changed -> prompt is stale
    return {"id": profile.id, "name": profile.name}


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str) -> dict:
    if not profile_store.delete_profile(voice_id):
        raise HTTPException(404, "Voice not found.")
    engine.invalidate_voice(voice_id)
    return {"deleted": voice_id}


class RenderRequest(BaseModel):
    voice_id: str
    script: str
    language: str = "English"
    max_chars: int = 220
    sentence_pause: float = 0.28
    paragraph_pause: float = 0.62
    temperature: float | None = None
    top_p: float | None = None
    filename: str | None = None


@app.post("/api/plan")
def plan(body: RenderRequest) -> dict:
    """Preview how a script will be split, without generating anything."""
    chunks = chunk_script(
        body.script,
        max_chars=body.max_chars,
        sentence_pause=body.sentence_pause,
        paragraph_pause=body.paragraph_pause,
    )
    return {
        "chunk_count": len(chunks),
        "chunks": [{"text": c.text, "chars": len(c.text), "pause_after": c.pause_after} for c in chunks],
        "estimated_seconds": round(estimate_duration(body.script), 1),
    }


@app.post("/api/render")
def render(body: RenderRequest) -> dict:
    profile = profile_store.get_profile(body.voice_id)
    if not profile or not profile.exists():
        raise HTTPException(404, "Voice not found.")
    if not body.script.strip():
        raise HTTPException(400, "Script is empty.")

    generate_kwargs = {}
    if body.temperature is not None:
        generate_kwargs["temperature"] = body.temperature
    if body.top_p is not None:
        generate_kwargs["top_p"] = body.top_p

    def work(job: Job) -> None:
        job.message = "Preparing voice prompt …"
        prompt = engine.build_prompt(
            voice_id=profile.id,
            ref_audio=str(profile.audio_file),
            ref_text=profile.ref_text,
        )

        def on_progress(progress: GenerationProgress) -> None:
            job.current = progress.index
            job.total = progress.total
            per_chunk = progress.seconds_elapsed / max(progress.index, 1)
            remaining = per_chunk * (progress.total - progress.index)
            job.message = (
                f"Chunk {progress.index}/{progress.total} · ~{remaining:.0f}s left"
            )

        take, sample_rate, chunks = engine.render_script(
            script=body.script,
            prompt=prompt,
            language=body.language,
            max_chars=body.max_chars,
            sentence_pause=body.sentence_pause,
            paragraph_pause=body.paragraph_pause,
            on_progress=on_progress,
            **generate_kwargs,
        )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        stem = (body.filename or f"{profile.id}-{stamp}").replace("/", "-")
        out_path = OUTPUT_DIR / f"{stem}.wav"
        sf.write(out_path, take, sample_rate, subtype="PCM_16")

        job.audio_path = str(out_path)
        job.chunk_texts = [c.text for c in chunks]
        job.duration_seconds = len(take) / float(sample_rate)

    return _start_job("render", work).as_dict()


@app.post("/api/preview")
def preview(body: RenderRequest) -> dict:
    """Short single-shot generation for checking a voice before a full render."""
    body.script = body.script.strip()[:300] or "This is a quick test of the cloned voice."
    return render(body)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> JSONResponse:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return JSONResponse(job.as_dict())


@app.get("/api/jobs/{job_id}/audio")
def job_audio(job_id: str) -> Response:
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
    parser.add_argument("--device", default=None, help="auto | mps | cpu | cuda:0")
    parser.add_argument("--preload", action="store_true", help="Load weights at startup")
    args = parser.parse_args()

    engine.model_name = args.model
    engine.device_preference = args.device
    if args.preload:
        engine.load()

    import uvicorn

    print(f"\n  Voice Cloner → http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
