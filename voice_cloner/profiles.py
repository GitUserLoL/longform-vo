"""On-disk store for voice profiles.

A profile is a reference recording plus its exact transcript. Both live under
`voices/`, which is git-ignored — the audio is biometric data and never belongs
in a public repo.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
INDEX_PATH = VOICES_DIR / "profiles.json"


@dataclass
class VoiceProfile:
    id: str
    name: str
    audio_path: str
    ref_text: str
    language: str
    created_at: str
    duration_seconds: float = 0.0
    notes: str = ""

    @property
    def audio_file(self) -> Path:
        return Path(self.audio_path)

    def exists(self) -> bool:
        return self.audio_file.is_file()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "voice"


def _load_index() -> dict[str, dict]:
    if not INDEX_PATH.is_file():
        return {}
    try:
        return json.loads(INDEX_PATH.read_text())
    except json.JSONDecodeError:
        return {}


def _save_index(index: dict[str, dict]) -> None:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(index, indent=2))


def list_profiles() -> list[VoiceProfile]:
    profiles = [VoiceProfile(**entry) for entry in _load_index().values()]
    profiles.sort(key=lambda p: p.created_at, reverse=True)
    return profiles


def get_profile(voice_id: str) -> VoiceProfile | None:
    entry = _load_index().get(voice_id)
    return VoiceProfile(**entry) if entry else None


def create_profile(
    name: str,
    audio_bytes: bytes,
    ref_text: str,
    language: str = "English",
    suffix: str = ".wav",
    duration_seconds: float = 0.0,
    notes: str = "",
) -> VoiceProfile:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    voice_id = f"{_slugify(name)}-{uuid.uuid4().hex[:8]}"
    audio_path = VOICES_DIR / f"{voice_id}{suffix}"
    audio_path.write_bytes(audio_bytes)

    profile = VoiceProfile(
        id=voice_id,
        name=name.strip() or "Untitled voice",
        audio_path=str(audio_path),
        ref_text=ref_text.strip(),
        language=language,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        duration_seconds=duration_seconds,
        notes=notes,
    )

    index = _load_index()
    index[voice_id] = asdict(profile)
    _save_index(index)
    return profile


def update_profile(voice_id: str, **fields) -> VoiceProfile | None:
    index = _load_index()
    entry = index.get(voice_id)
    if not entry:
        return None
    allowed = {"name", "ref_text", "language", "notes"}
    entry.update({k: v for k, v in fields.items() if k in allowed and v is not None})
    _save_index(index)
    return VoiceProfile(**entry)


def delete_profile(voice_id: str) -> bool:
    index = _load_index()
    entry = index.pop(voice_id, None)
    if not entry:
        return False
    audio_path = Path(entry["audio_path"])
    if audio_path.is_file():
        audio_path.unlink()
    _save_index(index)
    return True
