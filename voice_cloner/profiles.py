"""On-disk store for voice profiles.

A profile is one person's voice. Within it, each *take* is a reference
recording of that person in a particular emotional delivery — calm, excited,
serious — with its exact transcript.

Multiple takes is how emotion works for a cloned voice. The cloning model
(`-Base`) has no `instruct` parameter, so style cannot be described in words;
it is copied from the reference. Recording yourself sounding excited is
therefore the mechanism for an excited read, and it beats a text instruction
because it is genuinely your voice doing it.

Everything lives under `voices/`, which is git-ignored — reference recordings
are biometric data and never belong in a public repo.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
INDEX_PATH = VOICES_DIR / "profiles.json"

DEFAULT_STYLE = "neutral"

#: Suggested styles, with a direction note shown in the UI. Free-form names are
#: allowed too — these are a starting kit, not a fixed set.
SUGGESTED_STYLES: list[tuple[str, str]] = [
    ("neutral", "Your default read. Even, unhurried, no strong colour."),
    ("warm", "Friendly and close. Smiling slightly while you read."),
    ("excited", "High energy, faster, pitch up. Genuinely enthusiastic."),
    ("serious", "Slower, lower, weighted. Delivering something that matters."),
    ("urgent", "Clipped and driving. Something needs to happen now."),
    ("soft", "Quiet, intimate, close-mic. Almost confiding."),
]


@dataclass
class Take:
    """One reference recording of a voice in a particular delivery."""

    style: str
    audio_path: str
    ref_text: str
    duration_seconds: float = 0.0

    @property
    def audio_file(self) -> Path:
        return Path(self.audio_path)

    def exists(self) -> bool:
        return self.audio_file.is_file()


@dataclass
class VoiceProfile:
    id: str
    name: str
    language: str
    created_at: str
    takes: dict[str, Take] = field(default_factory=dict)
    notes: str = ""

    @property
    def styles(self) -> list[str]:
        """Available styles, with the default first so UIs can lead with it."""
        names = sorted(self.takes)
        if DEFAULT_STYLE in names:
            names.remove(DEFAULT_STYLE)
            names.insert(0, DEFAULT_STYLE)
        return names

    def take_for(self, style: str | None) -> Take | None:
        """Resolve a style to a take, falling back rather than failing.

        A script that asks for `[excited]` on a voice with no excited take
        should still render — in the default voice — instead of erroring
        halfway through a long job.
        """
        if style and style in self.takes:
            return self.takes[style]
        if DEFAULT_STYLE in self.takes:
            return self.takes[DEFAULT_STYLE]
        return next(iter(self.takes.values()), None)

    def exists(self) -> bool:
        return any(t.exists() for t in self.takes.values())


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "voice"


def normalize_style(style: str | None) -> str:
    return _slugify(style or DEFAULT_STYLE)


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


def _hydrate(entry: dict) -> VoiceProfile:
    """Build a profile from its stored form, upgrading single-take records.

    Profiles written before styles existed have a flat `audio_path`/`ref_text`;
    they become a profile with one neutral take.
    """
    entry = dict(entry)
    raw_takes = entry.pop("takes", None)

    if raw_takes is None:
        legacy = Take(
            style=DEFAULT_STYLE,
            audio_path=entry.pop("audio_path", ""),
            ref_text=entry.pop("ref_text", ""),
            duration_seconds=entry.pop("duration_seconds", 0.0),
        )
        takes = {DEFAULT_STYLE: legacy} if legacy.audio_path else {}
    else:
        takes = {style: Take(**data) for style, data in raw_takes.items()}

    entry.pop("audio_path", None)
    entry.pop("ref_text", None)
    entry.pop("duration_seconds", None)
    return VoiceProfile(takes=takes, **entry)


def _persist(profile: VoiceProfile) -> None:
    index = _load_index()
    index[profile.id] = {
        "id": profile.id,
        "name": profile.name,
        "language": profile.language,
        "created_at": profile.created_at,
        "notes": profile.notes,
        "takes": {style: asdict(take) for style, take in profile.takes.items()},
    }
    _save_index(index)


def list_profiles() -> list[VoiceProfile]:
    profiles = [_hydrate(entry) for entry in _load_index().values()]
    profiles.sort(key=lambda p: p.created_at, reverse=True)
    return profiles


def get_profile(voice_id: str) -> VoiceProfile | None:
    entry = _load_index().get(voice_id)
    return _hydrate(entry) if entry else None


def create_profile(
    name: str,
    audio_bytes: bytes,
    ref_text: str,
    language: str = "English",
    style: str = DEFAULT_STYLE,
    suffix: str = ".wav",
    duration_seconds: float = 0.0,
    notes: str = "",
) -> VoiceProfile:
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    voice_id = f"{_slugify(name)}-{uuid.uuid4().hex[:8]}"
    profile = VoiceProfile(
        id=voice_id,
        name=name.strip() or "Untitled voice",
        language=language,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        notes=notes,
    )
    _persist(profile)
    return add_take(voice_id, audio_bytes, ref_text, style, suffix, duration_seconds) or profile


def add_take(
    voice_id: str,
    audio_bytes: bytes,
    ref_text: str,
    style: str = DEFAULT_STYLE,
    suffix: str = ".wav",
    duration_seconds: float = 0.0,
) -> VoiceProfile | None:
    """Add or replace one emotional take on an existing profile."""
    profile = get_profile(voice_id)
    if not profile:
        return None

    style = normalize_style(style)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    audio_path = VOICES_DIR / f"{voice_id}--{style}{suffix}"
    audio_path.write_bytes(audio_bytes)

    profile.takes[style] = Take(
        style=style,
        audio_path=str(audio_path),
        ref_text=ref_text.strip(),
        duration_seconds=duration_seconds,
    )
    _persist(profile)
    return profile


def delete_take(voice_id: str, style: str) -> VoiceProfile | None:
    profile = get_profile(voice_id)
    if not profile:
        return None
    take = profile.takes.pop(normalize_style(style), None)
    if take and take.exists():
        take.audio_file.unlink()
    _persist(profile)
    return profile


def update_profile(voice_id: str, **fields) -> VoiceProfile | None:
    profile = get_profile(voice_id)
    if not profile:
        return None
    for key in ("name", "language", "notes"):
        value = fields.get(key)
        if value is not None:
            setattr(profile, key, value)

    # Editing a take's transcript invalidates its cached prompt upstream.
    ref_text, style = fields.get("ref_text"), fields.get("style")
    if ref_text is not None:
        take = profile.takes.get(normalize_style(style) if style else DEFAULT_STYLE)
        if take:
            take.ref_text = ref_text.strip()

    _persist(profile)
    return profile


def delete_profile(voice_id: str) -> bool:
    index = _load_index()
    entry = index.pop(voice_id, None)
    if not entry:
        return False
    for take in _hydrate(entry).takes.values():
        if take.exists():
            take.audio_file.unlink()
    _save_index(index)
    return True
