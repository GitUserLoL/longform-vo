"""Reading passages for capturing a reference clip.

An accent lives in specific vowels. Cloning copies what the reference actually
contains, so a clip that never says "dance", "here", or "about" cannot transmit
how you say them — the model falls back on whatever its training data averages
to, and the result sounds close but subtly not-you.

These passages are built to cover the lexical sets that differ most between
English accents (Wells' sets: BATH, TRAP, NURSE, THOUGHT, GOAT, GOOSE, PRICE,
MOUTH, NEAR, SQUARE, START, FORCE), while still reading as natural prose —
prosody from a word list is useless as a reference.

Each is sized for roughly 18-20 seconds at an unhurried 140 words per minute,
which is both the reference sweet spot and the pace you probably want cloned.
"""

from __future__ import annotations

#: (title, text, what it covers)
PASSAGES: list[tuple[str, str, str]] = [
    (
        "Broad coverage",
        "I heard the news on Thursday, and my first thought was that somebody had "
        "made a mistake. We had planned that trip for half a year — the flights, "
        "the car, the long road north past the coast. Now here we are, starting "
        "over from nothing, and honestly I am not sure I mind.",
        "NEAR, NURSE, THOUGHT, FACE, PRICE, START, NORTH, GOAT, MOUTH, SQUARE",
    ),
    (
        "Back vowels and non-rhotic",
        "After the dance we walked the path past my aunt's house and asked for a "
        "glass of water. The air was cold, the grass was wet, and nobody could "
        "answer a single question about where the others had gone or how long "
        "they had been out there.",
        "BATH, TRAP, PALM, SQUARE, MOUTH, and every non-rhotic r",
    ),
    (
        "Rounded and diphthong",
        "Around about nine the power went out. I found a torch in the drawer, "
        "poured a cup of tea, and sat by the window watching the storm move over "
        "the town. It felt oddly peaceful, all things considered, though I would "
        "not want a whole week of it.",
        "MOUTH, THOUGHT, FORCE, LOT, GOAT, GOOSE, FLEECE",
    ),
    (
        "Conversational",
        "Honestly, I think the hardest part is just getting started. Once you are "
        "moving, the rhythm takes over, and the whole thing feels a lot less "
        "complicated than it looked from the outside. That is usually the point "
        "where people stop asking me how I manage it.",
        "Natural rhythm and unstressed syllables, where accent shows in timing",
    ),
]

#: Reference clips much outside this band clone badly: the model copies delivery
#: speed and tends to exaggerate it, so a rushed reference makes a rushed voice.
MIN_WPM = 110.0
MAX_WPM = 175.0
IDEAL_WPM = 140.0


def speaking_rate(word_count: int, seconds: float) -> float:
    """Words per minute for a reference take."""
    return word_count / (max(seconds, 0.1) / 60.0)


def rate_note(word_count: int, seconds: float) -> str:
    """Plain-language feedback on a reference's pace, or "" when it's fine.

    Worth surfacing at capture time: pace is one of the few reference problems
    that is both invisible in the waveform and faithfully copied into every
    render.
    """
    wpm = speaking_rate(word_count, seconds)
    if wpm > MAX_WPM:
        return (
            f"That reference is {wpm:.0f} words per minute — fast. Delivery gets "
            f"copied and usually exaggerated, so renders will rush. Re-record it "
            f"nearer {IDEAL_WPM:.0f} wpm if you want narration pace."
        )
    if wpm < MIN_WPM:
        return (
            f"That reference is {wpm:.0f} words per minute — slow. Renders will "
            f"drag to match. Aim nearer {IDEAL_WPM:.0f} wpm unless the slow pace "
            f"is deliberate."
        )
    return ""
