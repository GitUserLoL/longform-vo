"""Split a long VO script into model-sized chunks.

Qwen3-TTS degrades and drifts on very long single generations, so long-form
narration is produced chunk-by-chunk and stitched back together. Splitting on
sentence boundaries (never mid-sentence) keeps prosody natural at the joins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Sentence-final punctuation, including CJK full-width forms. An ellipsis is
# deliberately not a terminator: it almost always marks hesitation mid-thought,
# and keeping "Well..." attached to what follows reads far better than isolating
# it as its own chunk.
_SENTENCE_END = re.compile(
    r"""
    (?<=[.!?;:。！？；])       # a sentence-final mark
    (?<!\.\.)                  # ...but not the tail of an ellipsis
    ["'”’)\]]*                 # optional trailing quotes/brackets
    \s+                        # the whitespace that follows it
    """,
    re.VERBOSE,
)

# Titles are always followed by a name, so the period never ends the sentence.
_TITLES = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt",
    "rev", "hon", "gen", "capt", "sgt", "lt", "col",
}

# These may or may not end a sentence — "at 9 a.m. she left" versus
# "at 9 a.m. She left" — so the following word decides.
_AMBIGUOUS_ABBREVIATIONS = {
    "etc", "e.g", "i.e", "approx", "inc", "ltd", "co", "no", "fig", "vol",
    "ca", "a.m", "p.m", "u.s", "u.k", "vs", "al", "dept", "est",
}


@dataclass
class Chunk:
    """One unit of generation."""

    text: str
    #: Silence inserted *after* this chunk, in seconds.
    pause_after: float
    #: True when this chunk ends a paragraph.
    ends_paragraph: bool


def _should_rejoin(previous: str, following: str) -> bool:
    """True when a split landed inside an abbreviation rather than at a boundary."""
    tail = previous.rstrip()
    if not tail.endswith("."):
        return False

    last_word = re.split(r"[\s(\[\"']", tail)[-1].rstrip(".").lower()

    if last_word in _TITLES:
        return True
    # A lone initial such as "J." in "J. R. R. Tolkien".
    if len(last_word) == 1 and last_word.isalpha():
        return True
    if last_word in _AMBIGUOUS_ABBREVIATIONS:
        # A lowercase continuation means the sentence carried on; a capital
        # almost always means a new one started.
        return bool(following) and following[0].islower()
    return False


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, keeping punctuation attached."""
    pieces = [p.strip() for p in _SENTENCE_END.split(text.strip()) if p.strip()]
    sentences: list[str] = []
    for piece in pieces:
        if sentences and _should_rejoin(sentences[-1], piece):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def _split_oversized(sentence: str, max_chars: int) -> list[str]:
    """Break a single over-long sentence at clause boundaries, then on words."""
    if len(sentence) <= max_chars:
        return [sentence]

    # Prefer clause punctuation so the break still lands somewhere speakable.
    parts = re.split(r"(?<=[,、，—–])\s+", sentence)
    out: list[str] = []
    buffer = ""
    for part in parts:
        candidate = f"{buffer} {part}".strip() if buffer else part
        if len(candidate) <= max_chars:
            buffer = candidate
            continue
        if buffer:
            out.append(buffer)
        buffer = part

    if buffer:
        out.append(buffer)

    # Anything still too long gets a hard word-boundary split.
    final: list[str] = []
    for piece in out:
        if len(piece) <= max_chars:
            final.append(piece)
            continue
        words = piece.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if len(candidate) > max_chars and line:
                final.append(line)
                line = word
            else:
                line = candidate
        if line:
            final.append(line)
    return final


def chunk_script(
    script: str,
    max_chars: int = 220,
    sentence_pause: float = 0.28,
    paragraph_pause: float = 0.62,
) -> list[Chunk]:
    """Turn a raw script into ordered chunks with the pause that follows each.

    Sentences are packed greedily up to `max_chars` so short lines are batched
    together rather than each becoming its own generation (fewer, longer chunks
    sound more continuous). Blank lines in the script become paragraph breaks
    and get a longer pause.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", script) if p.strip()]
    chunks: list[Chunk] = []

    for para_index, paragraph in enumerate(paragraphs):
        # Collapse single newlines inside a paragraph into spaces.
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph)
        sentences: list[str] = []
        for sentence in split_sentences(paragraph):
            sentences.extend(_split_oversized(sentence, max_chars))

        packed: list[str] = []
        buffer = ""
        for sentence in sentences:
            candidate = f"{buffer} {sentence}".strip() if buffer else sentence
            if len(candidate) > max_chars and buffer:
                packed.append(buffer)
                buffer = sentence
            else:
                buffer = candidate
        if buffer:
            packed.append(buffer)

        is_last_paragraph = para_index == len(paragraphs) - 1
        for i, text in enumerate(packed):
            last_in_paragraph = i == len(packed) - 1
            if last_in_paragraph:
                pause = 0.0 if is_last_paragraph else paragraph_pause
            else:
                pause = sentence_pause
            chunks.append(
                Chunk(
                    text=text,
                    pause_after=pause,
                    ends_paragraph=last_in_paragraph,
                )
            )

    return chunks


def estimate_duration(script: str, words_per_minute: float = 150.0) -> float:
    """Rough spoken length in seconds, for showing the user before they render."""
    words = len(re.findall(r"\b[\w']+\b", script))
    return words / words_per_minute * 60.0
