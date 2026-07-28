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


#: An inline direction such as `[excited]`, on its own or leading a sentence.
#: Everything after it is read in that style until the next tag.
STYLE_TAG = re.compile(r"\[\s*([A-Za-z][\w \-]{0,30}?)\s*\]")

DEFAULT_STYLE = "neutral"


@dataclass
class Chunk:
    """One unit of generation."""

    text: str
    #: Silence inserted *after* this chunk, in seconds.
    pause_after: float
    #: True when this chunk ends a paragraph.
    ends_paragraph: bool
    #: Which emotional take to render this chunk with.
    style: str = DEFAULT_STYLE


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


def _split_styled_segments(paragraph: str, entry_style: str) -> list[tuple[str, str]]:
    """Break a paragraph into (style, text) runs at each `[tag]`.

    The style carries forward across paragraphs, so tagging once at the top of
    a section styles the whole section.
    """
    parts = STYLE_TAG.split(paragraph)
    segments: list[tuple[str, str]] = []
    style = entry_style

    # re.split with one capture group alternates: text, tag, text, tag, …
    for index, part in enumerate(parts):
        if index % 2 == 1:
            style = part.strip().lower().replace(" ", "-")
            continue
        text = part.strip()
        if text:
            segments.append((style, text))

    return segments or [(style, "")]


def _pack(sentences: list[str], max_chars: int) -> list[str]:
    """Greedily fill chunks up to `max_chars` without breaking sentences."""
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
    return packed


def chunk_script(
    script: str,
    max_chars: int = 220,
    sentence_pause: float = 0.28,
    paragraph_pause: float = 0.62,
    default_style: str = DEFAULT_STYLE,
) -> list[Chunk]:
    """Turn a raw script into ordered chunks with the pause that follows each.

    Sentences are packed greedily up to `max_chars` so short lines are batched
    together rather than each becoming its own generation (fewer, longer chunks
    sound more continuous). Blank lines become paragraph breaks with a longer
    pause, and `[style]` tags switch which emotional take renders what follows.
    A style change always forces a chunk boundary, since each style is a
    different reference prompt.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", script) if p.strip()]
    chunks: list[Chunk] = []
    style = default_style

    for para_index, paragraph in enumerate(paragraphs):
        # Collapse single newlines inside a paragraph into spaces.
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph)
        is_last_paragraph = para_index == len(paragraphs) - 1

        segments = _split_styled_segments(paragraph, style)
        style = segments[-1][0]  # carries into the next paragraph

        # Chunk each styled run, then flatten so pauses can be assigned across
        # the whole paragraph rather than per run.
        para_chunks: list[tuple[str, str]] = []
        for segment_style, text in segments:
            if not text:
                continue
            sentences: list[str] = []
            for sentence in split_sentences(text):
                sentences.extend(_split_oversized(sentence, max_chars))
            para_chunks.extend((segment_style, packed) for packed in _pack(sentences, max_chars))

        for i, (chunk_style, text) in enumerate(para_chunks):
            last_in_paragraph = i == len(para_chunks) - 1
            if last_in_paragraph:
                pause = 0.0 if is_last_paragraph else paragraph_pause
            else:
                pause = sentence_pause
            chunks.append(
                Chunk(
                    text=text,
                    pause_after=pause,
                    ends_paragraph=last_in_paragraph,
                    style=chunk_style,
                )
            )

    return chunks


def styles_used(script: str, default_style: str = DEFAULT_STYLE) -> list[str]:
    """Every style a script references, so the UI can warn about missing takes."""
    found = [default_style]
    for tag in STYLE_TAG.findall(script):
        name = tag.strip().lower().replace(" ", "-")
        if name not in found:
            found.append(name)
    return found


def estimate_duration(script: str, words_per_minute: float = 150.0) -> float:
    """Rough spoken length in seconds, for showing the user before they render."""
    spoken = STYLE_TAG.sub(" ", script)  # direction tags are not read aloud
    words = len(re.findall(r"\b[\w']+\b", spoken))
    return words / words_per_minute * 60.0
