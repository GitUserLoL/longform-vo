"""Tests for script chunking. Run: .venv/bin/python -m pytest tests/ -q"""

import numpy as np
import pytest

from voice_cloner.audio import rms_db, stitch, trim_silence
from voice_cloner.chunker import chunk_script, estimate_duration, split_sentences


def test_splits_on_sentence_boundaries():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_keeps_abbreviations_intact():
    sentences = split_sentences("Dr. Smith arrived at 9 a.m. She was late.")
    assert len(sentences) == 2
    assert sentences[0].startswith("Dr. Smith")
    assert "a.m." in sentences[0]


def test_keeps_initials_intact():
    assert len(split_sentences("J. R. R. Tolkien wrote it. It sold well.")) == 2


def test_ellipsis_is_not_an_abbreviation():
    assert len(split_sentences("Well... I suppose so. Fine.")) == 2


def test_packs_short_sentences_together():
    script = "One. Two. Three. Four. Five."
    chunks = chunk_script(script, max_chars=220)
    assert len(chunks) == 1, "short sentences should share one chunk"


def test_respects_max_chars():
    script = " ".join(f"This is sentence number {i}." for i in range(40))
    chunks = chunk_script(script, max_chars=100)
    assert all(len(c.text) <= 100 for c in chunks)
    assert len(chunks) > 1


def test_oversized_sentence_is_broken_at_clauses():
    long_sentence = ", ".join(["a fairly long clause of text"] * 20) + "."
    chunks = chunk_script(long_sentence, max_chars=120)
    assert all(len(c.text) <= 120 for c in chunks)


def test_paragraph_breaks_get_longer_pauses():
    chunks = chunk_script("First para.\n\nSecond para.", sentence_pause=0.3, paragraph_pause=0.9)
    assert len(chunks) == 2
    assert chunks[0].pause_after == 0.9
    assert chunks[1].pause_after == 0.0, "last chunk carries no trailing pause"


def test_no_text_is_lost():
    script = "Alpha bravo charlie. Delta echo foxtrot!\n\nGolf hotel india? Juliet kilo."
    joined = " ".join(c.text for c in chunk_script(script, max_chars=30))
    for word in ["Alpha", "foxtrot", "india", "kilo"]:
        assert word in joined


def test_empty_script_yields_no_chunks():
    assert chunk_script("   \n\n  ") == []


def test_duration_estimate():
    assert estimate_duration(" ".join(["word"] * 150), words_per_minute=150) == pytest.approx(60.0)


# ------------------------------------------------------------------- audio


def _tone(seconds, sample_rate=24000, amplitude=0.5):
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_trim_removes_padding_silence():
    sample_rate = 24000
    padded = np.concatenate([np.zeros(sample_rate, np.float32), _tone(1.0), np.zeros(sample_rate, np.float32)])
    trimmed = trim_silence(padded, sample_rate)
    assert 0.9 * sample_rate < len(trimmed) < 1.3 * sample_rate


def test_stitch_inserts_requested_pauses():
    sample_rate = 24000
    chunks = [_tone(1.0), _tone(1.0)]
    take = stitch(chunks, [0.5, 0.0], sample_rate, trim=False, level_match=False,
                  lead_in_ms=0, tail_ms=0)
    expected = 2 * sample_rate + int(0.5 * sample_rate)
    assert abs(len(take) - expected) < 0.05 * sample_rate


def test_stitch_levels_mismatched_chunks():
    sample_rate = 24000
    quiet, loud = _tone(1.0, amplitude=0.05), _tone(1.0, amplitude=0.8)
    before = abs(rms_db(quiet) - rms_db(loud))
    levelled = stitch([quiet, loud], [0.0, 0.0], sample_rate, trim=False, normalize=False,
                      lead_in_ms=0, tail_ms=0)
    half = len(levelled) // 2
    after = abs(rms_db(levelled[:half]) - rms_db(levelled[half:]))
    assert after < before, "level matching should narrow the gap between chunks"


def test_stitch_output_never_clips():
    take = stitch([_tone(0.5, amplitude=0.99)] * 3, [0.2, 0.2, 0.0], 24000)
    assert np.max(np.abs(take)) <= 1.0


def test_stitch_handles_empty_input():
    assert stitch([], [], 24000).size == 0


# ------------------------------------------------------- emotion style tags

from voice_cloner.chunker import styles_used  # noqa: E402


def test_tag_sets_style_for_following_text():
    chunks = chunk_script("[excited] We did it!")
    assert len(chunks) == 1
    assert chunks[0].style == "excited"
    assert chunks[0].text == "We did it!"


def test_untagged_text_uses_default_style():
    assert chunk_script("Plain narration.")[0].style == "neutral"


def test_style_carries_across_paragraphs():
    chunks = chunk_script("[serious] First para.\n\nSecond para still serious.")
    assert [c.style for c in chunks] == ["serious", "serious"]


def test_style_change_forces_a_chunk_boundary():
    # Both sentences would fit in one chunk, but different styles need
    # different reference prompts, so they must not be merged.
    chunks = chunk_script("[calm] Short one. [excited] Short two.", max_chars=500)
    assert len(chunks) == 2
    assert [c.style for c in chunks] == ["calm", "excited"]


def test_tag_text_is_never_spoken():
    for chunk in chunk_script("[excited] We did it! [calm] Then we rested."):
        assert "[" not in chunk.text and "]" not in chunk.text


def test_multiword_tags_are_slugified():
    assert chunk_script("[very excited] Yes!")[0].style == "very-excited"


def test_tags_do_not_count_toward_duration():
    assert estimate_duration("[excited] one two three") == estimate_duration("one two three")


def test_styles_used_lists_every_referenced_style():
    used = styles_used("[calm] a. [excited] b. [calm] c.")
    assert used == ["neutral", "calm", "excited"]


def test_bracketed_non_tags_do_not_break_text():
    # A long bracketed aside is not a style tag; it stays in the spoken text.
    chunks = chunk_script("He said [this is a very long parenthetical aside indeed] loudly.")
    assert any("parenthetical" in c.text for c in chunks)
