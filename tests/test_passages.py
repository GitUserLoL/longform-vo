"""Tests for reading passages and reference pace feedback."""

import re

import pytest

from voice_cloner.passages import (
    IDEAL_WPM,
    MAX_WPM,
    MIN_WPM,
    PASSAGES,
    rate_note,
    speaking_rate,
)


def test_passages_are_sized_for_a_good_reference():
    # ~18-20s at an unhurried 140 wpm is both the reference sweet spot and the
    # pace worth cloning.
    for title, text, _ in PASSAGES:
        words = len(text.split())
        assert 35 <= words <= 60, f"{title} is {words} words"


def test_passages_read_as_prose_not_word_lists():
    for title, text, _ in PASSAGES:
        assert text.count(",") >= 2, f"{title} looks like a list"
        assert re.search(r"[.!?]$", text.strip()), f"{title} is not a full sentence"


def test_every_passage_documents_what_it_covers():
    for title, _, covers in PASSAGES:
        assert covers.strip(), f"{title} has no coverage note"


def test_passages_have_distinct_titles():
    titles = [t for t, _, _ in PASSAGES]
    assert len(titles) == len(set(titles))


def test_speaking_rate_maths():
    assert speaking_rate(140, 60.0) == pytest.approx(140.0)
    assert speaking_rate(35, 15.0) == pytest.approx(140.0)


def test_normal_pace_gets_no_note():
    assert rate_note(int(IDEAL_WPM), 60.0) == ""


def test_fast_reference_is_flagged():
    note = rate_note(int(MAX_WPM + 30), 60.0)
    assert "fast" in note
    assert str(int(MAX_WPM + 30)) in note


def test_slow_reference_is_flagged():
    assert "slow" in rate_note(int(MIN_WPM - 30), 60.0)


def test_boundaries_are_not_flagged():
    assert rate_note(int(MAX_WPM), 60.0) == ""
    assert rate_note(int(MIN_WPM), 60.0) == ""


def test_zero_length_audio_does_not_divide_by_zero():
    assert isinstance(rate_note(10, 0.0), str)
