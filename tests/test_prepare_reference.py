"""Tests for slicing a reference clip out of a longer recording."""

import numpy as np
import pytest

from voice_cloner.reference import ReferenceRecording, find_pauses, snap, speech_bounds

SR = 24000


def _speech(seconds, amplitude=0.4):
    """Noisy tone standing in for speech — has a real noise floor, unlike silence."""
    n = int(seconds * SR)
    t = np.linspace(0, seconds, n, endpoint=False)
    tone = amplitude * np.sin(2 * np.pi * 180 * t)
    return (tone + np.random.RandomState(0).normal(0, 0.01, n)).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_finds_pauses_between_speech():
    wav = np.concatenate([_speech(2), _silence(0.5), _speech(2), _silence(0.4), _speech(2)])
    pauses = find_pauses(wav, SR)
    assert len(pauses) == 2
    assert pauses[0][0] == pytest.approx(2.25, abs=0.15)
    assert pauses[1][0] == pytest.approx(4.7, abs=0.15)


def test_ignores_gaps_shorter_than_the_minimum():
    wav = np.concatenate([_speech(2), _silence(0.05), _speech(2)])
    assert find_pauses(wav, SR, min_gap=0.22) == []


def test_snap_moves_to_a_nearby_pause():
    pauses = [(10.0, 0.5), (20.0, 0.4)]
    assert snap(10.4, pauses) == 10.0


def test_snap_leaves_isolated_estimates_alone():
    assert snap(50.0, [(10.0, 0.5)]) == 50.0


def test_snap_picks_the_closest_pause():
    assert snap(12.0, [(10.0, 0.5), (12.6, 0.4), (20.0, 0.3)]) == 12.6


def test_speech_bounds_skips_leading_and_trailing_silence():
    wav = np.concatenate([_silence(3), _speech(5), _silence(2)])
    start, end = speech_bounds(wav, SR)
    assert start == pytest.approx(3.0, abs=0.15)
    assert end == pytest.approx(8.0, abs=0.15)


def test_speech_bounds_handles_all_silence():
    start, end = speech_bounds(_silence(4), SR)
    assert (start, end) == (0.0, 4.0)


def test_speech_bounds_handles_gapless_audio():
    start, end = speech_bounds(_speech(4), SR)
    assert start == pytest.approx(0.0, abs=0.1)
    assert end == pytest.approx(4.0, abs=0.1)


# ------------------------------------------- sentence <-> time alignment

TRANSCRIPT = (
    "First sentence here. Second sentence follows it. "
    "Third one is quite a bit longer than the others are. Fourth ends it."
)


def _recording(seconds=20.0):
    """Speech with pauses roughly where the sentence boundaries fall."""
    parts = [_speech(4.5), _silence(0.4), _speech(4.5), _silence(0.4),
             _speech(6.0), _silence(0.4), _speech(3.8)]
    return ReferenceRecording(np.concatenate(parts), SR, TRANSCRIPT)


def test_splits_transcript_into_sentences():
    assert len(_recording().sentences) == 4


def test_proposal_stays_within_the_target_length():
    chosen = _recording().propose(seconds=10.0)
    assert chosen.duration <= 14.0
    assert chosen.transcript


def test_slice_returns_only_the_requested_sentences():
    chosen = _recording().slice_sentences(2, 3)
    assert chosen.transcript.startswith("Second sentence")
    assert chosen.transcript.endswith("others are.")
    assert "First sentence" not in chosen.transcript
    assert "Fourth" not in chosen.transcript


def test_slice_times_advance_with_sentence_position():
    rec = _recording()
    early, late = rec.slice_sentences(1, 1), rec.slice_sentences(4, 4)
    assert early.start < late.start


def test_out_of_range_sentences_are_clamped():
    chosen = _recording().slice_sentences(0, 99)
    assert chosen.first_sentence == 1
    assert chosen.last_sentence == 4


def test_reversed_range_does_not_produce_an_empty_clip():
    chosen = _recording().slice_sentences(3, 1)
    assert chosen.duration > 0
    assert chosen.transcript


def test_warns_when_the_clip_is_too_short():
    assert "10-20s" in _recording().slice_sentences(4, 4).warning


def test_warns_when_the_clip_is_too_long():
    parts = [_speech(20), _silence(0.4), _speech(20)]
    rec = ReferenceRecording(np.concatenate(parts), SR, TRANSCRIPT)
    assert "every chunk" in rec.slice_sentences(1, 4).warning


def test_empty_transcript_does_not_crash():
    rec = ReferenceRecording(_speech(5), SR, "")
    assert rec.sentences == []
    assert rec.slice_sentences(1, 1).transcript == ""


def test_rendered_slice_is_normalized_and_non_empty():
    rec = _recording()
    chosen = rec.slice_sentences(1, 2)
    audio = rec.render_slice(chosen.start, chosen.end)
    assert audio.size > 0
    assert np.max(np.abs(audio)) <= 1.0
