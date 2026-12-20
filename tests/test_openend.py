"""Cutting a clip so it stops in the middle of a phrase."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))

import openend as O  # noqa: E402


def tone(seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(O.SAMPLE_RATE * seconds)) / O.SAMPLE_RATE
    return (np.sin(2 * np.pi * 220 * t) * 0.5).astype(np.float32)


def test_the_alignment_puts_each_token_where_its_evidence_is():
    """Forced alignment of a known label, not the model's own transcript:
    a pseudo-label's mistakes would compound into the next model."""
    frames = [0, 1, 1, 0, 2, 2, 2, 0, 3]
    logits = np.full((len(frames), 4), -5.0)
    for t, win in enumerate(frames):
        logits[t, win] = 0.0
    logp = np.log(np.exp(logits) / np.exp(logits).sum(1, keepdims=True))
    assert O.forced_align(logp, [1, 2, 3]) == [(1, 2), (4, 6), (8, 8)]


def test_a_clip_too_short_for_its_label_aligns_to_nothing():
    logp = np.log(np.full((2, 4), 0.25))
    assert O.forced_align(logp, [1, 2, 3]) == []


def test_the_cut_lands_before_the_next_sound_not_after_it():
    """+80 ms scored well against the model and carried the next word's hamza
    into the audio. The model cannot judge what its own failure flatters."""
    assert O.MARGIN < 0
    spans = [("a", 0.0, 1.0), ("b", 1.0, 2.0)]
    out, label = O.cut_at(tone(), spans, 0)
    assert label == "a"
    assert out.size / O.SAMPLE_RATE < 1.0


def test_the_seam_is_faded_so_it_does_not_click():
    """A step at the end of every open clip is the cheapest cue there is, and
    it exists in no real recording."""
    spans = [("a", 0.0, 1.0), ("b", 1.0, 2.0)]
    out, _ = O.cut_at(tone(), spans, 0)
    assert abs(float(out[-1])) < 0.01
    assert float(np.abs(out[: -int(O.FADE * O.SAMPLE_RATE)]).max()) > 0.4


def test_a_word_end_outranks_a_mid_word_cut():
    spans = [(t, i * 0.5, i * 0.5 + 0.5) for i, t in
             enumerate(["a", "b", "a", "t", "a", "b", "a", "t"])]
    picks = O.candidates(spans, ends=[3], min_seconds=0.5, min_tail=0.2)
    assert picks[0] == 3


def test_a_boundary_an_assimilation_runs_through_is_never_cut():
    """2:4 at Hussary: `min` is `m̃ i` with no n -- the n is gone into the next
    word's doubled ra. Cutting after it leaves a vowel whose consonant is in
    the word just removed, and the gemination audibly begins before the token
    boundary. Heard as "a bit of r" at the end of the clip.

    I had argued a geminate cannot split because it is one token. True, and
    beside the point: the assimilation splits, not the geminate.
    """
    ends, fused = O.word_boundaries("2:4:1-2:4:8")
    assert ends == [7, 11, 15, 17, 24, 34, 38, 47]
    # Both boundaries of `min`: its tanween coming in, its n going out.
    assert sorted(fused) == [15, 17]
    assert 17 not in O.word_ends("2:4:1-2:4:8")
