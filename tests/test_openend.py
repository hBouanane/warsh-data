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


def test_a_cut_is_refused_where_the_ending_reaches_into_the_next_word():
    """2:4 at Hussary has two assimilations and only one spoils the cut.

        hudan -> min       idgham bi-ghunnah     judged good by ear
        min -> rabbihim    idgham bila-ghunnah   an audible ra at the end

    `hudan` gives up its tanween, which drops at a stop in any case. `min`
    gives up its n, and `min` at a stop is `min`, never `mi`.
    """
    ends, fused = O.word_boundaries("2:4:1-2:4:8")
    assert ends == [7, 11, 15, 17, 24, 34, 38, 47]
    assert 15 not in fused
    assert 17 in fused


def test_ikhfa_is_refused_although_the_noon_is_still_there():
    """Ikhfa is not a merger -- the noon stays and only changes place, so
    going by the phonemiser's merger list missed it and `min` before a qaf
    came out cuttable. The hum is velar because the tongue is already where
    the qaf will be, which is a word that has not been said.
    """
    ends, fused = O.word_boundaries("2:3:1-2:3:12")
    assert 47 in fused


def test_heaviness_and_a_silent_prosthetic_hamza_are_not_losses():
    """Two things that look like a changed ending and are not: a raa heavy in
    context and light alone, and a word whose prosthetic hamza is silent when
    joined to what came before -- `allah` is `lˤlˤ aˤ: h i` in context against
    `ʔ a lˤlˤ aˤ: h` alone. Counting consonants refused a fifth of all word
    ends between them."""
    # al-hamdu: `ʔ a l ħ a m d Q` alone, and in context after a joined word
    # the prosthetic hamza is silent -- four consonants against five.
    assert O._keeps_its_letters("warsh", "1:1:1", "l ħ a m d u".split())
    # rabbi: heavy raa in context, and the comparison folds heaviness away.
    assert O._keeps_its_letters("warsh", "1:1:3", "r a bb i".split())


def test_a_taa_marbuta_is_not_a_missing_letter():
    """`as-salata` is `... t a` read on and `... h` stopped on -- the same
    letter said two ways. Comparing which consonant came last made the pausal
    rule itself look like loss, and refused the word six times across eight
    clips before anyone noticed."""
    salata = next((r for r in O.explain("2:3:1-2:3:12")
                   if r["alone"][-1:] == ["h"] and r["here"][-2:-1] == ["t"]),
                  None)
    assert salata is not None, "2:3 should contain a word ending in taa marbuta"
    assert salata["cut"], salata["why"]


def test_the_two_cases_the_ear_named():
    """Ikhfa refused by rule, idgham refused by a letter gone missing, and the
    ghunna cut after `hudan` kept."""
    # Found by their phonemes, not by their spelling: the first version of
    # this test wrote the shadda and the kasra in the other order and simply
    # failed to match.
    rows = O.explain("2:4:1-2:4:8")
    minn = next(r for r in rows if r["alone"] == ["m", "i", "n"])
    assert not minn["cut"]
    assert minn["why"] == "lost its final letter"
    assert minn["here"] == ["m̃", "i"]

    hudan = next(r for r in rows if r["here"] == ["h", "u", "d", "a"])
    assert hudan["cut"], "the ghunna cut was judged good by ear"

    ikhfa = [r for r in O.explain("2:3:1-2:3:12") if r["why"] == "ikhfaa"]
    assert ikhfa and not ikhfa[0]["cut"]
