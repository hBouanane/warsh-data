"""Strict and tolerant readings of the same recitation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
predict = pytest.importorskip("predict")


def test_tajweed_differences_are_forgiven_in_the_tolerant_reading():
    """Someone revising from memory who does not apply ikhfa says `n` where
    the reference has `ŋ`. Strict should show it; flagging it on every other
    word is what makes a checker unusable for its main purpose."""
    expected = "m i ŋ sˤ a: rˤ i ŋ Q"
    heard = "m i n sˤ a: r i n"

    assert len(predict.differences(expected, heard)) == 3
    assert predict.differences(predict.soften(expected),
                               predict.soften(heard)) == []


def test_real_letters_are_never_folded():
    """ص ض ط ظ look like the emphatic allophones and are not. Folding them
    would tell a learner that ص and س are the same sound, which is the
    opposite of what a checker is for."""
    for emphatic, plain in (("sˤ", "s"), ("dˤ", "d"), ("tˤ", "t"), ("ðˤ", "ð")):
        assert predict.soften(emphatic) == emphatic
        assert predict.differences(predict.soften(emphatic),
                                   predict.soften(plain)), emphatic


def test_madd_length_is_not_forgiven():
    """Short where long belongs is a letter error, not a tajweed nicety."""
    assert predict.differences(predict.soften("q a: l a"),
                               predict.soften("q a l a"))


def test_shadda_is_not_forgiven():
    assert predict.differences(predict.soften("ʕ a ll a m a"),
                               predict.soften("ʕ a l a m a"))


def test_qalqalah_disappears_rather_than_becoming_a_letter():
    """It is a release burst, not a sound of its own, so under tolerance it
    is dropped -- mapping it to some letter would invent a difference."""
    assert predict.soften("d Q") == "d"
    assert "Q" not in predict.soften("a b Q d Q")


def test_softening_is_idempotent():
    once = predict.soften("m i ŋ rˤ aˤ: lˤlˤ a Q")
    assert predict.soften(once) == once


def test_the_diff_describes_edits_in_the_terms_a_flag_would_use():
    assert predict.differences("q a: l a", "q a l a") == [
        "at 1: said 'a', expected 'a:'"]
    assert predict.differences("q u l", "q u l u") == ["at 3: added 'u'"]
    assert predict.differences("b i s m i", "b i s") == [
        "at 3: dropped 'm i'"]
