"""Two heads in one verdict: letters and vowels in red, the tilted e in amber."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

pytest.importorskip("torch")

from compare_models import second_opinion  # noqa: E402
from verdict import judge_words, word_verdict  # noqa: E402


def words(*forms):
    return [{"ref": f"1:1:{i}", "text": f, "phonemes": f,
             "forms": {(a, b): f for a in ("join", "start")
                       for b in ("join", "stop")}}
            for i, f in enumerate(forms, 1)]


def both(expected, main, early, sure):
    judged = judge_words(words(*expected), main)
    early = early.split()
    return second_opinion(judged, early, [sure] * len(early))


def test_a_letter_the_final_head_repaired_is_red():
    out = both(["ʔ a ll a ð i:", "x a l a q a"], "ʔ a ll a ð i: x a l a q a",
               "ʔ a ll a d i: x a l a q a", 0.95)
    assert [w["verdict"] for w in out] == ["wrong", "ok"]
    assert "d, not ð" in out[0]["detail"]


def test_an_unsure_early_head_says_nothing_about_a_letter():
    out = both(["ʔ a ll a ð i:"], "ʔ a ll a ð i:", "ʔ a ll a d i:", 0.85)
    assert out[0]["verdict"] == "ok"


def test_the_early_head_is_not_believed_about_the_tilted_e():
    out = both(["ʔ a ʕ m ɛ:"], "ʔ a ʕ m ɛ:", "ʔ a ʕ m a:", 0.99)
    assert out[0]["verdict"] == "ok"


def test_the_early_head_never_clears_what_the_final_head_objects_to():
    out = both(["x a l a q a"], "x a l a k a", "x a l a q a", 1.0)
    assert out[0]["verdict"] == "wrong"


def judge(expected, heard):
    forms = {state: form.split()
             for state, form in words(expected)[0]["forms"].items()}
    return word_verdict(forms, ("join", "join"), heard.split())


def test_a_wrong_vowel_is_red_and_named():
    verdict, detail = judge("t a r ɛ:", "t u r ɛ:")
    assert (verdict, detail) == ("wrong", "wrong vowel: u instead of a")


def test_the_final_head_hearing_a_plain_aa_is_amber():
    verdict, detail = judge("ʔ a ʕ m ɛ:", "ʔ a ʕ m a:")
    assert verdict == "minor" and "ɛ:" in detail
