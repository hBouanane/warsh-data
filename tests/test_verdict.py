"""The word is the unit, and the line is the consonant skeleton."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from verdict import (STATES, judge_words, summarise,  # noqa: E402
                     word_verdict)


def v(expected: str, heard: str) -> str:
    return word_verdict({s: expected.split() for s in STATES},
                        ("join", "join"), heard.split())[0]


def word(text, joined, stopped=None, started=None, alone=None):
    """A reference word with its forms spelled out, as forms.py gives them."""
    stopped = joined if stopped is None else stopped
    started = joined if started is None else started
    return {"text": text, "phonemes": joined, "forms": {
        ("join", "join"): joined, ("join", "stop"): stopped,
        ("start", "join"): started,
        ("start", "stop"): stopped if alone is None else alone}}


def said(words, heard):
    return [(w["verdict"], w["detail"]) for w in judge_words(words, heard)]


OK = ("ok", "")
SOUNDED = ("minor", "stopped here without dropping the ending")


# ------------------------------------------------- what must not be flagged

def test_a_glide_written_as_a_madd_is_the_same_sound():
    """``i j`` and ``i:`` are one sound spelled two ways -- a yaa after a
    kasra with no vowel of its own is the long i. Which one appears depends
    on how the text was pointed, not on what was recited."""
    assert v("m i j", "m i:") == "ok"
    assert v("m u w", "m u:") == "ok"


def test_tajweed_allophones_fold_to_their_letter():
    assert v("m i n", "m i ŋ") == "ok"        # ikhfa
    assert v("rˤ a b", "r a b") == "ok"       # tafkheem
    assert v("ʔ a ħ a d", "ʔ a ħ a d Q") == "ok"   # qalqalah


def test_madd_is_its_own_tier_not_an_error():
    """The inventory cannot represent length: a: is a: at two counts or six.
    Worth reporting, never worth calling the word wrong."""
    assert v("q a: l", "q a l") == "minor"


# ----------------------------------------------------- what must be flagged

def test_a_hamza_is_not_optional():
    """Most of what separates Warsh from Hafs. One phoneme, but a different
    reading, so it counts as a consonant error."""
    assert v("a l a:", "a l ʔ a:") == "wrong"
    assert v("ʔ a l", "a l") == "wrong"


def test_tashil_is_still_a_hamza():
    """Warsh softens it; it does not remove it."""
    assert v("ʔ a l", "ʔ̞ a l") == "ok"


def test_emphatics_are_letters_not_rules():
    assert v("sˤ a m", "s a m") == "wrong"
    assert v("t a m", "tˤ a m") == "wrong"


def test_a_nasal_inside_the_word_is_a_letter():
    """Only a *final* nasal is tanween."""
    assert v("m i n h", "m i h") == "wrong"


def test_a_different_consonant_is_a_different_word():
    assert v("l a m", "n a m") == "wrong"


# ------------------------------------------------------------- attribution

def _words():
    return [{"text": "قُلْ", "ref": "112:1:1", "phonemes": "q u l"},
            {"text": "هُوَ", "ref": "112:1:2", "phonemes": "h u w a"}]


def test_each_word_is_judged_on_its_own_phonemes():
    judged = judge_words(_words(), "q u l h u w a")
    assert [w["verdict"] for w in judged] == ["ok", "ok"]


def test_a_fault_lands_on_the_word_it_falls_in():
    judged = judge_words(_words(), "q u n h u w a")
    assert judged[0]["verdict"] == "wrong"
    assert judged[1]["verdict"] == "ok"


def test_a_word_carries_the_span_it_was_heard_in():
    """A flagged word the reciter cannot replay is one they must take on
    trust."""
    judged = judge_words(_words(), "q u l h u w a",
                         times=[0.0, 0.1, 0.2, 0.4, 0.5, 0.6, 0.7])
    assert judged[1]["start"] < judged[1]["end"]


def test_the_summary_counts_tiers_apart():
    judged = judge_words(_words(), "q u n h u w a")
    assert summarise(judged)["wrong"] == 1


# ------------------------------------------------------------ stop and start

RABBUKA = word("rabbuka", "rˤ a bb u k a", "rˤ a bb u k")
AHAD = word("ahadun", "ʔ a ħ a d u n i", "ʔ a ħ a d Q")
ALLAH = word("allahu", "ll a: h u", "ll a: h",
             "ʔ a lˤlˤ aˤ: h u", "ʔ a lˤlˤ aˤ: h")
LAM = word("lam", "l a m")


def test_a_stop_changes_which_form_the_word_is_held_to():
    assert said([RABBUKA, LAM], "rˤ a bb u k | l a m") == [OK, OK]
    assert said([RABBUKA, LAM], "rˤ a bb u k a l a m") == [OK, OK]
    assert said([RABBUKA, LAM], "rˤ a bb u k a | l a m") == [SOUNDED, OK]
    assert said([RABBUKA, LAM], "rˤ a bb u k l a m") == [
        ("minor", "read with its stopping form, but no stop was heard"), OK]


def test_a_stop_changes_how_the_next_word_begins():
    """112:1 into 112:2 -- ahad(un), allahu -- all four ways of reading it."""
    words = [AHAD, ALLAH]
    assert said(words, "ʔ a ħ a d u n i ll a: h u") == [OK, OK]
    assert said(words, "ʔ a ħ a d Q | ʔ a lˤlˤ aˤ: h |") == [OK, OK]
    assert said(words, "ʔ a ħ a d u n i | ʔ a lˤlˤ aˤ: h |") == [SOUNDED, OK]
    # Its starting hamza is wrong where nothing was stopped on...
    assert said(words, "ʔ a ħ a d u n i ʔ a lˤlˤ aˤ: h |")[1] == (
        "minor", "read with its starting form, but no stop came before it")
    # ...and so is leaving it out where something was.
    assert said(words, "ʔ a ħ a d Q | ll a: h |")[1] == (
        "minor", "started here with its joined form")


def test_an_ending_that_changes_rather_than_drops_needs_no_rule():
    """huwa stops as huu, kufu'an as kufu'aa. Neither is a dropped vowel."""
    huwa = word("huwa", "h u w a", "h u:")
    kufuan = word("kufuan", "k u f u ʔ a n", "k u f u ʔ a:")
    assert said([huwa, kufuan], "h u: | k u f u ʔ a: |") == [OK, OK]
    assert said([huwa, kufuan], "h u w a | k u f u ʔ a n |") == [
        SOUNDED, SOUNDED]


def test_every_stop_lands_on_the_word_it_follows():
    words = [word("one", "b a", "b"), word("two", "d a", "d"),
             word("three", "k a", "k")]
    judged = judge_words(words, "b a | d | k a |")
    assert [w["heard"] for w in judged] == ["b a |", "d |", "k a |"]
    assert [w["verdict"] for w in judged] == ["minor", "ok", "minor"]


def test_an_added_sound_still_goes_to_the_word_it_precedes():
    judged = judge_words([word("one", "b a"), word("two", "d a")],
                         "b a ʔ d a")
    assert judged[1]["heard"] == "ʔ d a"
    assert judged[1]["verdict"] == "wrong"


def test_a_stop_does_not_excuse_a_real_error():
    assert said([AHAD, LAM], "ʔ a ħ | l a m")[0][0] == "wrong"
    assert said([RABBUKA, LAM], "rˤ a bb | l a m")[0][0] == "wrong"
    assert said([LAM, AHAD], "l a m | ħ a d Q |")[1][0] == "wrong"


def test_a_recording_that_ends_without_a_stop_is_not_judged_on_it():
    """The audio ran out; whether the reciter stopped is not known."""
    assert said([LAM, RABBUKA], "l a m rˤ a bb u k") == [OK, OK]
    assert said([LAM, RABBUKA], "l a m rˤ a bb u k a") == [OK, OK]


def test_stopping_before_the_end_of_the_range_leaves_the_stop_where_it_was():
    """The stop used to be handed to a word further on that was never read,
    and the last word that was read lost its reason for dropping its ending."""
    judged = judge_words([AHAD, ALLAH, LAM, RABBUKA], "ʔ a ħ a d Q |")
    assert judged[0]["verdict"] == "ok"
    assert [w["heard"] for w in judged[1:]] == ["", "", ""]


def test_a_skipped_word_does_not_disturb_the_ones_after_it():
    judged = said([LAM, AHAD, RABBUKA, LAM], "l a m rˤ a bb u k a l a m |")
    assert judged[1][0] == "wrong"
    assert [judged[0], judged[2], judged[3]] == [OK, OK, OK]


def test_nothing_heard_and_a_long_reference_are_both_survivable():
    assert judge_words([], "l a m |") == []
    assert [w["verdict"] for w in judge_words([LAM], "")] == ["wrong"]
    assert judge_words([LAM] * 3000, "l a m |")[0]["verdict"] == "ok"


def test_tafkheem_colours_the_vowel_it_does_not_lengthen_it():
    assert v("ll a: h u", "lˤlˤ aˤ: h u") == "ok"
