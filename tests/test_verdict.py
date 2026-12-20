"""The word is the unit, and the line is the consonant skeleton."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from verdict import judge_words, summarise, word_verdict  # noqa: E402


def v(expected: str, heard: str) -> str:
    return word_verdict(expected.split(), heard.split())[0]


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


def test_tanween_depends_on_whether_the_reciter_stopped():
    """A final n is sounded carrying on and dropped at a stop. Both readings
    are correct, and which is right is not a property of the word."""
    assert v("a b d u n", "a b d u") == "minor"
    assert v("a b d u", "a b d u n") == "minor"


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


def test_a_stop_is_never_an_error_either_way():
    """Pausing for breath is not a wrong word, a wrong ayah or a wrong
    diacritic. Flagging it is a false alarm on correct recitation."""
    want = "rˤ a bb a k".split()
    assert word_verdict(want, "rˤ a bb a k |".split())[0] == "ok"
    assert word_verdict("rˤ a bb a k |".split(), want)[0] == "ok"


def test_the_pausal_form_at_a_stop_is_correct_not_a_missing_vowel():
    """rabbuka read at a waqf is rabbuk, and that is the right reading."""
    want = "rˤ a bb u k a".split()
    assert word_verdict(want, "rˤ a bb u k |".split()) == ("ok", "")
    # ...but the same vowel dropped with no stop heard is still reported.
    assert word_verdict(want, "rˤ a bb u k".split())[0] == "minor"


def test_a_real_error_is_still_caught_through_a_stop():
    assert word_verdict("rˤ a bb a k".split(),
                          "rˤ a bb a k ʔ |".split())[0] == "wrong"


def test_stopping_with_the_ending_still_sounded_is_reported():
    """A stop takes the pausal form. This is the one thing about a stop worth
    telling the reciter, and the exact opposite of the pausal case: there the
    vowel is gone and a stop was heard, which is right."""
    want = "rˤ a bb u k a".split()
    assert word_verdict(want, "rˤ a bb u k a |".split()) == (
        "minor", "stopped here without dropping the ending")
    # The same stop with the ending dropped is correct reading.
    assert word_verdict(want, "rˤ a bb u k |".split())[0] == "ok"
    # And a word whose reference form is already pausal cannot trigger it.
    assert word_verdict("rˤ a bb a k".split(), "rˤ a bb a k |".split())[0] == "ok"
