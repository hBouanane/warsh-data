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


def test_a_stop_before_a_word_says_nothing_about_that_word():
    """Found by reciting into the UI: a pause mid-ayah flagged the word that
    came *after* it as "stopped here without dropping the ending", when its
    ending had not been reached yet. The reciter paused and then said the
    word, which is not an error of any kind.
    """
    assert word_verdict("j a d a j h i".split(),
                        "| j a d a j h i".split()) == ("ok", "")


def test_the_stop_lands_on_the_word_it_follows():
    """The same line that invented the false alarm also hid the real error:
    the stop was attributed forward, so the word actually stopped on was
    judged as though no stop had been heard, and its sounded ending passed.
    One false alarm and one miss from one misplaced token.
    """
    words = [{"text": "bajna", "phonemes": "b a j n a"},
             {"text": "jadajhi", "phonemes": "j a d a j h i"}]

    stopped = judge_words(words, "b a j n a | j a d a j h i")
    assert stopped[0]["heard"] == "b a j n a |"
    assert stopped[0]["verdict"] == "minor"
    assert stopped[0]["detail"] == "stopped here without dropping the ending"
    # The word after the pause is untouched by it.
    assert stopped[1]["heard"] == "j a d a j h i"
    assert stopped[1]["verdict"] == "ok"

    # The same stop with the ending correctly dropped is correct reading,
    # and still lands on the word it follows.
    pausal = judge_words(words, "b a j n | j a d a j h i")
    assert pausal[0]["heard"] == "b a j n |"
    assert [w["verdict"] for w in pausal] == ["ok", "ok"]


def test_several_stops_each_land_on_their_own_word():
    """A reciter revising from memory stops often. Every stop has to find its
    own word, or one pause shifts the rest of the ayah."""
    words = [{"text": "one", "phonemes": "b a"},
             {"text": "two", "phonemes": "d a"},
             {"text": "three", "phonemes": "k a"}]
    judged = judge_words(words, "b a | d a | k a |")
    assert [w["heard"] for w in judged] == ["b a |", "d a |", "k a |"]
    # Each stopped on a sounded ending, so each is reported -- none shifted.
    assert [w["verdict"] for w in judged] == ["minor"] * 3


def test_an_added_sound_still_goes_to_the_word_it_precedes():
    """Only the stop moves backward. An inserted phoneme belongs where it was
    said, and routing everything backward would misattribute real errors."""
    words = [{"text": "one", "phonemes": "b a"},
             {"text": "two", "phonemes": "d a"}]
    judged = judge_words(words, "b a ʔ d a")
    assert judged[1]["heard"] == "ʔ d a"
    assert judged[1]["verdict"] == "wrong"


def test_tafkheem_colours_the_vowel_it_does_not_lengthen_it():
    """The velarised laam of the name colours the vowel after it. Same vowel,
    same length -- reported as "held a different length", which was not even
    the right complaint."""
    assert word_verdict("ll a: h u".split(), "lˤlˤ aˤ: h u".split()) == ("ok", "")


def test_a_word_begun_after_a_stop_may_sound_its_hamzat_wasl():
    """Hamzat wasl is elided reading on and sounded when begun from rest. The
    reference carries the continuous form, so a reciter who stops at the end
    of an ayah and starts the next says one sound it does not carry --
    correctly. Reported as written it is "added ʔ", a false alarm on the most
    ordinary thing anyone does.
    """
    words = [{"text": "alm", "phonemes": "ʔ a l i f l a: m̃ i: m a"},
             {"text": "allah", "phonemes": "ll a: h u"}]

    stopped = judge_words(words, "ʔ a l i f l a: m̃ i: m | ʔ a lˤlˤ aˤ: h u")
    assert [w["verdict"] for w in stopped] == ["ok", "ok"]
    assert stopped[0]["heard"].endswith("|")

    # Read straight through, the wasl vowel is on the first word and the
    # second starts at its consonant. Also correct.
    joined = judge_words(words, "ʔ a l i f l a: m̃ i: m a lˤlˤ aˤ: h u")
    assert [w["verdict"] for w in joined] == ["ok", "ok"]


def test_the_stop_still_finds_its_word_when_a_restart_follows_it():
    """The stop and the restart hamza together read as a replacement rather
    than an insertion, so the stop went forward with them and the word that
    was stopped on kept its sounded ending unreported."""
    words = [{"text": "alm", "phonemes": "ʔ a l i f l a: m̃ i: m a"},
             {"text": "allah", "phonemes": "ll a: h u"}]
    judged = judge_words(words, "ʔ a l i f l a: m̃ i: m a | ʔ a lˤlˤ aˤ: h u")
    assert judged[0]["heard"].endswith("m a |")
    assert judged[0]["verdict"] == "minor"
    assert judged[0]["detail"] == "stopped here without dropping the ending"
    assert judged[1]["verdict"] == "ok"


def test_an_added_hamza_without_a_stop_is_still_an_error():
    """Only a word begun from silence is excused. The same hamza read on is
    a different word -- it is most of what separates Warsh from Hafs."""
    words = [{"text": "one", "phonemes": "b a"},
             {"text": "two", "phonemes": "ll a: h u"}]
    judged = judge_words(words, "b a ʔ a lˤlˤ aˤ: h u")
    assert judged[1]["verdict"] == "wrong"


def test_a_word_with_a_hamza_of_its_own_keeps_being_judged_after_a_stop():
    """The excuse is for a hamza the stop created, not for one the word has.
    A missing hamza is a different reading, stop or no stop."""
    words = [{"text": "one", "phonemes": "b a"},
             {"text": "two", "phonemes": "ʔ a ħ a d"}]
    assert judge_words(words, "b a | ʔ a ħ a d")[1]["verdict"] == "ok"
    assert judge_words(words, "b a | ħ a d")[1]["verdict"] == "wrong"


def test_a_stop_may_drop_the_tanween_and_the_wasl_vowel_together():
    """Surah 112 read into its second ayah carries the tanween and then the
    kasra that joins it: ``ahadu-ni-llahu``. A reciter who stops at the ayah
    end says ``ahad`` -- three tokens gone, with qalqalah on the daal -- and
    _pausal, which compared against one dropped vowel only, called a correct
    stop a different word.
    """
    want = "ʔ a ħ a d u n i".split()
    assert word_verdict(want, "ʔ a ħ a d Q |".split()) == ("ok", "")
    # Read on, the full ending is there and is also correct.
    assert word_verdict(want, "ʔ a ħ a d u n i".split()) == ("ok", "")
    # Stopped with the ending still sounded is the one thing to report.
    assert word_verdict(want, "ʔ a ħ a d u n i |".split()) == (
        "minor", "stopped here without dropping the ending")


def test_a_dropped_tanween_is_judged_by_whether_a_stop_was_heard():
    """The detail always said "correct at a stop" without being able to see
    one. It can now, so the claim is checked instead of assumed."""
    want = "ʔ a ħ a d u n".split()
    assert word_verdict(want, "ʔ a ħ a d |".split()) == ("ok", "")
    assert word_verdict(want, "ʔ a ħ a d".split()) == (
        "minor", "tanween dropped with no stop heard")


def test_a_stop_does_not_excuse_a_missing_consonant():
    """The ending is what a stop changes. Everything else is still the word."""
    assert word_verdict("ʔ a ħ a d u n i".split(),
                        "ʔ a ħ |".split())[0] == "wrong"
    assert word_verdict("rˤ a bb u k a".split(),
                        "rˤ a bb |".split())[0] == "wrong"
