"""Going back to a word: only the last reading of it is judged."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from again import last_reading  # noqa: E402

WORDS = [{"text": w, "phonemes": w} for w in (
    "k a t a b a", "l a h u", "m a l i k u", "d a n i", "s i b u h a",
    "n u m i d a", "h a s u b i", "t i l a m u")]
ALL = [w["phonemes"].split() for w in WORDS]


def said(*parts):
    """Each part ``(from, to)`` in words, or sounds as they are."""
    out = []
    for p in parts:
        out += p.split() if isinstance(p, str) else sum(ALL[p[0]:p[1]], [])
    return out


def judged(heard):
    return [heard[i] for i in last_reading(WORDS, heard)]


def test_a_straight_reading_is_left_alone():
    for heard in (said((0, 8)), said((0, 3), "|", (3, 8), "|"),
                  said("b i s m i |", (0, 4)), said((0, 2)), []):
        assert last_reading(WORDS, heard) == list(range(len(heard)))


def test_going_back_leaves_the_last_reading():
    assert judged(said((0, 4), (2, 8))) == said((0, 8))
    assert judged(said((0, 4), "|", (2, 8))) == said((0, 8))
    assert judged(said((0, 3), "|", (2, 6), "|", (3, 8))) == said((0, 8))


def test_a_word_begun_badly_and_said_again():
    assert judged(said((0, 2), "m a l i |", (2, 8))) == said((0, 8))
    assert judged(said((0, 2), "m a d i s u |", (2, 8))) == said((0, 8))


def test_a_mistake_is_not_taken_for_going_back():
    for wrong in ("m a l u k u", "m a l i", "m i n a k u", "b a d i s"):
        heard = said((0, 2), wrong, (3, 8))
        assert judged(heard) == heard


def test_a_passage_left_out_stays_left_out():
    heard = said((0, 2), (5, 8))
    assert judged(heard) == heard
