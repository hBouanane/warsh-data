import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import whole  # noqa: E402

TOKENS = ["a", "i", "d", "ð", "dd", "l", "m", "|"]
IDS = {t: i + 1 for i, t in enumerate(TOKENS)}


def said(*frames):
    """Log probabilities: a dict of sounds a frame, the rest near nothing."""
    p = np.full((len(frames), len(TOKENS) + 1), 1e-6)
    for row, f in zip(p, frames):
        for t, v in f.items():
            row[IDS[t] if t else 0] = v
    return np.log(p / p.sum(-1, keepdims=True))


def word(text):
    forms = {(i, o): text for i in ("join", "start") for o in ("join", "stop")}
    return {"text": text, "ref": "1:1:1", "forms": forms}


def one(*frames, text="l a d i"):
    probs = said(*frames)
    n = len(text.split())
    at = [f for f in range(len(probs)) if probs[f].argmax()]
    heard = [TOKENS[probs[f].argmax() - 1] for f in at]
    return whole.score(probs, at, {"sounds": list(range(len(heard))),
                                   "heard": " ".join(heard),
                                   "expected": text},
                       IDS, whole.confusions(TOKENS)), n


CLEAR = ({"l": 1}, {"": 1}, {"a": 1}, {"": 1}, {"d": 1}, {"": 1}, {"i": 1})


def test_a_clear_word_is_not_doubted():
    s, _ = one(*CLEAR)
    assert whole.doubt(s) < -5


def test_a_near_mistake_is_named():
    wrong = [*CLEAR]
    wrong[4] = {"ð": 1}
    s, _ = one(*wrong)
    assert s["instead"] == "d → ð" and whole.doubt(s) > 5


def test_an_unclear_letter_leans_little_either_way():
    unclear = [*CLEAR]
    unclear[4] = {"d": 0.45, "ð": 0.55}
    s, _ = one(*unclear)
    assert abs(s["near"]) < 1          # written down it would simply be ð


def test_a_lost_doubling_is_a_near_mistake():
    s, _ = one(*CLEAR, text="l a dd i")
    assert s["instead"] == "dd → d" and whole.doubt(s) > 5


def test_a_word_not_read_is_doubted_most():
    s = whole.score(said({"": 1}), [], {"sounds": [], "heard": "",
                                        "expected": "l a"}, IDS, {})
    assert whole.doubt(s) > 1e6


def test_the_hamza_of_hafs_is_no_long_vowel():
    names = ["u:", "u", "ʔ", "m", "i", "n"]
    ids = {t: i + 1 for i, t in enumerate(names)}

    def logs(text):
        rows = np.full((2 * len(text.split()) + 1, len(ids) + 1), 1e-4)
        rows[::2, 0] = 1
        for k, t in enumerate(text.split()):
            rows[2 * k + 1, ids[t]] = 1
        return np.log(rows / rows.sum(1, keepdims=True))

    for heard, wrong in (("m u: m i n", False), ("m u ʔ m i n", True)):
        n = len(heard.split())
        s = whole.score(logs(heard), [2 * k + 1 for k in range(n)],
                        {"sounds": list(range(n)), "heard": heard,
                         "expected": "m u: m i n"}, ids, {})
        assert (whole.doubt(s) > 4) == wrong


def test_two_other_letters_are_another_word():
    names = ["a", "l", "i:", "m", "ʕ", "ðˤ", "u", "n"]
    ids = {t: i + 1 for i, t in enumerate(names)}

    def judged(heard):
        ts = heard.split()
        rows = np.full((2 * len(ts) + 1, len(ids) + 1), 5e-4)
        rows[::2, 0] = 1
        for k, t in enumerate(ts):
            rows[2 * k + 1, ids[t]] = 1
        return whole.score(np.log(rows / rows.sum(1, keepdims=True)),
                           [2 * k + 1 for k in range(len(ts))],
                           {"sounds": list(range(len(ts))), "heard": heard,
                            "expected": "a l i: m u n"}, ids, {})

    assert whole.doubt(judged("a l i: m u n")) < 0
    other = judged("ʕ a ðˤ i: m u n")
    assert whole.doubt(other) > 4 and other["instead"] == ""
    assert whole.letters_apart("dˤdˤ a: ll i: n".split(),
                               "dˤ a l i: ñ".split()) == 0


def test_a_letter_lost_with_its_bounce_is_one_letter():
    from simple import simple_words

    names = ["m", "a", "q", "Q", "r", "b", "t", "h", "i", "n", "|"]
    ids = {t: i + 1 for i, t in enumerate(names)}
    join, stop = "m a q Q r a b a t i n", "m a q Q r a b a h"
    rule = simple_words([{"text": "", "ref": "90:15:3", "phonemes": stop, "forms": {
        (i, o): stop if o == "stop" else join
        for i in ("join", "start") for o in ("join", "stop")}}])[0]["rule"]
    for heard, wrong in ((stop, False), ("m a q r a b a h", False),
                         ("m a t r a b a h", True)):
        ts = heard.split()
        rows = np.full((2 * len(ts) + 1, len(ids) + 1), 5e-4)
        rows[::2, 0] = 1
        for k, x in enumerate(ts):
            rows[2 * k + 1, ids[x]] = 1
        s = whole.score(np.log(rows / rows.sum(1, keepdims=True)),
                        [2 * k + 1 for k in range(len(ts))],
                        {"sounds": list(range(len(ts))), "heard": heard,
                         "expected": stop, "rule": rule}, ids, {})
        assert (whole.doubt(s) > 4) == wrong, heard
