"""The live page's judging: what surrounds a passage, and how sure to be."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
pytest.importorskip("torch")
from live import EXTRA, Recitation, ctc_score, endings_kept, own_part  # noqa: E402

TOKENS = "a b t d k l m n s i u h |".split()
WORDS = [{"text": w, "ref": f"1:1:{i + 1}", "phonemes": w}
         for i, w in enumerate(("k a t a b a", "l a h u", "m a l i k u",
                                "d a n i"))]


class Ear:
    def begin(self):
        return self


def say(sounds, unsure=(), sure=4.0, whole=False):
    """Judge as each sound arrives; ``unsure`` gives rivals: {n: (sound, nats)}."""
    r, unsure = Recitation(Ear(), TOKENS, WORDS, sure=sure,
                           whole=whole), dict(unsure)
    for n, t in enumerate(sounds):
        if r.over:
            break
        rows = np.full((2, len(TOKENS) + 1), -12.0, np.float32)
        rows[0, TOKENS.index(t) + 1] = rows[1, 0] = 0.0
        if n in unsure:
            other, behind = unsure[n]
            rows[0, TOKENS.index(other) + 1] = -behind
        r.at.append(len(r.probs))
        r.said.append(t)
        r.when.append(0.0)
        r.probs.extend(rows)
        r._judge(False)
    r._judge(True)
    return [r.done[i]["verdict"] for i in sorted(r.done)]


RIGHT = " ".join(w["phonemes"] for w in WORDS).split() + ["|"]


def test_a_right_reading_is_right():
    assert say(RIGHT) == ["ok"] * 4


def test_what_is_said_before_or_after_is_not_held_against_a_word():
    before = "b i s m i n i s i m | ".split()
    assert say(before + RIGHT) == ["ok"] * 4
    assert say(RIGHT + "a m i n |".split()) == ["ok"] * 4


def test_a_mistake_is_wrong_only_when_it_is_clear():
    at = RIGHT.index("h")
    wrong = RIGHT[:at] + ["d"] + RIGHT[at + 1:]
    assert say(wrong)[1] == "wrong"
    assert say(wrong, {at: ("h", 1.0)})[1] == "ok"
    assert say(wrong, {at: ("h", 9.0)})[1] == "wrong"


def test_judged_whole_an_unclear_word_passes_and_a_mistake_does_not():
    assert say(RIGHT, whole=True) == ["ok"] * 4
    before = "b i s m i n i s i m | ".split()
    assert say(before + RIGHT, whole=True) == ["ok"] * 4
    at = 2                                      # k a [t] a b a, said with i
    wrong = RIGHT[:at + 1] + ["i"] + RIGHT[at + 2:]
    assert say(wrong, whole=True) == ["wrong", "ok", "ok", "ok"]
    assert say(wrong, {at + 1: ("a", 0.5)}, whole=True) == ["ok"] * 4


def test_own_part_finds_the_word_in_a_longer_run():
    word = "l a h u".split()
    assert own_part(word + ["a"], word) == (0, 5)      # a stammer is its own
    run = "b i s m i".split()
    assert len(run) >= EXTRA and own_part(run + word, word) == (5, 9)


def test_ctc_score_prefers_what_was_said():
    p = np.log(np.full((3, 4), 0.05))
    p[0, 1] = p[1, 0] = p[2, 2] = np.log(0.85)
    assert ctc_score(p, [1, 2]) > ctc_score(p, [1, 3]) > ctc_score(p, [3, 3])


def test_a_word_can_be_played_from_where_it_was_said():
    r = Recitation(Ear(), TOKENS, WORDS, whole=True)
    r.at, r.samples = [10, 11, 20, 30], 32 * 640
    assert r._heard_at({"sounds": [2, 3]}) == [0.45, 1.28]
    assert r._heard_at({"sounds": [0, 1]}) == [0.05, 0.74]
    assert r._heard_at({"sounds": []}) is None


def test_what_is_said_when_an_ending_is_kept_at_a_stop():
    kept = lambda a, b: [" ".join(k) for k in endings_kept(a.split(),
                                                           b.split())]
    assert kept("n a s t a ʕ i: n", "n a s t a ʕ i: n u")[0].endswith("n u")
    assert kept("a ħ a d Q", "a ħ a d u")[0] == "a ħ a d u"
    assert kept("r a ħ m a h", "r a ħ m a t u")[0] == "r a ħ m a t u"
    assert kept("h u d a:", "h u d a") == ["h u d a n"]
    assert kept("h u d a:", "h u d a n") == ["h u d a n"]
    assert kept("m a n", "m a") == []          # its noon went into the next
    assert kept("f i:", "f i:") == []


STOP = [{"text": w, "ref": f"1:1:{i + 1}", "phonemes": w,
         "rule": {"on": {off: w}, "first": set(), "last": "", "lips": []}, "forms": {
             ("join", "join"): w, ("join", "stop"): off,
             ("start", "join"): w, ("start", "stop"): off}}
        for i, (w, off) in enumerate((("k a t a b a", "k a t a b"),
                                      ("l a h u", "l a h"),
                                      ("m a l i k u", "m a l i k")))]


def stopping(sounds):
    r = Recitation(Ear(), TOKENS, STOP, whole=True)
    r._whole = lambda i, w: {**w, "rule": STOP[i]["rule"], "doubt": 0.0,
                             "kept": r._kept(i, {
                                 **w, "rule": STOP[i]["rule"], "sounds": [
                                     r.sound + n for n in w["sounds"]]})}
    for n, t in enumerate(sounds):
        rows = np.full((2, len(TOKENS) + 1), -12.0)
        rows[0, TOKENS.index(t) + 1] = 0.0
        rows[1, 0] = 0.0
        r.at.append(len(r.probs)), r.said.append(t), r.when.append(0.0)
        r.probs.extend(rows)
    r._judge(True)
    return sorted(r.stops), [i for i, v in r.done.items()
                             if (v["kept"] or 0) > 2]


def test_a_stop_is_shown_and_its_vowel_is_a_mistake():
    read = "k a t a b a l a h u m a l i k |".split()
    assert stopping(read) == ([2], [])
    right = "k a t a b a l a h | m a l i k |".split()
    assert stopping(right) == ([1, 2], [])
    said = "k a t a b a l a h u | m a l i k u |".split()
    assert stopping(said) == ([1, 2], [1, 2])
