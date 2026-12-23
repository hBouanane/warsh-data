"""Going from one passage into another where nothing can be heard of it."""

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from reorder import RATE, Index, closure, go_on, joinable, meet  # noqa: E402

ONE = "m a l i t a b u n a |".split()
OTHER = "s u n i l i t u r i: d a |".split()


def reciting(n, each=0.1, hush=None, pitch=200.0, loud=0.3):
    """A tone, silent while the ``hush``-th sound's mouth is shut."""
    t = np.arange(int(n * each * RATE)) / RATE
    wave = loud * np.sin(2 * np.pi * pitch * t).astype(np.float32)
    if hush is not None:
        wave[int((hush * each) * RATE):int((hush * each + 0.04) * RATE)] = 0
    return wave, [(i + 0.5) * each for i in range(n)]


def test_joins_only_at_a_voiceless_closure_between_whole_pieces():
    assert joinable(ONE, 4)
    assert not joinable(ONE, 6)                       # b hums
    assert not joinable("a t a b u n a".split(), 1)   # nothing kept before it
    assert not joinable("m a | t a b u n a".split(), 3)


def test_only_the_same_reciter_and_what_follows_is_new():
    index = Index([("a", ONE), ("a", OTHER), ("b", OTHER), ("a", ONE)])
    found = index.options("a", ONE, 0)
    assert [(i, p.clip, p.i) for i, p in found] == [(4, 1, 6)]


def test_a_sound_that_is_not_quiet_is_not_cut():
    wave, times = reciting(11)
    assert closure(wave, times, 4) is None
    wave, times = reciting(11, hush=4)
    assert 0.40 < closure(wave, times, 4) / RATE < 0.44


def test_both_are_cut_at_the_same_moment():
    one, t1 = reciting(11, hush=4)
    other, t2 = reciting(12, hush=6)
    assert meet(one, t1, 4, other, t2, 6)
    late = list(t2)
    late[6] += 0.05
    assert meet(one, t1, 4, other, late, 6) is None


def test_what_is_made_is_one_then_the_other_without_a_jump():
    one, t1 = reciting(11, hush=4, pitch=200)
    other, t2 = reciting(12, hush=6, pitch=400, loud=0.1)
    a, b = meet(one, t1, 4, other, t2, 6)
    wave, moved = go_on(one, a, other, b)
    assert abs(wave.size - (a + other.size - b)) <= 1
    assert abs((t2[7] + moved) - 0.55) < 0.02
    peak = lambda x: np.abs(np.fft.rfft(x)).argmax() * RATE / x.size
    assert abs(peak(wave[:a - 200]) - 200) < 10
    assert abs(peak(wave[a + 1000:]) - 400) < 10
    assert abs(np.abs(wave[a + 1000:]).max() - 0.3) < 0.03     # as loud
    assert np.abs(np.diff(wave)).max() < 0.1


def test_a_lesson_that_goes_on_is_taught_by_both(tmp_path):
    pytest.importorskip("torch")
    from teach import Heard, write_part
    from train_ctc import Clip, Vocab
    from train_student import Lessons

    vocab = Vocab(sorted(set(ONE + OTHER)))
    waves = {"x": reciting(11, hush=4)[0], "y": reciting(13, hush=6)[0]}

    def row(name, tokens):
        n = int(len(tokens) * 0.1 / 0.02)
        ids, at = np.zeros((n, 2), np.uint8), []
        probs = np.tile(np.array([1.0, 0.0], np.float16), (n, 1))
        for i, t in enumerate(tokens):
            at.append(int((i + 0.5) * 5))
            ids[at[-1]] = (vocab.encode(t)[0], 0)
            probs[at[-1]] = (0.9, 0.1)
        return {"name": name, "ids": ids, "probs": probs, "over": 0,
                "at": np.array(at, np.int16)}
    write_part(tmp_path, [row("x", ONE), row("y", OTHER)])

    class Store:
        spans = {}

        def waveform(self, clip):
            return waves[clip.example_id]

    clips = [Clip("x", ["x"], "r/1", "r", 1.1, " ".join(ONE)),
             Clip("y", ["y"], "r/2", "r", 1.3, " ".join(OTHER))]
    lessons = Lessons(clips, Store(), vocab, Heard(tmp_path), augment=False,
                      reorder=1.0)
    got = lessons[0]
    want = ONE[:4] + OTHER[6:]
    assert got["moved"] and got["tokens"] == want
    assert got["labels"] == vocab.encode(" ".join(want))
    said = [vocab.tokens[t - 1] for t in got["teacher"].argmax(-1) if t]
    assert said == want                          # none lost, none twice
    lessons.reorder = 0.0
    assert lessons[0]["tokens"] == ONE and not lessons[0]["moved"]


def test_another_tone_is_as_loud_and_as_long():
    import random

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from warshdata.augment import change_tone

    wave = reciting(11)[0]
    new = change_tone(wave, random.Random(1))
    assert new.size == wave.size and not np.allclose(new, wave, atol=1e-4)
    assert abs(np.std(new) / np.std(wave) - 1) < 0.01
