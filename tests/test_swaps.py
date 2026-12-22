"""A changed sound is the donor's, in the host's place, and is labelled so."""

import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import swaps  # noqa: E402

HOST = "ll a ð i: n a |".split()
DONOR = "m a d i: n a |".split()


def tone(freqs, each=0.12):
    t = np.arange(int(each * swaps.RATE)) / swaps.RATE
    return np.concatenate([np.sin(2 * np.pi * f * t) for f in freqs]
                          ).astype("float32") * 0.3


def times(n, each=0.12):
    return [each * (i + 0.5) for i in range(n)]


def test_only_the_same_reciter_and_the_same_neighbours_lend():
    d = swaps.Donors([("a", HOST), ("a", DONOR), ("b", DONOR)])
    (other, places), = d.options("a", HOST, 2)
    assert other == "d" and [p.clip for p in places] == [1]
    assert d.options("c", HOST, 2) == []
    assert d.options("a", "ll u ð i: n a |".split(), 2) == []


def test_a_sound_at_a_stop_or_a_sukun_is_left_alone():
    assert not swaps.swappable("a d |".split(), 1)
    assert not swaps.swappable("a d Q r".split(), 1)
    assert not swaps.swappable("a d n a".split(), 1)
    assert swaps.swappable("a d a".split(), 1)


def test_the_sound_is_replaced_and_the_rest_is_not():
    f = [300, 500, 900, 500, 700, 500, 250]
    g = list(f); g[2] = 2000
    d = swaps.Donors([("a", HOST), ("a", DONOR)])
    changes = d.choose("a", HOST, random.Random(0))
    assert [(i, o) for i, o, _ in changes] == [(2, "d")]
    wave, tokens, made = swaps.apply(tone(f), HOST, times(7), changes,
                                     lambda n: (tone(g), times(7)))
    assert made == 1 and tokens == "ll a d i: n a |".split()
    assert abs(wave.size - tone(f).size) < 0.02 * swaps.RATE
    part = wave[int(0.26 * swaps.RATE):int(0.34 * swaps.RATE)]
    peak = np.abs(np.fft.rfft(part)).argmax() * swaps.RATE / part.size
    assert abs(peak - 2000) < 60
    assert np.abs(np.diff(wave)).max() < 0.3       # no click at the joins


def test_aligning_finds_each_token_where_it_is_said():
    p = np.full((30, 4), 0.01); p[:, 0] = 0.97
    for t, k in ((4, 1), (11, 2), (12, 2), (20, 2), (27, 3)):
        p[t] = 0.01; p[t, k] = 0.97 if t != 11 else 0.6
    assert swaps.align(np.log(p), [1, 2, 2, 3]) == [4, 12, 20, 27]


def test_a_long_label_is_aligned_to_its_end():
    ids = [1 + n % 3 for n in range(150)]
    p = np.full((320, 4), 0.01)
    p[:, 0] = 0.97
    for n, k in enumerate(ids):
        p[2 * n + 5] = 0.01
        p[2 * n + 5, k] = 0.97
    assert swaps.align(np.log(p), ids) == [2 * n + 5 for n in range(150)]
