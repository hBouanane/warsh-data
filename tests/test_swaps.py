import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import swaps  # noqa: E402

RATE = swaps.RATE
TOKENS = "m a n a ð a b i m a |".split()


def _voice(seconds, f=120.0, dip=None, seed=0):
    """A hum with overtones that drops away about ``dip``."""
    t = np.arange(int(seconds * RATE)) / RATE
    wave = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 20)) * 0.05
    if dip is not None:
        wave = wave * (1 - 0.95 * np.exp(-((t - dip) / 0.03) ** 2))
    noise = np.random.default_rng(seed).standard_normal(t.size) * 1e-4
    return (wave + noise).astype(np.float32)


def _spot(clip, letter, f=120.0, dip=0.45):
    tokens = TOKENS[:4] + [letter] + TOKENS[5:]
    return swaps.Spot(clip, 4, tokens, _voice(0.9, f, dip), 1.0,
                      [1.0 + dip + 0.13 * (k - 4) for k in range(11)])


def test_pitch_is_the_pitch():
    semitones, sure = swaps.pitch(_voice(0.5, 150.0))
    assert abs(np.median(semitones) - 12 * np.log2(150)) < 0.4
    assert np.median(sure) > 0.8


def test_the_letter_is_found_and_the_cuts_are_clear_of_it():
    s = _spot("a", "ð")
    assert s.good and abs(s.dip / swaps.PER - 0.45) < 0.02
    assert s.lefts.max() < s.dip - 4 and s.rights.min() > s.dip + 4


def test_the_nearest_in_pitch_is_taken():
    host = _spot("a", "ð", 120)
    rows = swaps.closest(host, [_spot("far", "d", 170), _spot("near", "d", 122),
                                _spot("a", "d", 120)], 5)
    assert [r["donor"] for r in rows] == ["near", "far"]     # never itself
    assert rows[0]["to"] == "d" and rows[0]["host_cut"][0] > 1.0


def test_only_places_that_can_be_changed_both_ways_are_kept():
    spots = [_spot(f"d{n}", "d", 118 + n) for n in range(4)]
    spots += [_spot("x", "ð", 120)]
    rows = swaps.match(spots, {"x", "d0"}, 2, 80, 1.0, random.Random(0))
    # x has no other ð to be given, so changing it would always mean wrong
    assert {r["clip"] for r in rows} == {"d0"}
    assert {r["to"] for r in rows} == {"ð", "d"}


def _apart(tokens, to, longer=0.05):
    made = swaps.Made(np.zeros(1), [0.4, 0.475, 0.6],
                      [0.4, 0.525, 0.6 + longer])
    when = np.arange(20) * 0.05 + 0.025
    ids, probs = np.zeros((20, 3), int), np.zeros((20, 3))
    ids[:, 1:] = (7, 8)
    probs[:, 0] = 1.0
    ids[9], probs[9] = (5, 6, 0), (0.9, 0.06, 0.04)          # hears 5
    ids[16], probs[16] = (5, 6, 0), (0.8, 0.1, 0.1)          # another, later
    return swaps.follow((when, ids, probs), made, tokens, to), when


def test_what_the_teacher_gave_one_letter_goes_to_the_other():
    (when, ids, probs), before = _apart(5, 6)
    assert abs(when[9] - 0.525) < 1e-6
    assert ids[9].tolist() == [6, 5, 0] and probs[9].tolist() == [.9, .06, .04]
    assert ids[16].tolist() == [5, 6, 0]                     # left alone
    assert np.allclose(when[13:], before[13:] + 0.05)
    assert np.allclose(when[:8], before[:8]) and (np.diff(when) > 0).all()


def test_the_same_letter_keeps_its_guesses():
    (_, ids, _), _ = _apart(5, 5)
    assert ids[9].tolist() == [5, 6, 0]


def test_no_change_where_the_teacher_heard_another_letter():
    assert _apart(6, 5)[0] is None


def test_a_splice_keeps_what_is_outside_it():
    host, donor = _voice(2.0, 120, 1.0), _voice(2.0, 120, 0.9, seed=1)
    made = swaps.splice(host, donor, {
        "host_cut": [0.9, 1.1], "donor_cut": [0.78, 1.05],
        "host_at": 1.02, "donor_at": 0.93})
    a = int(0.88 * RATE)
    assert np.array_equal(made.wave[:a], host[:a])
    assert np.array_equal(made.wave[-a:], host[-a:])
    assert abs(made.wave.size - host.size
               - (made.now[2] - made.was[2]) * RATE) < 2


def test_at_the_end_the_whole_rest_is_taken():
    host, donor = _voice(1.5, 120, 1.0), _voice(1.8, 120, 0.9, seed=1)
    made = swaps.splice(host, donor, {
        "host_cut": [0.9, None], "donor_cut": [0.78, None],
        "host_at": 1.2, "donor_at": 1.1})
    assert np.array_equal(made.wave[:1000], host[:1000])
    assert abs(made.wave.size / RATE - (0.9 + 1.8 - 0.78)) < 0.006


def test_what_goes_with_a_sound(monkeypatch):
    monkeypatch.setattr(swaps, "INSTEAD", {**swaps.INSTEAD, "ɛ:": ["a:"]})
    t = "m a d ɛ: |".split()
    assert swaps.piece(t, 3) == (2, 4)                 # to the end
    t = "m a d ɛ: l a k a n a |".split()
    assert swaps.piece(t, 3) == (2, 4)                 # d ɛ: l
    assert swaps.piece(t, 2) is None                   # beside a tilt
    assert swaps.piece(t, 6) == (6, 6)                 # k alone
    assert swaps.piece("m a d ɛ: l k a |".split(), 3) is None


def test_every_letter_goes_both_ways():
    for a, others in swaps.INSTEAD.items():
        assert others and all(a in swaps.INSTEAD[b] for b in others)


def test_half_the_changes_are_to_the_same_letter(tmp_path):
    import json

    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(json.dumps(
        {"clip": "c", "i": 4, "to": to, "donor": to}) for to in "ðddd"),
        encoding="utf-8")
    s, rng = swaps.Swaps(path), random.Random(0)
    got = [s.choose("c", TOKENS, rng)["to"] for _ in range(1000)]
    assert 0.45 < got.count("ð") / 1000 < 0.55
    assert s.choose("other", TOKENS, rng) is None


def test_the_share_is_of_all_clips():
    from train_student import Lessons

    class Clip:
        def __init__(self, n):
            self.example_id = f"c{n}"

    class Can:
        at = {"c1": 1, "c2": 1}

    lessons = lambda n, share: Lessons([Clip(k) for k in range(n)], None,
                                       None, None, swaps=Can(), swap=share)
    assert abs(lessons(4, 0.2).swap - 0.4) < 1e-9      # half can be changed
    assert lessons(20, 0.3).swap == 0.8                # and no more than that
