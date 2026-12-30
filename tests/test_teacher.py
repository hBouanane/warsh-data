import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from train_teacher import rate_at, split_reciter, tally  # noqa: E402


def test_one_reciter_is_never_learned_from():
    clips = [SimpleNamespace(example_id=x) for x in
             ("hafs-ayyoub__1", "hafs-husary__1", "hafs-ayyoub__2")]
    learn, held = split_reciter(clips, "hafs-ayyoub")
    assert [c.example_id for c in learn] == ["hafs-husary__1"]
    assert len(held) == 2


def test_imala_is_counted_both_ways():
    said = tally([("n ɛ: r".split(), "n ɛ: r".split()),
                  ("n ɛ: s".split(), "n a: s".split()),
                  ("n a: r".split(), "n ɛ: r".split()),
                  ("n a: r".split(), "n a: r".split())])
    assert said["imala_kept"] == 0.5
    assert said["imala_made_up"] == 0.5
    assert said["per"] == 2 / 12


def test_the_rate_rises_and_falls():
    rates = [rate_at(s, 1000, 100) for s in range(1000)]
    assert rates[0] == 0.01 and max(rates) == 1.0
    assert 0.09 < rates[-1] < 0.11
