import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from clean_ordinary import sift


def test_repeats_silence_and_held_out_recordings_go():
    seen = {"a": ("1", -10, 0), "b": ("1", -10, 0), "c": ("2", -70, 0),
            "d": ("3", -10, .9), "e": ("4", -10, 0), "h": ("4", -10, 0)}
    clips = [{"example_id": i} for i in "abcde"]
    kept, why = sift(clips, [{"example_id": "h"}], seen)
    assert [c["example_id"] for c in kept] == ["a"]
    assert why == {"repeated": 2, "silent": 2}
