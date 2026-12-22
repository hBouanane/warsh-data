"""The eval set has to be trustworthy before anything measured on it is."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import build_evalset as B  # noqa: E402


def clip(ident, seconds, phonemes, *, src="r/001", start=0, end=1,
         inner=(), who="r"):
    return {"example_id": ident, "source_id": src, "reciter_slug": who,
            "surah_number": 1, "segment_ids": [ident], "seconds": seconds,
            "ref_start": start, "ref_end": end, "inner_pauses": list(inner),
            "phonemes": phonemes}


def test_a_label_without_its_stop_is_not_trusted():
    assert B.label_is_sound(clip("a", 3, "b a |")) is None
    assert B.label_is_sound(clip("a", 3, "b a")) == "does not end with the stop"
    assert B.label_is_sound(clip("a", 3, "b | a |")) == "a stop inside the clip"
    assert B.label_is_sound(clip("a", 3, "")) == "no phonemes"


def test_a_clip_the_reciter_paused_inside_is_left_out():
    """The corpus records the pause; a clip with one was not recited in a
    single breath, so the stop at the end may be lungs rather than choice."""
    rows = [clip("keep", 3, "b a |"),
            clip("paused", 3, "b a |", inner=[1.2])]
    assert [c["example_id"] for c in B.single_clips(rows, 7.0)] == ["keep"]


def test_long_clips_are_left_out_however_clean():
    rows = [clip("short", 6.9, "b a |"), clip("long", 7.1, "b a |")]
    assert [c["example_id"] for c in B.single_clips(rows, 7.0)] == ["short"]


def test_only_genuinely_consecutive_clips_are_joined():
    """Adjacent in the file is not consecutive in the recording. The corpus
    is full of gaps where segments were dropped, and joining across one
    would invent a stop that nobody took."""
    rows = [clip("a", 3, "b a |", start=0, end=4),
            clip("b", 3, "d a |", start=4, end=8),     # follows a
            clip("c", 3, "k a |", start=20, end=24)]   # a gap before it
    joined = B.joined_runs(rows, 7.0)
    assert len(joined) == 1
    assert joined[0]["parts"] == ["a", "b"]
    assert joined[0]["phonemes"] == "b a | d a |"
    assert joined[0]["seconds"] == 6.0


def test_a_join_carries_a_stop_that_is_known_to_be_real():
    """The only internal stops in the set come from joins, which is why they
    are kept: every other clip can test a stop at the end only."""
    rows = [clip("a", 2, "b a |", start=0, end=2),
            clip("b", 2, "d a |", start=2, end=4)]
    tokens = B.joined_runs(rows, 7.0)[0]["phonemes"].split()
    assert tokens.count("|") == 2
    assert tokens[-1] == "|"
    assert "|" in tokens[:-1]


def test_a_run_never_grows_past_the_limit():
    rows = [clip(str(i), 1, "b a |", start=i, end=i + 1) for i in range(5)]
    assert [len(j["parts"]) for j in B.joined_runs(rows, 7.0, most=2)] == [2, 2]
    assert [len(j["parts"]) for j in B.joined_runs(rows, 7.0, most=3)] == [3, 2]


def test_clips_across_different_recordings_are_never_joined():
    rows = [clip("a", 2, "b a |", src="r/001", start=0, end=2),
            clip("b", 2, "d a |", src="r/002", start=2, end=4)]
    assert B.joined_runs(rows, 7.0) == []


def test_a_clip_heard_longer_than_its_label_is_dropped(tmp_path):
    """The label of a segment was built by matching a transcript to the text,
    so where the transcript missed words the label missed them too --
    align_distance compares those two against each other and never against
    the audio, so it cannot see it. Both agree and both are short.
    """
    scored = tmp_path / "scores.jsonl"
    scored.write_text(
        '{"segment_id": "over", "heard": "a b c d e f g h", "expected": "g h"}\n'
        '{"segment_id": "fine", "heard": "a b c", "expected": "a b c"}\n'
        '{"segment_id": "wrong", "heard": "x y z", "expected": "a b c"}\n',
        encoding="utf-8")
    found = B.uncovered(scored, extra=4)
    assert set(found) == {"over"}


def test_a_clip_the_model_simply_gets_wrong_is_kept(tmp_path):
    """Dropping those would leave a set that measures nothing. Only length
    counts, which a wrong guess does not inflate."""
    scored = tmp_path / "scores.jsonl"
    scored.write_text(
        '{"segment_id": "allwrong", "heard": "x y z p q", "expected": "a b c d e"}\n'
        '{"segment_id": "short", "heard": "a", "expected": "a b c d e f g"}\n',
        encoding="utf-8")
    assert B.uncovered(scored, extra=4) == {}
