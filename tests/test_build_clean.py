"""The clean set: what is taken out, why, and what must never be left in."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import build_clean as bc

SPANS = {"r__002__1": (0, 2000), "r__002__2": (2500, 4000),
         "r__002__3": (9000, 11000), "v__002__1": (0, 1000)}


def row(*parts, **more):
    r = {"example_id": "+".join(parts), "segment_ids": list(parts),
         "source_id": parts[0].split("__")[0] + "/002",
         "reciter_slug": parts[0].split("__")[0], "surah_number": 2,
         "phonemes": " | ".join("a l i f" for _ in parts) + " |",
         "ref_start": 0, "ref_end": 4}
    return {**r, **more}


def cut(part):
    return row(part, example_id=part + "__cut", phonemes="a l i f",
               cut_options=[[1.0, 2]])


def make(train, cuts=(), apart=None, suspects=None, voiced=()):
    return bc.build({"train": train, "val": [row("v__002__1")], "test": []},
                    {"train": list(cuts)}, SPANS, {}, apart or {},
                    suspects or {}, 4, set(voiced))


def reasons(removed):
    return {r["id"]: r["why"] for r in removed}


def test_a_bad_clip_takes_its_joins_and_cuts_with_it():
    a, b = "r__002__1", "r__002__2"
    kept, removed = make([row(a), row(b), row(a, b)], [cut(a)], {a: 4, b: 3})
    assert reasons(removed) == {a: "label does not match",
                                f"{a}+{b}": "made from a bad clip",
                                a + "__cut": "made from a bad clip"}
    assert [r["id"] for r in kept["single"]["train"]] == [b]


def test_a_join_caught_itself_leaves_its_parts():
    a, b = "r__002__1", "r__002__2"
    kept, removed = make([row(a), row(b), row(a, b)],
                         suspects={f"{a}+{b}": 9})
    assert len(kept["single"]["train"]) == 2 and not kept["joined"]["train"]
    assert reasons(removed) == {f"{a}+{b}": "label does not match"}


def test_joins_over_a_long_or_a_spoken_silence_go():
    a, b, c = "r__002__1", "r__002__2", "r__002__3"
    _, removed = make([row(a), row(b), row(c), row(a, b), row(b, c)],
                      voiced=[f"{a}+{b}"])
    assert reasons(removed) == {f"{a}+{b}": "voice in the silence",
                                f"{b}+{c}": "long silence"}


def test_the_silence_is_told_from_the_start_of_the_clip():
    kept, _ = make([row("r__002__1", "r__002__2")])
    r = kept["joined"]["train"][0]
    assert r["pauses"] == [[2.0, 2.5]] and r["seconds"] == 4.0


def test_a_cut_label_ends_where_the_sound_does():
    kept, _ = make([row("r__002__1")], [cut("r__002__1")])
    assert kept["cut"]["train"][0]["cuts"] == [
        {"seconds": 1.0, "phonemes": "a l"}]


def test_a_clip_is_only_checked_when_every_part_was():
    a, b = "r__002__1", "r__002__2"
    kept, _ = make([row(a), row(a, b)], apart={a: 0})
    assert kept["single"]["train"][0]["checked"]
    assert not kept["joined"]["train"][0]["checked"]


def test_a_recording_in_two_splits_is_a_fault():
    kept, _ = make([row("r__002__1")])
    assert bc.faults(kept) == []
    kept["single"]["test"] = [dict(kept["single"]["train"][0])]
    assert bc.faults(kept) == ["r/002 is in two splits"]


def test_voice_in_a_silence_is_heard(tmp_path):
    import soundfile as sf

    rate, t = 16000, np.arange(16000 * 6) / 16000
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype("float32")
    quiet = tone.copy()
    quiet[2 * rate:4 * rate] *= 0.001
    spoken = quiet.copy()
    spoken[int(2.5 * rate):int(3.5 * rate)] = tone[int(2.5 * rate):int(3.5 * rate)]
    for name, wave in (("quiet", quiet), ("spoken", spoken)):
        sf.write(tmp_path / f"{name}.flac", wave, rate)
    where = ((0, 2000), (4000, 6000))
    assert bc.voice_between(tmp_path / "quiet.flac", *where) == 0
    assert 0.8 < bc.voice_between(tmp_path / "spoken.flac", *where) < 1.2
