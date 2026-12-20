"""Turning the corpus into training splits."""

from __future__ import annotations

import json

import pytest

from warshdata import dataset as D


def row(segment_id, reciter="r", source="r/001", index=0, seconds=8.0,
        distance=0.02, surah=55, start=0, end=5, asr="قل", label="قُلْ"):
    return {
        "segment_id": segment_id, "reciter_slug": reciter, "source_id": source,
        "index": index, "duration_seconds": seconds, "align_distance": distance,
        "surah_number": surah, "ref_start": start, "ref_end": end,
        "asr": asr, "label": label,
    }


class FakeIndex:
    """Phonemes as a readable stand-in for the word range asked for."""

    def __init__(self, missing=()):
        self.missing = set(missing)
        self.asked = []

    def phonemes(self, surah, start, end):
        self.asked.append((surah, start, end))
        if (surah, start, end) in self.missing:
            return None
        return " ".join(f"w{i}" for i in range(start, end))


# --------------------------------------------------------------------- filter


def test_a_row_needs_both_texts_to_be_scored():
    """A row with a transcript and no label was never compared -- the stored
    1.0 is the aligner scoring an empty side, not a bad match. Admitting it
    would put the corpus's worst-looking rows into training."""
    assert D.usable(row("a", distance=0.02))
    assert not D.usable(row("a", distance=0.02, label=None))
    assert not D.usable(row("a", distance=0.02, asr=None))
    assert not D.usable({**row("a"), "align_distance": None})


def test_filter_keeps_only_good_matches():
    rows = [row("a", distance=0.02), row("b", distance=0.5), row("c", distance=0.09)]
    kept = [r["segment_id"] for r in D.filter_rows(rows, min_match=0.90)]
    assert kept == ["a", "c"]


# ---------------------------------------------------------------------- split


def test_the_split_holds_out_whole_reciters():
    """The failure this guards against: a random split puts the same voice in
    train and test, so validation measures memorising fifteen voices and says
    nothing about the sixteenth -- which is the one the product meets."""
    rows = []
    for n, slug in enumerate(["a", "b", "c", "d", "e", "f"]):
        rows += [row(f"{slug}{i}", reciter=slug) for i in range((6 - n) * 10)]

    train, val, test = D.split_by_reciter(rows, n_holdout=3)
    assert not (set(train) & set(val)), "a reciter cannot be in two splits"
    assert not (set(train) & set(test))
    assert not (set(val) & set(test))
    assert len(val) + len(test) == 3
    assert set(train) | set(val) | set(test) == {"a", "b", "c", "d", "e", "f"}


def test_the_split_is_the_same_on_a_second_run():
    """Two experiments are not comparable if the holdout moved between them."""
    rows = [row(f"{s}{i}", reciter=s) for s in "abcdef" for i in range(7)]
    assert D.split_by_reciter(rows, 3) == D.split_by_reciter(rows, 3)


def test_an_explicit_holdout_is_honoured_and_unknown_names_ignored():
    rows = [row(f"{s}{i}", reciter=s) for s in "abcd" for i in range(5)]
    train, val, test = D.split_by_reciter(rows, holdout=["b", "nobody"])
    assert "b" in set(val) | set(test)
    assert "nobody" not in set(val) | set(test) | set(train)


def test_the_largest_reciters_stay_in_training():
    """The holdout should cost the least data it can."""
    rows = ([row(f"big{i}", reciter="big") for i in range(100)]
            + [row(f"{s}{i}", reciter=s) for s in "cde" for i in range(10)])
    train, val, test = D.split_by_reciter(rows, n_holdout=2)
    assert "big" in train


# ----------------------------------------------------------------------- join


def test_joins_only_span_consecutive_segments_of_one_recording():
    """A join is meant to put a real pause inside a clip. Stitching
    non-adjacent audio would invent a transition nobody recited."""
    rows = [row("a0", index=0, source="r/001"),
            row("a1", index=1, source="r/001"),
            row("a3", index=3, source="r/001"),      # gap at 2
            row("b0", index=0, source="r/002")]
    runs = D.join_runs(rows, max_seconds=30, max_parts=3)
    ids = [[r["segment_id"] for r in run] for run in runs]
    assert ["a0", "a1"] in ids
    assert not any("a3" in run and "a1" in run for run in ids), "gap not bridged"
    assert not any({"a0", "b0"} <= set(run) for run in ids), "crossed recordings"


def test_joins_respect_the_window():
    rows = [row(f"a{i}", index=i, seconds=12.0) for i in range(4)]
    runs = D.join_runs(rows, max_seconds=30, max_parts=4)
    assert all(sum(r["duration_seconds"] for r in run) <= 30 for run in runs)
    assert max(len(run) for run in runs) == 2, "a third 12 s part would overflow"


def test_a_run_never_has_fewer_than_two_parts():
    rows = [row(f"a{i}", index=i) for i in range(3)]
    assert all(len(run) >= 2 for run in D.join_runs(rows))


# ------------------------------------------------------------------- examples


def test_single_examples_carry_the_phonemes_of_their_own_span():
    index = FakeIndex()
    rows = [row("a", start=3, end=6)]
    examples = D.build_examples(index, rows, joins_per_single=0)
    assert len(examples) == 1
    assert examples[0].phonemes == "w3 w4 w5 |"
    assert not examples[0].joined


def test_a_joined_example_is_phonemised_per_part_not_as_one_span():
    """Each part keeps its own pausal ending, with a stop token between.

    This test used to assert the opposite, on the reasoning that a join is
    not a stop: the reciter paused for breath but the sentence continued, so
    the word before the pause keeps its final vowel.

    That reasoning is wrong, and the segmentation itself says so. These
    segments are cut *at* waqf -- the boundary exists because the segmenter
    found a stop -- so the reciter did stop and did drop the final vowel. A
    single span across the run labels that word continuous, demanding a vowel
    the audio does not contain, and a model trained on it learns to flag the
    stop a careful reciter makes. The false alarm is the label's, not the
    model's.
    """
    index = FakeIndex()
    rows = [row("a0", index=0, start=0, end=4, seconds=5.0),
            row("a1", index=1, start=4, end=8, seconds=6.0)]
    examples = D.build_examples(index, rows, joins_per_single=5)
    joined = [e for e in examples if e.joined]
    assert joined, "a join should have been made"

    assert (55, 0, 4) in index.asked, "part one on its own"
    assert (55, 4, 8) in index.asked, "part two on its own"
    assert (55, 0, 8) not in index.asked, "never one span across the stop"
    assert joined[0].phonemes == "w0 w1 w2 w3 | w4 w5 w6 w7 |"
    assert joined[0].seconds == 11.0
    assert joined[0].inner_pauses == [5.0], "the pause sits where part one ended"


def test_every_clip_ends_with_a_stop():
    """Every segment in the corpus was cut at a waqf, the last one included,
    so the label ends in a stop whether or not anything follows it."""
    index = FakeIndex()
    examples = D.build_examples(index, [row("a")], joins_per_single=0)
    assert examples[0].phonemes.split()[-1] == D.PAUSE


def test_rows_the_index_cannot_place_are_dropped_not_mislabelled():
    index = FakeIndex(missing={(55, 0, 5)})
    assert D.build_examples(index, [row("a")], joins_per_single=0) == []


def test_joins_are_capped_relative_to_singles():
    """Uncapped, the joins outnumber the singles several times over and the
    corpus tilts to long clips with pauses in them -- the opposite imbalance
    to the one being corrected."""
    index = FakeIndex()
    rows = [row(f"a{i}", index=i, start=i, end=i + 1, seconds=2.0)
            for i in range(40)]
    examples = D.build_examples(index, rows, joins_per_single=0.5)
    singles = sum(1 for e in examples if not e.joined)
    joined = sum(1 for e in examples if e.joined)
    assert joined <= singles * 0.5 + 1


def test_a_run_crossing_a_surah_is_refused():
    """ref_start and ref_end index into one surah, so a run across two is
    refused: the parts belong to different texts and nothing joins them."""
    index = FakeIndex()
    rows = [row("a0", index=0, surah=55, start=348, end=351),
            row("a1", index=1, surah=56, start=0, end=4)]
    examples = D.build_examples(index, rows, joins_per_single=5)
    assert all(not e.joined for e in examples)


# ----------------------------------------------------------------------- misc


def test_vocabulary_is_the_sorted_set_of_phonemes_seen():
    examples = [D.Example("a", ["a"], "r/1", "r", 55, 1.0, "b a: ll"),
                D.Example("b", ["b"], "r/1", "r", 55, 1.0, "a: q")]
    assert D.vocabulary(examples) == ["a:", "b", "ll", "q", D.PAUSE]


def test_the_stop_takes_the_last_id_so_earlier_ids_do_not_move():
    """Sorted, "|" lands between zz and ð and shifts twenty ids. A warm start
    from a checkpoint trained before the stop existed would then wire twenty
    phonemes to the wrong row of the head -- silently."""
    examples = [D.Example("a", ["a"], "r/1", "r", 55, 1.0, f"z {D.PAUSE} ð a")]
    vocab = D.vocabulary(examples)
    assert vocab[-1] == D.PAUSE
    assert vocab[:-1] == sorted(vocab[:-1])
    without = D.vocabulary([D.Example("b", ["b"], "r/1", "r", 55, 1.0, "z ð a")])
    assert vocab[:len(without) - 1] == without[:-1]


def test_splits_round_trip_through_disk(tmp_path):
    split = D.Split("train", ["r"], [D.Example("a", ["a"], "r/1", "r", 55,
                                               8.0, "b a:", 0, 5, [2.0])])
    written = D.write_splits([split], tmp_path)
    rows = [json.loads(l) for l in written["train"].read_text(
        encoding="utf-8").splitlines()]
    assert rows[0]["phonemes"] == "b a:"
    assert rows[0]["inner_pauses"] == [2.0]
    assert rows[0]["segment_ids"] == ["a"]


def test_every_reciter_gets_joined_clips():
    """The bug this caught was silent and systematic.

    The budget was applied by striding -- step = len(runs) // budget -- which
    is 1 whenever the budget exceeds half the candidates, so it became "take
    the first N" over a list ordered by source. Three of twelve training
    voices ended up with no joined clips at all, and those are precisely the
    voices for which "a pause means the end of the audio" would go
    uncorrected.
    """
    index = FakeIndex()
    rows = []
    for n, slug in enumerate(["first", "middle", "last"]):
        rows += [row(f"{slug}{i}", reciter=slug, source=f"{slug}/001",
                     index=i, start=i, end=i + 1, seconds=2.0)
                 for i in range(30)]

    examples = D.build_examples(index, rows, joins_per_single=1.0)
    joined = {e.reciter_slug for e in examples if e.joined}
    assert joined == {"first", "middle", "last"}, f"missing: {joined}"


def test_the_same_joins_are_chosen_on_a_second_build():
    """Two builds of one corpus must agree, or an experiment cannot be
    repeated against the data it was run on."""
    rows = [row(f"a{i}", index=i, start=i, end=i + 1, seconds=2.0)
            for i in range(40)]
    first = D.build_examples(FakeIndex(), rows, joins_per_single=0.5)
    second = D.build_examples(FakeIndex(), rows, joins_per_single=0.5)
    assert [e.example_id for e in first] == [e.example_id for e in second]


# ------------------------------------------------------- stop marks in label

MARK = D.STOP_MARK


def _marked(slug="rachid-belalya", words=5, at=None, sid=None):
    text = [f"word{i}" for i in range(words)]
    if at is not None:
        text[at] += MARK
    return {"segment_id": sid or f"{slug}__011__0001", "source_id": f"{slug}/011",
            "reciter_slug": slug, "surah_number": 11, "ref_start": 100,
            "ref_end": 100 + words, "duration_seconds": 10.0,
            "label": " ".join(text)}


def test_a_mark_on_the_last_word_is_not_a_stop_inside():
    """Every label ends at a stop, so a mark there is the ordinary case and
    must not split anything -- otherwise nearly every segment splits."""
    assert D.internal_marks(_marked(at=4)["label"]) == []
    assert D.internal_marks(_marked(at=2)["label"]) == [3]


def test_belalyas_mark_splits_the_label_and_the_others_are_dropped():
    rows = [_marked("rachid-belalya", at=2),
            _marked("ahmad-deban", at=2),
            _marked("hicham-lharraz", at=2),
            _marked("abdelaziz-sheim", at=2),
            _marked("mahmoud-khalil-al-hussary", at=2)]
    policy = D.mark_policy(rows)
    assert policy["stops"] == {"rachid-belalya__011__0001": [3]}
    assert policy["drop"] == {"ahmad-deban__011__0001",
                              "hicham-lharraz__011__0001",
                              "abdelaziz-sheim__011__0001"}


def test_a_reciter_with_no_rule_keeps_a_mark_inside_untouched():
    """A mark is where a stop is permitted, not where one was made: Hussary
    was checked by ear at 229 such places and stops at none of them."""
    policy = D.mark_policy([_marked("mahmoud-khalil-al-hussary", at=2)])
    assert not policy["drop"] and not policy["stops"]


def test_the_stop_goes_at_the_marked_word():
    index = FakeIndex()
    row = _marked(at=2)
    got = D._phonemes_for(index, [row], stops={row["segment_id"]: [3]})
    assert got == "w100 w101 w102 | w103 w104 |"
    assert index.asked == [(11, 100, 103), (11, 103, 105)]


def test_a_hand_made_basmala_label_outranks_every_drop_rule(tmp_path):
    """Twelve of the thirteen clips flagged as having a stop inside them are
    the openings marked basmala-yes, and the basmala fix writes the stop at
    that very word. Dropping them threw away a listened-to label."""
    path = tmp_path / "verdicts.jsonl"
    path.write_text(json.dumps({"segment_id": "ahmad-deban__002__0000",
                                "verdict": "yes", "waqf": True}) + "\n",
                    encoding="utf-8")
    corrections = D.load_corrections(path)
    assert corrections["basmala"] == {"ahmad-deban__002__0000"}
    assert not corrections["drop"]

    # ...and the mark rule leaves it alone too, drop-group reciter or not.
    policy = D.mark_policy([_marked("ahmad-deban", at=2,
                                    sid="ahmad-deban__002__0000")], corrections)
    assert not policy["drop"]


def test_the_basmala_stop_follows_the_annotation_not_a_rule(tmp_path):
    """Both facts were judged by hand: whether the basmala is in the audio,
    and whether a stop followed it. Writing a stop for all 275 was the join
    bug in reverse -- a stop where the reciter carried on."""
    path = tmp_path / "verdicts.jsonl"
    path.write_text(
        json.dumps({"segment_id": "stopped__001__0000", "verdict": "yes",
                    "waqf": True}) + "\n" +
        json.dumps({"segment_id": "joined__001__0000", "verdict": "yes"}) + "\n",
        encoding="utf-8")
    c = D.load_corrections(path)
    assert c["basmala_stop"] == {"stopped__001__0000"}

    stopped = D.apply_correction("q a d", "stopped__001__0000", c)
    joined = D.apply_correction("q a d", "joined__001__0000", c)
    assert stopped.endswith("rˤ a ħ i: m | q a d")
    # ar-rahim is majrur: its kasra is sounded when he reads on.
    assert joined.endswith("rˤ a ħ i: m i q a d")
    assert D.PAUSE not in joined


def test_the_mark_rules_carry_every_correction_through(tmp_path):
    """mark_policy listed the keys it copied, so `basmala_stop` vanished the
    day it was added and 275 openings quietly lost their annotation."""
    path = tmp_path / "verdicts.jsonl"
    path.write_text(json.dumps({"segment_id": "r__001__0000", "verdict": "yes",
                                "waqf": True}) + "\n", encoding="utf-8")
    before = D.load_corrections(path)
    after = D.mark_policy([], before)
    for key in before:
        assert after[key] == before[key], f"{key} was lost"
