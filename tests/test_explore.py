"""Selecting what to show in the corpus browser."""

from __future__ import annotations

import json

import pytest

from warshdata.explore import Corpus


def seg(sid, reciter="r", index=0, source="r/001", seconds=8.0, distance=0.02,
        asr="قل هو الله احد", label="قُلْ هُوَ اَ۬للَّهُ أَحَدٌ"):
    return {
        "segment_id": sid, "reciter_slug": reciter, "source_id": source,
        "index": index, "duration_seconds": seconds, "start_seconds": 0.0,
        "end_seconds": seconds, "align_distance": distance,
        "asr": asr, "label": label,
    }


@pytest.fixture
def corpus():
    rows = [
        seg("a0", "slow", 0, "slow/001", 12.0),
        seg("a1", "slow", 1, "slow/001", 44.0, 1.0, asr=None, label=None),
        seg("a2", "slow", 2, "slow/001", 0.6),
        seg("a3", "slow", 3, "slow/001", 9.0, 0.55),
        seg("b0", "fast", 0, "fast/001", 7.0),
        seg("b1", "fast", 1, "fast/001", 5.0, 0.30),
    ]
    return Corpus(rows)


def test_each_view_answers_its_own_question(corpus):
    assert [s["segment_id"] for s in corpus.select("long")][0] == "a1"
    assert [s["segment_id"] for s in corpus.select("short")][0] == "a2"
    assert [s["segment_id"] for s in corpus.select("nolabel")] == ["a1"]
    # Worst matched is ordered by distance, worst first.
    assert [s["segment_id"] for s in corpus.select("worst")][:2] == ["a3", "b1"]


def test_worst_excludes_what_was_never_compared(corpus):
    """a1 has the highest stored distance of all, and belongs in none of this:
    with no transcript there was nothing to compare, and showing it here puts
    a segmentation failure at the top of an alignment view while both texts
    render as "none"."""
    worst = corpus.select("worst")
    assert "a1" not in [s["segment_id"] for s in worst]
    assert all(s["asr"] and s["label"] for s in worst)


def test_a_reciter_is_browsed_alone(corpus):
    got = corpus.select("long", reciter="fast")
    assert {s["reciter_slug"] for s in got} == {"fast"}
    assert len(corpus.select("long", reciter="slow")) == 4
    assert corpus.select("long", reciter="nobody") == []


def test_duration_window_and_text_search(corpus):
    assert [s["segment_id"] for s in corpus.select("long", min_seconds=10)] \
        == ["a1", "a0"]
    assert [s["segment_id"] for s in corpus.select("long", max_seconds=1)] == ["a2"]
    assert [s["segment_id"] for s in corpus.select("all", query="b1")] == ["b1"]
    # Searching matches the Arabic of either side, not only the id.
    assert len(corpus.select("all", query="أَحَدٌ")) == 5


def test_each_row_carries_its_predecessor_for_the_merge_button(corpus):
    rows = {s["segment_id"]: s for s in corpus.select("all", reciter="slow")}
    assert rows["a2"]["previous"] == "a1"
    assert rows["a0"]["previous"] is None, "the first segment has none"


def test_reciter_counts_flag_who_to_look_at(corpus):
    counts = {r["slug"]: r for r in corpus.reciters()}
    assert counts["slow"]["segments"] == 4
    assert counts["slow"]["holes"] == 1, "past 30 s with no label"
    assert counts["fast"]["holes"] == 0
    assert counts["slow"]["poor"] == 1, "a3, at distance 0.55"
    assert counts["fast"]["poor"] == 1


def test_limit_caps_the_result(corpus):
    assert len(corpus.select("all", limit=2)) == 2


def test_an_unknown_view_is_an_error_not_an_empty_page(corpus):
    with pytest.raises(KeyError):
        corpus.select("nonsense")


def test_load_drops_the_fields_the_browser_cannot_use(tmp_path):
    """141k rows reach memory and then the wire. The manifest's sample offsets
    and local paths are neither shown nor filtered on."""
    path = tmp_path / "m.jsonl"
    row = seg("a0")
    row.update(start_sample=123, end_sample=456, source_path="audio/x.mp3",
               audio_path="out/clips/a0.flac", sample_rate=16000)
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    loaded = Corpus.load(path)
    assert loaded.rows[0]["segment_id"] == "a0"
    assert "start_sample" not in loaded.rows[0]
    assert "audio_path" not in loaded.rows[0]


def test_a_match_ceiling_separates_bad_from_merely_worst(corpus):
    """"worst" sorts, it does not threshold, so for a clean reciter the top of
    the list is ordinary good data -- and good looks alarming here, because the
    recogniser writes Hafs orthography against a Warsh label and every segment
    pays a small constant penalty for hamza seats and alif forms. Without a
    ceiling a reviewer reads 0.95 as a defect.
    """
    rows = [seg(f"ok{i}", seconds=8.0, distance=0.04) for i in range(20)]
    rows.append(seg("broken", seconds=8.0, distance=0.92))
    rows.append(seg("iffy", seconds=8.0, distance=0.30))
    c = Corpus(rows)

    assert len(c.select("worst")) == 22, "no ceiling shows everything, sorted"
    assert [s["segment_id"] for s in c.select("worst", max_match=0.8)] == [
        "broken", "iffy"]
    assert [s["segment_id"] for s in c.select("worst", max_match=0.2)] == ["broken"]


def test_the_ceiling_never_admits_an_unscored_row(corpus):
    """A row with no distance has no match to be below a ceiling."""
    rows = [seg("scored", distance=0.9),
            seg("unscored", distance=None, asr=None, label=None)]
    c = Corpus(rows)
    got = [s["segment_id"] for s in c.select("all", max_match=0.5)]
    assert got == ["scored"]
