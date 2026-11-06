"""Choosing segments to listen to, and putting them in one page."""

from __future__ import annotations

import pytest

from warshdata import review


def row(segment_id, duration, distance=0.01, **extra):
    base = {
        "segment_id": segment_id,
        "source_id": "rec/001",
        "duration_seconds": duration,
        "align_distance": distance,
        "asr": "قل هو الله احد",
        "label": "قُلْ هُوَ اَ۬للَّهُ أَحَدٌ",
        "align_ok": True,
    }
    base.update(extra)
    return base


@pytest.fixture
def rows():
    return [row(f"s{i}", float(i), 1.0 / (i + 1)) for i in range(1, 9)]


def test_longest_and_shortest_are_opposite_ends(rows):
    assert [r["duration_seconds"] for r in review.pick(rows, "duration", 3)] == [8, 7, 6]
    assert [r["duration_seconds"] for r in
            review.pick(rows, "duration", 3, largest=False)] == [1, 2, 3]


def test_unaligned_rows_are_not_the_worst_aligned(rows):
    """A segment with no distance was never aligned -- a category of its own.
    Sorted in as zero it would either top the worst list or fill the shortest
    one, and either way it displaces a row that actually needs hearing.
    """
    rows.append(row("never-aligned", 5.0, distance=None, asr=None, label=None))
    worst = review.pick(rows, "distance", 5)
    assert all(r["align_distance"] is not None for r in worst)
    assert "never-aligned" not in [r["segment_id"] for r in worst]

    # It still has a duration, so it remains eligible on that axis.
    by_duration = review.pick(rows, "duration", 9, largest=False)
    assert "never-aligned" in [r["segment_id"] for r in by_duration]


def test_asking_for_more_than_exists_is_not_an_error(rows):
    assert len(review.pick(rows, "duration", 500)) == len(rows)
    assert review.pick([], "duration", 10) == []


def test_page_is_self_contained_and_shows_both_texts(tmp_path):
    chosen = [row("s1", 31.0, 0.62, ayah_start=2255, ayah_end=2256)]
    page = review.build_page(
        [("Longest segments", "why these", chosen)],
        {"s1": b"fLaCpretend"},
        tmp_path / "review.html",
    )
    text = page.read_text(encoding="utf-8")

    # Embedded, not linked: the page is opened from a download, where a
    # relative path to a clip file is exactly what breaks.
    assert "data:audio/flac;base64," in text
    assert "<audio" in text and "src=\"clips/" not in text

    assert 'dir="rtl"' in text, "Arabic must render right to left"
    assert "قل هو الله احد" in text, "what the recogniser heard"
    assert "أَحَدٌ" in text, "the label, which is what training would see"
    # Shown as a similarity: 1 - 0.62. A stored distance of 0 means
    # identical, which reads backwards to everyone who sees it.
    assert "match 0.380" in text
    assert "ayah 2255-2256" in text


def test_a_segment_without_audio_still_gets_a_block(tmp_path):
    """A shard that fails to read must not silently drop the row: the point is
    to see every extreme, and a missing clip is itself worth knowing about."""
    page = review.build_page(
        [("Worst aligned", "why", [row("s1", 3.0, 0.9)])], {},
        tmp_path / "review.html")
    text = page.read_text(encoding="utf-8")
    assert "audio unavailable" in text
    assert "s1" in text


def test_empty_sections_are_omitted(tmp_path):
    page = review.build_page(
        [("Longest segments", "why", []),
         ("Worst aligned", "why", [row("s1", 3.0, 0.9)])], {},
        tmp_path / "review.html")
    text = page.read_text(encoding="utf-8")
    assert "Longest segments" not in text
    assert "Worst aligned" in text


def test_missing_label_renders_as_none_not_a_crash(tmp_path):
    page = review.build_page(
        [("Longest", "why", [row("s1", 44.0, 0.5, asr=None, label=None)])], {},
        tmp_path / "review.html")
    assert ">none<" in page.read_text(encoding="utf-8")


def test_clips_are_fetched_one_shard_per_source(monkeypatch):
    """Ten segments of one recording is one shard read, not ten. Shards are
    ~16 MB because the audio is in them, so this is the difference between a
    review page costing 16 MB and costing 160 MB."""
    reads = []

    class FakeTable:
        def __init__(self, ids):
            self.ids = ids

        def column(self, name):
            if name == "segment_id":
                return FakeCol(self.ids)
            return FakeCol([{"bytes": f"audio-{i}".encode()} for i in self.ids])

    class FakeCol:
        def __init__(self, values):
            self.values = values

        def to_pylist(self):
            return self.values

    class FakeParquet:
        def __init__(self, ids):
            self.ids = ids

        def read(self, columns):
            return FakeTable(self.ids)

    def fake_open(fs, path):
        reads.append(path)
        return FakeParquet(["a1", "a2", "a3"] if "001" in path else ["b1"])

    monkeypatch.setattr("huggingface_hub.HfFileSystem", lambda **kw: object())
    monkeypatch.setattr("warshdata.hub._open_projected", fake_open)

    wanted = [
        {"segment_id": "a1", "source_id": "rec/001"},
        {"segment_id": "a2", "source_id": "rec/001"},
        {"segment_id": "a3", "source_id": "rec/001"},
        {"segment_id": "b1", "source_id": "rec/002"},
    ]
    clips = review.fetch_clips("some/repo", wanted)

    assert len(reads) == 2, f"one read per source, got {reads}"
    assert set(clips) == {"a1", "a2", "a3", "b1"}
    assert clips["a1"] == b"audio-a1"


def test_an_unreadable_shard_does_not_sink_the_run(monkeypatch, capsys):
    def boom(fs, path):
        raise OSError("gone")

    monkeypatch.setattr("huggingface_hub.HfFileSystem", lambda **kw: object())
    monkeypatch.setattr("warshdata.hub._open_projected", boom)

    clips = review.fetch_clips("some/repo", [{"segment_id": "a", "source_id": "r/1"}])
    assert clips == {}
    assert "could not read" in capsys.readouterr().out


def test_unlabelled_picks_missing_labels_longest_first():
    """Their own section, not the distance tail: with no transcript there is
    nothing to compare the label against, so the stored distance means nothing.
    Longest first because duration is why most of them exist."""
    rows = [row("ok", 5.0, 0.01),
            row("long", 44.0, 1.0, asr=None, label=None),
            row("mid", 31.0, 1.0, asr=None, label=None),
            row("empty-label", 12.0, 0.5, label="")]
    got = review.unlabelled(rows, 10)
    assert [r["segment_id"] for r in got] == ["long", "mid", "empty-label"]
    assert review.unlabelled([row("ok", 5.0)], 10) == []


def test_reciter_filter_isolates_one_voice():
    """Segmentation thresholds are a per-reciter property: what suits a fast
    voice cuts a slow one mid-phrase. A corpus-wide list of the longest
    segments is just the slowest reciter over and over, which says nothing
    about anyone else -- so each is evaluated alone."""
    rows = [row("a1", 60.0) | {"reciter_slug": "slow"},
            row("a2", 55.0) | {"reciter_slug": "slow"},
            row("b1", 8.0) | {"reciter_slug": "fast"}]

    assert review.reciters(rows) == ["fast", "slow"]
    assert len(review.by_reciter(rows, "slow")) == 2
    assert [r["segment_id"] for r in review.by_reciter(rows, "fast")] == ["b1"]
    # No reciter named is every reciter, not none.
    assert len(review.by_reciter(rows, None)) == 3


def test_duration_window_includes_its_bounds():
    rows = [row(f"s{i}", float(i)) for i in (1, 5, 10, 30, 70)]
    assert [r["duration_seconds"] for r in review.within(rows, 5, 30)] == [5, 10, 30]
    assert [r["duration_seconds"] for r in review.within(rows, 60)] == [70]
    assert [r["duration_seconds"] for r in
            review.within(rows, max_seconds=5)] == [1, 5]


def test_rows_without_a_duration_drop_out_of_the_window():
    rows = [row("ok", 10.0), {"segment_id": "none", "duration_seconds": None}]
    assert [r["segment_id"] for r in review.within(rows, 0, 100)] == ["ok"]


def test_worst_matched_excludes_rows_with_nothing_to_compare():
    """The bug the user found on the page. An untranscribed clip scores 1.0 --
    an empty hypothesis against a real span -- so it topped the worst-matched
    list. But it has no transcript and no label, so the page printed "none"
    against "none": the two looked *identical* while carrying the worst
    possible score. An absent measurement, not a bad one.
    """
    rows = [row("real-mismatch", 8.0, 0.44),
            row("untranscribed", 34.0, 1.0, asr=None, label=None),
            row("no-label", 31.0, 1.0, label=None),
            row("fine", 7.0, 0.01)]

    worst = review.pick(rows, "distance", 10)
    assert [r["segment_id"] for r in worst] == ["real-mismatch", "fine"]

    # They are not lost -- they are what the unlabelled section is for.
    assert {r["segment_id"] for r in review.unlabelled(rows, 10)} == {
        "untranscribed", "no-label"}


def test_previous_ids_chain_within_a_recording():
    """A merge names the segment that survives, so the button needs the
    predecessor -- and ordering must come from `index`, not from the order rows
    happen to appear, and must never cross into another recording."""
    rows = [
        {"segment_id": "a__001__0002", "source_id": "a/001", "index": 2},
        {"segment_id": "a__001__0000", "source_id": "a/001", "index": 0},
        {"segment_id": "a__001__0001", "source_id": "a/001", "index": 1},
        {"segment_id": "a__002__0000", "source_id": "a/002", "index": 0},
    ]
    prev = review.previous_ids(rows)
    assert prev["a__001__0001"] == "a__001__0000"
    assert prev["a__001__0002"] == "a__001__0001"
    assert "a__001__0000" not in prev, "the first segment has no predecessor"
    assert "a__002__0000" not in prev, "merges must not cross recordings"


def test_page_offers_the_repairs_the_corrections_format_accepts(tmp_path):
    rows = [row("a__001__0007", 44.0, 0.9)]
    rows[0].update(source_id="a/001", index=7, start_seconds=120.0,
                   end_seconds=164.0)
    page = review.build_page(
        [("Longest", "why", rows)], {"a__001__0007": b"fLaC"},
        tmp_path / "r.html", previous={"a__001__0007": "a__001__0006"})
    text = page.read_text(encoding="utf-8")

    for action in ("drop", "merge", "split"):
        assert f'data-act="{action}"' in text, action
    # The clip's own start, so a split point lands on the source timeline.
    assert 'data-start="120.000"' in text
    assert 'data-prev="a__001__0006"' in text
    assert "corrections.jsonl" in text


def test_a_first_segment_is_offered_no_merge(tmp_path):
    """There is nothing before it to merge into, and a button writing a
    correction against an empty segment_id would be silently unapplicable."""
    page = review.build_page(
        [("Shortest", "why", [row("a__001__0000", 0.5, 0.2)])], {},
        tmp_path / "r.html", previous={})
    text = page.read_text(encoding="utf-8")
    assert 'data-act="drop"' in text
    assert 'data-act="merge"' not in text


def test_an_untranscribed_row_says_so_instead_of_scoring_zero(tmp_path):
    """The exact confusion a reviewer hit on the page: these rows printed
    "match 0.000" beside a "heard" and a "label" both reading "none", so the
    corpus's worst score sat next to two identical-looking fields. Nothing was
    compared, and the line should say that."""
    page = review.build_page(
        [("Longest", "why", [row("a", 76.0, 1.0, asr=None, label=None)])], {},
        tmp_path / "r.html")
    text = page.read_text(encoding="utf-8")
    assert "not transcribed" in text
    assert "match 0.000" not in text


def test_a_transcript_with_no_label_is_named_too(tmp_path):
    page = review.build_page(
        [("Worst", "why", [row("a", 9.0, 1.0, label=None)])], {},
        tmp_path / "r.html")
    text = page.read_text(encoding="utf-8")
    assert "no label" in text
    assert "match 0.000" not in text
