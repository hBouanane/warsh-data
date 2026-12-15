"""Joining our word indices to the phonemiser's, and labelling spans."""

from __future__ import annotations

import pytest

from warshdata import phonemes as P


def test_a_missing_bound_is_refused_not_defaulted():
    """The bug this caught, which was silent and total.

    ``refs[None:None]`` is the whole list in Python, so a segment with no
    reference range -- an opening formula, or one the aligner placed nowhere
    -- was labelled with every word of its surah. A 7-second clip carrying
    al-Baqarah as its label would have been poison, and nothing would have
    flagged it.
    """
    smap = P.SurahMap(surah=1, refs=["1:1:1", "1:1:2", "1:1:3"], words=[])
    assert smap.span(None, None) is None
    assert smap.span(0, None) is None
    assert smap.span(None, 2) is None
    assert smap.span(2, 2) is None, "an empty range is not the whole surah"
    assert smap.span(5, 2) is None, "nor is a reversed one"


def test_a_span_names_its_first_and_last_mapped_word():
    smap = P.SurahMap(1, ["1:1:1", "1:1:2", "1:1:3", "1:1:4"], [])
    assert smap.span(0, 4) == "1:1:1-1:1:4"
    assert smap.span(1, 2) == "1:1:2", "a single word needs no range"


def test_unmapped_words_inside_a_span_do_not_break_it():
    """A handful of words are written joined on one side and apart on the
    other, so they map to nothing. A span *over* them is still fine: the two
    ends bracket the gap, and their text holds the same words."""
    smap = P.SurahMap(36, ["36:1:1", None, None, "36:1:4"], [])
    assert smap.span(0, 4) == "36:1:1-36:1:4"
    assert smap.span(1, 3) is None, "a span of only unmapped words has none"


def test_a_gap_at_either_end_refuses_the_span():
    """The bug this caught, which produced a label describing part of a clip.

    A basmala segment joined to the verse after it had its first four words
    unmapped -- the phonemiser's text does not carry the basmala -- so the
    span contracted to the verse alone and six seconds of recitation went
    unaccounted for in the label. Contracting is worse than refusing: the
    example looks valid and teaches the model to ignore audio.
    """
    smap = P.SurahMap(1, [None, None, "1:1:1", "1:1:2", None], [])
    assert smap.span(0, 4) is None, "a gap at the start must refuse"
    assert smap.span(2, 5) is None, "a gap at the end must refuse"
    assert smap.span(2, 4) == "1:1:1-1:1:2", "a clean range still works"


def test_a_range_past_the_end_of_the_surah_is_refused():
    smap = P.SurahMap(112, ["112:1:1", "112:1:2"], [])
    assert smap.span(0, 9) is None
    assert smap.span(5, 7) is None


def test_coverage_reports_the_gaps():
    assert P.SurahMap(1, ["a", "b", None, "d"], []).coverage == 0.75
    assert P.SurahMap(1, [], []).coverage == 0.0


# -------------------------------------------------------------------- formulas


def test_the_opening_and_closing_formulas_are_recognised():
    """The phonemiser begins al-Fatiha at الحمد, so it has no span for the
    basmala -- neither as the formula before a surah nor as al-Fatiha's own
    first verse, which in our numbering it is."""
    assert P.formula_phonemes(
        "بِسْمِ اِ۬للَّهِ اِ۬لرَّحْمَٰنِ اِ۬لرَّحِيمِ") == P.BASMALA_PHONEMES
    assert P.formula_phonemes(
        "أَعُوذُ بِاللَّهِ مِنَ الشَّيْطَانِ الرَّجِيمِ") == P.ISTIADHA_PHONEMES
    assert P.formula_phonemes("صَدَقَ اللَّهُ الْعَظِيمُ") == P.CLOSING_PHONEMES


def test_formulas_match_through_either_orthography():
    """The corpus writes the basmala in Warsh script and the istiadha plainly,
    so the match is made on skeletons rather than on the exact characters."""
    assert P.formula_phonemes("بسم الله الرحمن الرحيم") == P.BASMALA_PHONEMES


def test_a_fragment_of_a_formula_is_not_matched():
    """Around twenty segments hold part of one, where a reciter was cut
    mid-basmala. A fragment cannot be mapped to a fixed string without
    guessing where the cut fell, and a guess here is a wrong label."""
    assert P.formula_phonemes("بِسْمِ اِ۬للَّهِ اِ۬لرَّحْمَٰنِ") is None
    assert P.formula_phonemes("") is None
    assert P.formula_phonemes(None) is None


def test_the_geminate_in_the_istiadha_is_one_token():
    """Written by hand it came out ``ʃ ʃ``, two tokens where this inventory
    has one. CTC cannot emit two identical tokens without a blank between
    them, so the distinction is exactly the one that must not be lost."""
    assert "ʃʃ" in P.ISTIADHA_PHONEMES
    assert "ʃ ʃ" not in P.ISTIADHA_PHONEMES
    for formula in (P.BASMALA_PHONEMES, P.ISTIADHA_PHONEMES, P.CLOSING_PHONEMES):
        tokens = formula.split()
        assert not any(a == b for a, b in zip(tokens, tokens[1:])), formula


# ---------------------------------------------------------------- index basics


def test_an_unknown_surah_yields_no_label_rather_than_an_error():
    index = P.PhonemeIndex()
    assert index.phonemes(99, 0, 3) is None
    assert index.phonemes(None, 0, 3) is None


def test_priming_the_cache_avoids_the_phonemiser(tmp_path):
    """The build phonemises distinct spans in parallel and feeds the results
    back; a lookup afterwards must not reach for the engine again."""
    index = P.PhonemeIndex()
    index.maps[55] = P.SurahMap(55, ["55:1:1", "55:1:2"], [])
    index.prime({"55:1:1-55:1:2": "ʔ a rˤrˤ a ħ m a: n"})
    assert index.phonemes(55, 0, 2) == "ʔ a rˤrˤ a ħ m a: n"


def test_an_index_round_trips_through_disk(tmp_path):
    index = P.PhonemeIndex(riwayah="warsh")
    index.maps[112] = P.SurahMap(112, ["112:1:1", None], ["قُلْ", "هُوَ"])
    path = index.save(tmp_path / "index.json")

    back = P.PhonemeIndex.load(path)
    assert back.riwayah == "warsh"
    assert back.maps[112].refs == ["112:1:1", None]
    assert back.maps[112].words == ["قُلْ", "هُوَ"]


# -------------------------------------------- the real thing, when it is there


@pytest.fixture
def real_index():
    pytest.importorskip("quranic_phonemizer")
    from pathlib import Path

    path = Path("out/phoneme_index.json")
    if not path.exists():
        pytest.skip("phoneme index not built")
    return P.PhonemeIndex.load(path)


def test_the_join_covers_almost_every_word(real_index):
    total = sum(len(m.refs) for m in real_index.maps.values())
    gaps = sum(1 for m in real_index.maps.values() for r in m.refs if not r)
    assert total > 70000, "all 114 surahs should be mapped"
    assert gaps / total < 0.001, f"{gaps} unmapped words is too many"


def test_a_span_ends_in_pausal_form(real_index):
    """Every segment ends where a reciter stopped, which is rarely a marked
    stop sign -- so the pausal form has to come from the span query asking for
    a stop *here*, not from the mushaf's signs."""
    pytest.importorskip("quranic_phonemizer")
    # Ar-Rahman, whose words map one for one. Al-Fatiha would not do: its
    # first four words are the basmala, which their text does not carry.
    short = real_index.phonemes(55, 0, 2)    # stopping on word 2
    longer = real_index.phonemes(55, 0, 4)   # carrying on past it
    assert short and longer
    assert longer.startswith(" ".join(short.split()[:-1])), (
        "the words before the stop should be unchanged")
    assert longer != short
