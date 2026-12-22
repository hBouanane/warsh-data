"""The early head is asked one narrow question; these hold it to that."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

pytest.importorskip("torch")

from compare_models import compare, early_flags  # noqa: E402
from verdict import judge_words  # noqa: E402

WORDS = [{"text": "alhamdu", "ref": "1:1:1", "phonemes": "ʔ a l ħ a m d u"},
         {"text": "alladhi", "ref": "1:1:2", "phonemes": "ll a ð i:"}]
HEARD = "ʔ a l ħ a m d u ll a ð i:"


def flags(early, sure=0.95):
    tokens = early.split()
    return [(f["word"], f["wrote"], f["heard"]) for f in early_flags(
        judge_words(WORDS, HEARD), tokens, [sure] * len(tokens))]


def test_a_sound_heard_otherwise_lands_on_its_word():
    assert flags("ʔ a l ħ a m ð u ll a d i:") == [(0, "d", "ð"), (1, "ð", "d")]


def test_an_unsure_early_head_is_not_quoted():
    assert flags("ʔ a l ħ a m ð u ll a d i:", sure=0.6) == []


def test_sounds_it_dropped_or_held_differently_say_nothing():
    assert flags("ħ a m d l a ð i") == []


@pytest.mark.parametrize("written, early, heard", [
    ("ʔ a ʕ m ɛ:", "ʔ a ʕ m a:", []),
    ("ʔ a ʕ m a:", "ʔ a ʕ m ɛ:", ["ɛ:"])])
def test_only_a_tilted_e_heard_as_plain_is_not_believed(written, early, heard):
    judged = judge_words([{"text": "aama", "phonemes": written}], written)
    assert [f["heard"] for f in
            early_flags(judged, early.split(), [1.0] * 5)] == heard


def test_only_flagged_words_get_a_row_and_columns_stay_in_order():
    class Fake:
        def __init__(self, name, heard, early):
            self.name, self._said = name, {
                "heard": heard, "early": early.split(),
                "sure": [0.95] * len(early.split())}

        def read(self, _wave):
            return self._said

    out = compare([Fake("a", HEARD, HEARD),
                   Fake("b", HEARD, "ʔ a l ħ a m d u ll a d i:")], None, WORDS)
    assert [m["name"] for m in out["models"]] == ["a", "b"]
    assert [r["text"] for r in out["rows"]] == ["alladhi"]
    assert out["rows"][0]["cells"][0] is None
    assert out["rows"][0]["cells"][1]["early"][0]["heard"] == "d"


def test_a_known_mistake_is_shown_even_when_every_model_missed_it():
    from compare_models import compare

    class Deaf:
        name, extractor = "deaf", object()

        def read(self, wave):
            return {"heard": HEARD}

    words = [{**w, "ref": f"6:1:{i}"} for i, w in enumerate(WORDS, 1)]
    assert compare([Deaf()], None, words)["rows"] == []
    rows = compare([Deaf()], None, words, ["6:1:2"])["rows"]
    assert [(r["ref"], r["cells"][0]["verdict"]) for r in rows] == [("6:1:2", "ok")]
