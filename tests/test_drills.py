"""Prompts must ask for exactly the mistake they record."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

qp = pytest.importorskip("quranic_phonemizer")

import drills  # noqa: E402
from forms import word_forms  # noqa: E402


@pytest.fixture(scope="module")
def made():
    phonemizer, cache = qp.Phonemizer(riwayah="warsh"), {}

    def words(ref):
        if ref not in cache:
            cache[ref] = word_forms(phonemizer, ref)
        return cache[ref]
    return drills.build(words), words


def test_every_kind_is_asked_for_and_no_ayah_twice(made):
    prompts, _ = made
    kinds = [d["kind"] for d in prompts]
    assert kinds.count("letter") == len(drills.SWAPS)
    assert kinds.count("vowel") == len(drills.VOWEL_SWAPS)
    assert kinds.count("imala") == drills.IMALAS
    assert kinds.count("none") == drills.CORRECT
    assert len({d["ref"] for d in prompts}) == len(prompts)


def test_the_recorded_mistake_is_a_real_sound_of_the_word_shown(made):
    prompts, words = made
    for d in prompts:
        base = drills.base_words(words(d["ref"]))
        assert drills.clean_ops(d["ops"], base) == d["ops"]
        assert set(d["shown"]) == {op["ref"] for op in d["ops"]}
        for op in d["ops"]:
            text = next(w["text"] for w in base if w["ref"] == op["ref"])
            assert op["from"] != op["to"]
            assert d["shown"][op["ref"]] != text


def test_an_op_on_a_sound_that_is_not_there_is_refused():
    words = [{"ref": "1:1:1", "text": "x", "tokens": ["b", "a"]}]
    with pytest.raises(ValueError):
        drills.clean_ops([{"ref": "1:1:1", "i": 2, "to": "t"}], words)


def test_what_was_said_survives_being_saved(tmp_path):
    notes = drills.Notes(tmp_path)
    notes.save("a", {"ops": [{"to": "ð"}], "confirmed": True})
    notes.save("b", {"ops": [], "confirmed": True})
    assert drills.Notes(tmp_path).load()["a"]["ops"] == [{"to": "ð"}]
    assert set(notes.load()) == {"a", "b"}


def test_a_take_is_checked_for_the_mistake_and_for_any_other(made):
    from verdict import fold, judge_words

    prompts, words = made
    same = lambda a, b: fold(a) == fold(b)
    for d in (p for p in prompts if p["ops"]):
        ws = words(d["ref"])
        base = drills.base_words(ws)
        asked_for = [t for w in base for t in drills.with_ops(
            w["tokens"], [op for op in d["ops"] if op["ref"] == w["ref"]])]
        as_written = [t for w in base for t in w["tokens"]]
        for heard, caught in ((asked_for, True), (as_written, False)):
            rows = drills.listen(d, ws, {"heard": " ".join(heard + ["|"])},
                                 judge_words, same)
            assert [r["main_heard_it"] for r in rows if r["asked"]] == [caught]
            assert not any(r.get("trouble") for r in rows), d


def test_the_kept_prompts_ask_for_real_and_different_ayat():
    import json
    path = Path(__file__).resolve().parents[1] / "out/errorset/prompts.json"
    if not path.exists():
        pytest.skip("no prompts made on this machine")
    prompts = json.loads(path.read_text(encoding="utf-8"))
    assert len({d["id"] for d in prompts}) == len(prompts)
    # The pairs ask for one ayah twice on purpose: read right, then wrong.
    single = [d for d in prompts if "/pair-" not in d["id"]]
    assert len({d["ref"] for d in single}) == len(single)
    for d in prompts:
        refs = {w["ref"]: w["text"] for w in d["words"]}
        for op in d["ops"]:
            assert op["from"] != op["to"]
            assert d["shown"][op["ref"]] != refs[op["ref"]]


def test_a_mistake_of_two_sounds_is_two_sounds():
    assert drills.with_ops(["m", "u:", "m"], [
        {"i": 1, "from": "u:", "to": "u ʔ"}]) == ["m", "u", "ʔ", "m"]
