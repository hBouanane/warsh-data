"""The true or false page must ask about the sound it shows."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
qp = pytest.importorskip("quranic_phonemizer")
pytest.importorskip("torch")

import drills  # noqa: E402
import judge  # noqa: E402
from forms import word_forms  # noqa: E402
from verdict import judge_words  # noqa: E402

PHONEMIZER = qp.Phonemizer(riwayah="warsh")


@pytest.fixture(scope="module")
def made():
    cache = {}

    def words(ref):
        if ref not in cache:
            cache[ref] = word_forms(PHONEMIZER, ref)
        return cache[ref]
    return judge.prompts(words), words


def test_every_ayah_is_read_right_and_wrong(made):
    prompts, words = made
    assert len(prompts) == 2 * len(judge.ALLADHI + judge.OTHER)
    assert sum(p["wrong"] for p in prompts) * 2 == len(prompts)
    for p in prompts:
        text = next(w["text"] for w in p["words"]
                    if w["ref"] == p["spot"]["ref"])
        assert (p["shown"][p["spot"]["ref"]] != text) == p["wrong"]


def test_what_was_written_for_the_sound_is_found(made):
    prompts, words = made
    for p in prompts:
        base = drills.base_words(words(p["ref"]))
        for told in (p["right"], p["right"].replace("ð", "d")):
            spoken = []
            for w in base:
                t = list(w["tokens"])
                if w["ref"] == p["spot"]["ref"]:
                    t[p["spot"]["i"]] = told
                spoken += t
            got = judge.wrote(p, words(p["ref"]), " ".join(spoken) + " |",
                              judge_words)
            assert got["sound"] == told, (p["id"], got)


def test_the_last_take_counts():
    prompts = [{"id": "a", "group": "other", "wrong": True}]
    notes = {"1": {"drill": "a", "true": {"m": False}},
             "2": {"drill": "a", "true": {"m": True}}}
    assert judge.table(prompts, notes) == [
        {"model": "m", "group": "other", "wrong": True, "true": 1, "of": 1}]


def test_the_whole_ayah_is_shown_against_what_was_asked(made):
    prompts, words = made
    p = next(p for p in prompts if p["id"] == "81:17:2/d")
    rows = judge.reference(p, words(p["ref"]))
    assert [" ".join(r["quran"]) for r in rows] == [
        "w a ll a j l i", "ʔ i ð a:", "ʕ a s ʕ a s"]
    assert rows[1]["asked"] == "ʔ i d a:".split()
    said = "w a ll a j l i ʔ i ð a: ʕ a s a s |"
    got = judge.wrote(p, words(p["ref"]), said, judge_words)
    assert got["all"] == said and got["sound"] == "ð"
    assert all(how == "" for _, how in got["words"][0])
    assert got["words"][1] == [["ʔ", ""], ["i", ""], ["ð", "wrong"],
                               ["a:", ""]]
    assert ["ʕ", "missing"] in got["words"][2]
