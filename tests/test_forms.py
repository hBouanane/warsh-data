"""The four forms of a word, against the phonemiser reading it in place."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

qp = pytest.importorskip("quranic_phonemizer")

from forms import _analyse, word_forms  # noqa: E402
from verdict import judge_words  # noqa: E402


@pytest.fixture(scope="module")
def phonemizer():
    return qp.Phonemizer(riwayah="warsh")


PASSAGES = ["1:1-1:7", "2:1-2:3", "2:255", "18:1-18:3", "36:1-36:6",
            "55:1-55:6", "78:1-78:6", "97:1-97:5", "112:1-112:4",
            "113:1-113:5", "114:1-114:6"]


def _read(phonemizer, ref, words, rng, chance=0.4):
    """The passage as recited with stops at random, and where they were."""
    stops = [rng.random() < chance for _ in words]
    stops[-1] = True
    placed = _analyse(phonemizer, ref,
                      [w["ref"] for w, s in zip(words, stops) if s])
    return stops, [p[2] for p in placed]


@pytest.mark.parametrize("ref", PASSAGES)
def test_correct_recitation_is_never_flagged_wherever_it_stops(phonemizer, ref):
    """The whole point: stops anywhere, and no rule written for any of them."""
    words, rng = word_forms(phonemizer, ref), random.Random(ref)
    for _ in range(6):
        stops, parts = _read(phonemizer, ref, words, rng)
        heard = " ".join(p + (" |" if s else "") for p, s in zip(parts, stops))
        judged = judge_words(words, heard)
        assert [w["expected"] for w in judged] == parts
        assert {w["verdict"] for w in judged} == {"ok"}, [
            w for w in judged if w["verdict"] != "ok"]


@pytest.mark.parametrize("ref", PASSAGES)
def test_every_stop_on_a_sounded_ending_is_caught(phonemizer, ref):
    """Read straight through, then a stop put after each word in turn."""
    from verdict import fold

    words = word_forms(phonemizer, ref)
    for n, w in enumerate(words):
        f = w["forms"]
        if fold(f["join", "join"].split()) == fold(f["join", "stop"].split()):
            continue
        heard = " ".join(
            x["forms"]["start" if i == n + 1 else "join", "join"]
            + (" |" if i == n else "") for i, x in enumerate(words[:n + 3]))
        judged = judge_words(words, heard)
        assert judged[n]["verdict"] == "minor", judged[n]
        if n + 1 < len(words):
            assert judged[n + 1]["verdict"] == "ok", judged[n + 1]


def test_the_last_word_still_has_a_joined_form(phonemizer):
    """Or a sounded ending on it would read as another word."""
    last = word_forms(phonemizer, "112:1")[-1]["forms"]
    assert last["join", "join"] == "ʔ a ħ a d u n i"
    assert last["join", "stop"] == "ʔ a ħ a d Q"


def test_the_first_word_is_begun_from_rest(phonemizer):
    first = word_forms(phonemizer, "112:2")[0]
    assert first["phonemes"].startswith("ʔ a")


BASMALA = "b i s m i ll a: h i rˤrˤ a ħ m a: n i rˤrˤ a ħ i: m"


def _parts(words, stops):
    out, before = [], "start"
    for w, stop in zip(words, stops):
        after = "stop" if stop else "join"
        out.append(w["forms"][before, after] + (" |" if stop else ""))
        before = "start" if stop else "join"
    return out


@pytest.mark.parametrize("ref", ["112:1-112:4", "113:1-113:5", "97:1-97:5"])
@pytest.mark.parametrize("join", [" i ", " | "])
def test_a_basmala_outside_the_range_stays_on_the_first_word(
        phonemizer, ref, join):
    """Found on a real clip: it was spread over every word of the surah."""
    words = word_forms(phonemizer, ref)
    parts = _parts(words, [i == len(words) - 1 for i in range(len(words))])
    judged = judge_words(words, BASMALA + join + " ".join(parts))
    assert {w["verdict"] for w in judged[1:]} == {"ok"}
    # And with only the first ayah read after it.
    ayah = [i for i, w in enumerate(words) if w["ref"].split(":")[1] == "1"]
    parts = _parts(words, [i == ayah[-1] for i in range(len(words))])
    judged = judge_words(words, BASMALA + join
                         + " ".join(parts[:len(ayah)]))
    assert {judged[i]["verdict"] for i in ayah[1:]} == {"ok"}
    assert not any(w["heard"] for w in judged[len(ayah):])


@pytest.mark.parametrize("ref", ["113:1-113:5", "97:1-97:5", "78:1-78:8"])
def test_a_jumped_ayah_is_missing_and_the_rest_is_untouched(phonemizer, ref):
    words = word_forms(phonemizer, ref)
    ayah = [w["ref"].split(":")[1] for w in words]
    ends = [i + 1 == len(words) or ayah[i + 1] != a
            for i, a in enumerate(ayah)]
    parts = _parts(words, ends)
    judged = judge_words(
        words, " ".join(p for p, a in zip(parts, ayah) if a != "3"))
    for w, a in zip(judged, ayah):
        assert w["verdict"] == ("wrong" if a == "3" else "ok"), w
        assert bool(w["heard"]) == (a != "3")


def test_the_night_has_its_doubled_lam(phonemizer):
    for ref, want in (("92:1", "w a ll a j l i"), ("81:17", "w a ll a j l i"),
                      ("2:273", "b i ll a j l i")):
        said = [w["forms"]["join", "join"] for w in word_forms(phonemizer, ref)
                if "ليْل" in w["text"]]
        assert said == [want]
