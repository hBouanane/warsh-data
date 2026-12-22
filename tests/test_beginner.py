"""A beginner is flagged for harakat and for Hafs, not for makhraj."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

torch = pytest.importorskip("torch")
qp = pytest.importorskip("quranic_phonemizer")

import beginner  # noqa: E402
from forms import word_forms  # noqa: E402
from verdict import judge_words  # noqa: E402


@pytest.fixture(scope="module")
def text():
    warsh, hafs = qp.Phonemizer(riwayah="warsh"), qp.Phonemizer(riwayah="hafs")
    cache = {}

    def get(ref):
        if ref not in cache:
            words = word_forms(warsh, ref)
            cache[ref] = words, beginner.hafs_forms(hafs, words)
        return cache[ref]
    return get


def said(words, state=("join", "join")):
    out = [w["forms"][state].split() for w in words]
    out[-1] = words[-1]["forms"]["join", "stop"].split() + ["|"]
    return out


def judge(words, hafs, heard, guesses=None):
    heard = [t for w in heard for t in w]
    near = [[beginner.sound_of(t)] for t in heard]
    for i, more in (guesses or {}).items():
        near[i] = near[i] + more
    return beginner.judge(judge_words(words, " ".join(heard)), words, heard,
                          near, hafs)


def wrong(judged):
    return [(w["ref"], w["detail"]) for w in judged if w["verdict"] == "wrong"]


@pytest.mark.parametrize("ref", ["112:1-112:4", "23:1-23:4", "97:1-97:5"])
def test_a_correct_reading_is_clean(text, ref):
    words, hafs = text(ref)
    assert wrong(judge(words, hafs, said(words))) == []


def test_the_hafs_hamza_is_flagged_and_named(text):
    words, hafs = text("23:1")
    heard = said(words)
    n = next(i for i, w in enumerate(words) if "مُومِنُونَ" in w["text"])
    heard[n] = hafs[n][1] + ["|"]
    assert "ʔ" in heard[n]
    (ref, detail), = wrong(judge(words, hafs, heard))
    assert ref == words[n]["ref"] and "Hafs" in detail


def test_guessing_cannot_excuse_a_hamza(text):
    words, hafs = text("112:1-112:4")
    heard = said(words)
    n, i = next((n, i) for n, w in enumerate(heard)
                for i, t in enumerate(w) if t == "ʔ")
    heard[n][i] = "ʕ"
    place = sum(len(w) for w in heard[:n]) + i
    assert wrong(judge(words, hafs, heard, {place: ["ʔ"]}))


def test_a_letter_among_the_guesses_passes_and_another_does_not(text):
    words, hafs = text("112:1-112:4")
    heard = said(words)
    n, i = next((n, i) for n, w in enumerate(heard)
                for i, t in enumerate(w) if t == "sˤsˤ" or t == "q")
    heard[n][i] = "k"
    place = sum(len(w) for w in heard[:n]) + i
    letter = beginner.sound_of(said(words)[n][i])
    assert wrong(judge(words, hafs, heard))
    assert wrong(judge(words, hafs, heard, {place: [letter]})) == []


def test_a_wrong_haraka_is_flagged_even_among_the_guesses(text):
    words, hafs = text("112:1-112:4")
    heard = said(words)
    i = heard[0].index("u")
    heard[0][i] = "a"
    (ref, detail), = wrong(judge(words, hafs, heard, {i: ["u"]}))
    assert ref == words[0]["ref"] and detail == "fatha instead of damma"


def test_saying_words_again_and_stopping_are_not_mistakes(text):
    words, hafs = text("23:1-23:4")
    heard = said(words)
    stop = words[4]["forms"]["join", "stop"].split() + ["|"]
    again = [words[3]["forms"]["start", "join"].split(), heard[4]]
    assert wrong(judge(words, hafs, heard[:4] + [stop] + again + heard[5:])) == []


def test_a_basmala_first_and_a_letter_heard_as_its_qalqala_pass(text):
    words, hafs = text("96:1-96:2")
    basmala = "b i s m i ll a: h i rˤrˤ a ħ m a: n i rˤrˤ a ħ i: m i".split()
    heard = said(words)
    assert heard[0][0] == "ʔ"
    heard[0] = heard[0][1:]
    heard[-1] = [t for t in heard[-1] if t != "q"]
    assert "Q" in heard[-1]
    assert wrong(judge(words, hafs, [basmala] + heard)) == []


def test_the_yaa_of_al_aala_is_not_asked_for(text):
    words, hafs = text("87:1-87:2")
    heard = said(words)
    assert heard[3][-1] == "j"
    heard[3] = heard[3][:-1]
    assert wrong(judge(words, hafs, heard)) == []
    heard[3] = heard[3][:-1] + ["ɛ:", "|"]
    assert wrong(judge(words, hafs, heard)) == []


def test_words_after_the_last_one_read_are_unread_not_wrong(text):
    words, hafs = text("23:1-23:4")
    heard = said(words)[:5]
    heard[4] = words[4]["forms"]["join", "stop"].split() + ["|"]
    judged = judge(words, hafs, heard)
    assert wrong(judged) == []
    assert [w["verdict"] for w in judged[5:]] == ["unread"] * (len(words) - 5)


def test_a_long_recording_read_in_pieces_is_the_whole():
    rate, gen = 100, torch.Generator().manual_seed(0)
    frames = torch.zeros(3000, 4)
    frames[:, 0] = 1.0
    for f in range(3, 3000, 7):
        frames[f] = torch.tensor([0.0, 0, 0, 0])
        frames[f, 1 + int(torch.randint(3, (1,), generator=gen))] = 1.0
    wave = torch.arange(6000)
    read = beginner.read_long(lambda w: frames[int(w[0]) // 2:int(w[-1]) // 2 + 1],
                              wave, rate=rate)
    assert torch.equal(read, frames)
