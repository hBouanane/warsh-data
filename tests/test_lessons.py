"""The teacher's guesses must land on the sound they are about."""

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "src"))

from prepare_student import bad_clips, prepare, respell  # noqa: E402
from teach import Heard, write_part  # noqa: E402
from train_ctc import Clip, Vocab  # noqa: E402
from train_student import RATE, Lessons, heard_at, together  # noqa: E402

VOCAB = Vocab(["b", "a", "d", "|"])
SPANS = {"x": (1000, 3000), "y": (3500, 5500)}


class Store:
    """Two two-second clips and the half second between them."""

    spans = SPANS

    def from_source(self, clip):
        return self.waveform(clip)

    def waveform(self, clip):
        a, b = SPANS[clip.segment_ids[0]][0], SPANS[clip.segment_ids[-1]][1]
        return np.zeros(int((b - a) / 1000 * RATE), np.float32)


@pytest.fixture
def heard(tmp_path):
    def row(name, sounds):
        ids = np.zeros((100, 2), np.uint8)
        probs = np.tile(np.array([1.0, 0.0], np.float16), (100, 1))
        for frame, token in sounds:
            ids[frame], probs[frame] = (token, 0), (0.9, 0.1)
        return {"name": name, "ids": ids, "probs": probs, "over": 0,
                "at": np.array([f for f, _ in sounds], np.int16)}
    write_part(tmp_path, [row("x", [(10, 1), (50, 2), (98, 4)])])
    write_part(tmp_path, [row("y", [(20, 3), (60, 2), (97, 4)])])
    return Heard(tmp_path)


def clip(*parts, phonemes):
    return Clip("+".join(parts), list(parts), "r/1", "r", 0.0, phonemes)


def test_a_join_is_taught_by_its_parts_in_their_places(heard):
    c = clip("x", "y", phonemes="b a | d a |")
    lessons = Lessons([c], Store(), VOCAB, heard, augment=False)
    # frame 10 of 100 in two seconds is 0.21 s; y begins 2.5 s in
    assert np.allclose(lessons.times(c, 4.5),
                       [0.21, 1.01, 1.97, 2.91, 3.71, 4.45], atol=0.011)
    target = lessons[0]["teacher"]
    said = [(int(f), VOCAB.tokens[t - 1])
            for f, t in enumerate(target.argmax(-1)) if t]
    assert said == [(5, "b"), (25, "a"), (49, "|"), (72, "d"), (92, "a"),
                    (111, "|")]
    assert np.allclose(target.sum(-1), 1)


def test_a_slower_later_copy_moves_the_guesses_with_it(heard):
    c = clip("x", phonemes="b a |")
    lessons = Lessons([c], Store(), VOCAB, heard, augment=False)
    target = lessons.teacher(c, 2.0, lead=1.0, stretch=2.0, frames=150)
    assert [int(f) for f in np.flatnonzero(target.argmax(-1))] == [35, 75, 123]


def test_clips_go_in_a_batch_with_and_without_a_teacher(heard):
    lessons = Lessons([clip("x", phonemes="b a |"),
                       clip("x", "y", phonemes="b a | d a |")],
                      Store(), VOCAB, heard, augment=False)
    one, two = lessons[0], lessons[1]
    one["teacher"] = None
    batch = together([one, None, two])
    assert batch["has"].tolist() == [False, True]
    assert batch["target"].shape[:2] == (2, batch["waves"].shape[1] // 640)


def test_what_was_written_for_one_sound():
    want = "b a d a".split()
    assert heard_at(want, "b a t a".split(), 2) == "t"
    assert heard_at(want, "b a a".split(), 2) is None
    assert heard_at(want, "m b a d a".split(), 2) == "d"


def test_bad_clips_take_their_joins_with_them():
    row = lambda *s: {"example_id": "+".join(s), "segment_ids": list(s),
                      "phonemes": "a", "surah_number": 2}
    rows = [row("x"), row("y"), row("z"), row("x", "y"), row("y", "z")]
    found = [{"id": "x", "over": 9}, {"id": "z", "over": 2},
             {"id": "y+z", "over": 8}]
    bad = bad_clips(rows, found, 4)
    kept = prepare(rows, bad, {"x", "y+z"})["rows"]
    assert bad == {"x"} and [r["example_id"] for r in kept] == ["y", "z"]


def test_the_spelt_yaa_goes_only_where_it_is_spelling():
    assert respell("l a ʕ l a j ll a ð i:", 87) == "l a ʕ l a ll a ð i:"
    assert respell("ʕ a l a j ll", 87) == "ʕ a l a j ll"
    assert respell("l a ʕ l a j ll a", 2) == "l a ʕ l a j ll a"


def test_the_night_is_respelt_wherever_it_comes():
    assert respell("w a l j l i ʔ i ð a:", 81) == "w a ll a j l i ʔ i ð a:"
    assert respell("m i n a ll a j l i", 2) == "m i n a ll a j l i"
