import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from ordinary import Quran, settle  # noqa: E402
from simple import simple_words  # noqa: E402

TOKENS = ["a", "a:", "b", "bb", "d", "dd", "h", "i", "l", "m", "mm", "n",
          "nn", "t", "ll", "u", "ħ", "|"]
IDS = {t: i + 1 for i, t in enumerate(TOKENS)}


def word(text, join, stop=None):
    forms = {(i, o): (stop or join) if o == "stop" else join
             for i in ("join", "start") for o in ("join", "stop")}
    return {"ref": f"1:1:{len(text)}", "text": text, "phonemes": join,
            "forms": forms}


AYAH = simple_words([word("مَنْ", "m a", "m a n"),
                     word("حَمْدُ", "ħ a m d u", "ħ a m d")])


def said(text, **doubt):
    """``ħ=0.4``: that much to its neighbour ``h`` instead."""
    rows = []
    for t in text.split():
        p = np.full(len(TOKENS) + 1, 1e-7)
        p[IDS[t]] = 1 - doubt.get(t, 0)
        if t in doubt:
            p[IDS["h"]] = doubt[t]
        rest = np.full(len(TOKENS) + 1, 1e-7)
        rest[0] = 1
        rows += [p, rest]
    return np.array(rows)


def test_who_says_the_ayah_teaches_it():
    got = settle(said("m a ħ a m d |"), AYAH, TOKENS)
    assert got["by"] == "label" and got["label"] == "m a ħ a m d |".split()


def test_the_label_is_the_way_it_was_said():
    got = settle(said("m a n ħ a m d |"), AYAH, TOKENS)
    assert got["by"] == "label" and got["label"] == "m a n ħ a m d |".split()


def test_when_the_teacher_hesitates_the_ayah_decides():
    got = settle(said("m a ħ a m d |", ħ=0.6), AYAH, TOKENS)
    assert got["heard"][2] == "h"
    assert got["by"] == "label" and got["label"][2] == "ħ"


def test_a_clear_mistake_is_never_labelled_as_right():
    four = [AYAH[0], AYAH[0], AYAH[1]]
    got = settle(said("m a m a h a m d |"), four, TOKENS)
    assert got["by"] == "teacher" and got["heard"][4] == "h"
    assert [w["kind"] for w in got["words"]] == ["", "", "one thing"]
    # With too much of it in doubt there is nothing left to learn.
    assert settle(said("m a h a m d |"), AYAH, TOKENS)["by"] == "dropped"


def test_a_letter_left_out_is_not_labelled_as_said():
    got = settle(said("m a ħ a d |"), AYAH, TOKENS)
    assert got["by"] != "label"


def test_a_noon_said_plainly_is_not_the_next_words():
    import whole

    w = whole.judge(np.log(said("m a n ħ a m d |")), AYAH, TOKENS)[0]
    assert [x["heard"] for x in w] == ["m a n", "ħ a m d |"]
    assert all(whole.doubt(x) < 0 for x in w)


def test_another_passage_or_half_of_it_is_dropped():
    assert settle(said("l i l l a: b i |"), AYAH, TOKENS)["by"] == "dropped"
    assert settle(said("m a |"), AYAH, TOKENS)["by"] == "dropped"


LONG = Quran(surahs=[[{**word(t, j, s), "ref": f"1:{n // 3 + 1}:{n % 3 + 1}",
                       "forms": {" ".join(k): v for k, v in
                                 word(t, j, s)["forms"].items()}}
                      for n, (t, j, s) in enumerate([
                          ("لَمَّا", "l a m̃ a:", None),
                          ("بَدَا", "b a d a:", None),
                          ("حَمْدُ", "ħ a m d u", "ħ a m d"),
                          ("مِلَّةُ", "m i ll a t u", "m i ll a h"),
                          ("هَلَّا", "h a ll a:", None),
                          ("نَبَأُ", "n a b a l u", "n a b a l")])]])


def test_it_is_found_wherever_it_is_and_however_it_was_cut():
    refs = lambda ws: [w["ref"] for w in ws]
    got = LONG.find("d a: ħ a m d u m i ll a t u h a".split())
    assert refs(got) == ["1:1:2", "1:1:3", "1:2:1", "1:2:2"]
    assert got[0]["forms"]["join", "join"] == "d a:"
    assert got[-1]["forms"]["join", "join"] == "h a"


def test_what_is_found_is_the_label_with_its_stop():
    text = "d a: ħ a m d u m i ll a h |"
    probs = said(text)
    got = settle(probs, LONG.find(text.split()), TOKENS)
    assert got["by"] == "label" and got["label"] == text.split()


def test_a_mistake_is_found_and_seen_and_what_is_no_recitation_is_not_found():
    text = "b a d a: h a m d u m i ll a h |"
    got = settle(said(text), LONG.find(text.split()), TOKENS)
    assert got["by"] == "teacher"
    assert LONG.find("n i h u l i d a n u b i h a".split()) is None


def test_a_way_of_saying_it_that_has_no_sound_in_the_list_is_passed_over():
    # Warsh's 72 have no "mm": a doubled meem always has its hum there.
    tokens = [t for t in TOKENS if t != "mm"][:-1] + ["m̃", "|"]
    at = {t: i + 1 for i, t in enumerate(tokens)}
    words = simple_words([word("لَهُم", "l a h u m"),
                          word("مَّا", "m̃ a:", "m̃ a:")])
    rows = []
    for t in "l a h u m a: |".split():
        p = np.full((2, len(tokens) + 1), 1e-7)
        p[0, at[t]] = p[1, 0] = 1
        rows += [*p]
    got = settle(np.array(rows), words, tokens)
    assert set(got["label"]) <= set(tokens)


def test_shares_are_put_together(tmp_path):
    import json

    from ordinary import gather
    from teach import Heard, write_part

    for i in range(2):
        for n in range(i + 1):
            name = f"tlog__{i}{n}"
            write_part(tmp_path / "s" / str(i) / "teacher", [{
                "name": name, "ids": np.full((3, 8), i, np.uint8),
                "probs": np.ones((3, 8), np.float16),
                "at": np.zeros(0, np.int16), "over": 0}])
            for f in ("clips", "spans"):
                with (tmp_path / "s" / str(i) / f"{f}.jsonl").open("a") as fh:
                    fh.write(json.dumps({"example_id": name}) + "\n")
    assert gather(tmp_path / "s", tmp_path / "out") == 3
    heard = Heard(tmp_path / "out" / "teacher")
    assert all(f"tlog__{x}" in heard for x in ("00", "10", "11"))
    assert heard.guesses("tlog__11")[0][0, 0] == 1
