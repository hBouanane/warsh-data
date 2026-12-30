import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from simple import (habits, hafs_merger, merger, result, simple, simple_words,  # noqa: E402
                    vocabulary, ways)


def word(text, join, stop=None, start=None):
    stop = stop or join
    return {"ref": "1:1:1", "text": text, "phonemes": join, "forms": {
        ("join", "join"): join, ("join", "stop"): stop,
        ("start", "join"): start or join, ("start", "stop"): start or stop}}


MAN = word("مَنْ", "m a", "m a n")
YAQUL = word("يَّقُولُ", "j̃ a q u: l u", "j̃ a q u: l", "j a q u: l u")
NAS = word("نَّارٖ", "ñ ɛ: r i", "ñ ɛ: r", "n ɛ: r i")


def said(words, n, tokens):
    w = simple_words(words)[n]
    return simple(tokens.split()) in ways(
        w["forms"]["join", "join"].split(), w["rule"])


def test_a_way_of_reciting_is_not_a_letter():
    assert simple("n a: r".split()) == simple("n a: rˤ".split())
    assert simple("m i ŋ".split()) == "m i n".split()
    assert simple("sˤ aˤ: tˤ".split()) == "sˤ a: tˤ".split()


def test_a_noon_may_go_into_the_next_word_or_not():
    assert said([MAN, YAQUL], 0, "m a") and said([MAN, YAQUL], 0, "m a n")
    assert said([MAN, YAQUL], 1, "j̃ a q u: l u")
    assert said([MAN, YAQUL], 1, "j a q u: l u")


def test_a_hidden_noon_before_baa_may_be_a_meem():
    two = [word("مُحِيطُۢ", "m u ħ i: tˤ u ŋ", "m u ħ i: tˤ Q"),
           word("بِالْكٰ۪فِرِينَ", "b i l k ɛ: f i r i: n a")]
    assert said(two, 0, "m u ħ i: tˤ u n") and said(two, 0, "m u ħ i: tˤ u m")
    assert not said(two, 0, "m u ħ i: t u n")


def test_what_makes_another_word_is_not_a_way_of_saying_it():
    wrong = [("ll a ð i: n a", "ll a d i: n a"),       # letter
             ("ʔ a n ʕ a m t a", "ʔ a n ʕ a m t u"),   # vowel
             ("m a l i k i", "m a: l i k i"),          # length
             ("ʔ i jj a: k a", "ʔ i j a: k a"),        # doubling
             ("n a ʕ b u d u", "n a b u d u"),         # a letter missing
             ("sˤ i rˤ aˤ: tˤ a", "sˤ i rˤ aˤ: t a")]
    for right, other in wrong:
        w = [word("كلمة", right)]
        assert said(w, 0, right) and not said(w, 0, other), other


def test_a_last_vowel_may_not_be_dropped_going_on():
    assert not said([word("نَعْبُدُ", "n a ʕ b u d u", "n a ʕ b u d Q")], 0,
                    "n a ʕ b u d")


def test_probabilities_are_merged_and_none_is_lost():
    full = ["Q", "a", "a:", "aˤ:", "r", "rˤ", "ɛ:", "|"]
    left = vocabulary(full)
    assert left == ["Q", "a", "a:", "r", "ɛ:", "|"]
    p = np.random.default_rng(0).dirichlet(np.ones(9), 5)
    q = p @ merger(full, left)
    assert np.allclose(q.sum(1), 1)
    assert np.allclose(q[:, 3], p[:, 3] + p[:, 4])
    assert np.allclose(q[:, 5], p[:, 7]) and np.allclose(q[:, 0], p[:, 0])
    # Who recites Hafs has no imala, whatever the large model thinks.
    h = p @ hafs_merger(full, left)
    assert np.allclose(h[:, 3], q[:, 3] + q[:, 5]) and not h[:, 5].any()


def test_a_neighbour_is_almost_and_a_stranger_is_wrong():
    s = lambda near, instead: {"near": near, "far": 0.0, "instead": instead}
    assert result(s(-4, "ħ → h")) == "ok"
    assert result(s(6, "ħ → h")) == "almost"
    assert result(s(9, "ħ → h")) == "wrong"
    assert result(s(6, "a → u")) == "wrong"
    assert result({"near": None, "far": None, "instead": ""}) == "wrong"


def test_a_habit_is_told_once():
    w = lambda r, i="": {"expected": "ħ a m", "result": r, "instead": i}
    told = habits([w("almost", "ħ → h")] * 3 + [w("ok")])
    assert told == [{"letter": "ħ", "like": "h", "times": 3, "of": 4}]
    assert habits([w("wrong", "ħ → h")] * 2) == []
    assert habits([w("wrong", "ħ → h")] * 3 + [w("ok")] * 9) == []


def test_a_mistake_that_is_also_a_way_of_saying_it_is_not_counted():
    import whole

    tokens = ["a", "j", "jj", "n", "|"]
    ids = {t: i + 1 for i, t in enumerate(tokens)}
    p = np.full((3, 6), 1e-6)
    p[0, ids["j"]] = p[2, ids["a"]] = p[1, 0] = 1
    w = {"sounds": [0, 1], "heard": "j a", "expected": "jj a"}
    s = lambda **k: whole.doubt(whole.score(
        np.log(p), [0, 2], {**w, **k}, ids, whole.confusions(tokens)))
    assert s() > 5
    assert s(rule={"first": {"j", "jj"}, "last": "", "lips": []}) < 0


def test_ordinary_people_teach_the_letters_and_not_the_rules():
    import torch
    from student import teach

    full = ["a", "n", "ŋ", "|"]
    m = torch.from_numpy(merger(full, vocabulary(full)))
    target = torch.zeros(2, 4, 5)
    target[:, :, 3] = 1                        # a hidden noon, throughout
    rules = torch.zeros(2, 4, 5, requires_grad=True)
    letters = torch.zeros(2, 4, 4, requires_grad=True)
    known, n = torch.tensor([True, False]), torch.tensor([4, 4])
    (teach(rules, target, n, known) + teach(letters, target @ m, n,
                                            known | True)).backward()
    assert rules.grad[0].abs().sum() > 0 and rules.grad[1].abs().sum() == 0
    assert letters.grad[1, :, 2].max() < 0     # towards the plain noon


def test_stopping_with_the_ending_still_said_is_the_word():
    w = simple_words([word("وَعِظَامًا", "w a ʕ i ðˤ aˤ: m a n",
                           "w a ʕ i ðˤ aˤ: m a:")])[0]
    stopped = w["forms"]["join", "stop"].split()
    can = ways(stopped, w["rule"])
    assert "w a ʕ i ðˤ a: m a n".split() in can and stopped in can
    assert "w a ʕ i ðˤ a: m u n".split() not in can
    # Going on without the ending is still not the word.
    assert stopped not in ways(w["forms"]["join", "join"].split(), w["rule"])


def test_a_rule_missed_is_the_word_and_is_told_apart():
    import whole

    tokens = "Q a a: b d l n r ɛ: i |".split()
    ids = {t: i + 1 for i, t in enumerate(tokens)}

    def one(text, heard):
        w = simple_words([word("كلمة", text)])[0]
        rows = []
        for t in heard.split():
            p = np.full((2, len(tokens) + 1), 1e-6)
            p[0, ids[t]] = p[1, 0] = 1
            rows += [*p]
        return whole.score(np.log(rows), list(range(0, len(rows), 2)),
                           {"sounds": list(range(len(rows) // 2)),
                            "heard": heard, "expected": text,
                            "rule": w["rule"]}, ids, whole.confusions(tokens))

    plain = one("n ɛ: r i", "n a: r i")
    assert whole.doubt(plain) < 0 and plain["missed"]["imala"] > 5
    assert set(plain["missed"]) == {"imala"}
    assert one("n ɛ: r i", "n ɛ: r i")["missed"]["imala"] < -5
    assert one("a b Q l", "a b l")["missed"]["qalqala"] > 5
    assert whole.doubt(one("a b Q l", "a d Q l")) > 5
    assert one("n a r i", "n a r i")["missed"] == {}
    assert whole.doubt(one("a b r a", "a b Q r a")) < 5
    # A letter left out, in a long word, and one nobody expects there.
    gone = one("n a b a d a r a n i", "n a b a d a a n i")
    assert whole.doubt(gone) > 5 and gone["instead"] == "r → –"
    assert result(gone) == "wrong"


def test_a_rule_can_be_asked_for():
    w = simple_words([MAN, YAQUL])
    keep = lambda n, t: t.split() in ways(
        w[n]["forms"]["join", "join"].split(), w[n]["rule"], ["idgham"])
    assert keep(0, "m a") and not keep(0, "m a n")
    assert keep(1, "j̃ a q u: l u") and not keep(1, "j a q u: l u")


def test_nothing_is_taught_where_a_word_is_passed_over():
    import torch
    from student import teach

    target = torch.zeros(1, 6, 4)
    target[:, :, 2] = 1
    target[:, 2:4] = 0
    x = torch.zeros(1, 6, 4, requires_grad=True)
    teach(x, target, torch.tensor([6]), torch.tensor([True]), late=0
          ).backward()
    assert x.grad[0, 2:4].abs().sum() == 0 and x.grad[0, 1].abs().sum() > 0


def test_letters_and_rules_are_told_apart():
    import whole
    from simple import TAG, TAGS, letters, tagger

    full = "Q a a: b bb d i i: j jj j̃ l m n q r rˤ u u: ɛ: |".split()
    bare = vocabulary(full, letters)
    assert not {"Q", "ɛ:", "j̃", "rˤ"} & set(bare)
    assert set(TAG.values()) | {"plain"} == set(TAGS)
    words = [MAN, YAQUL, word("قَبْلَ", "q a b Q l a"),
             word("نَّارِ", "n ɛ: r i"), word("رَبِّ", "rˤ a bb i")]

    def both(heard):
        rows = []
        for t in heard.split():
            p = np.full((2, len(full) + 1), 1e-6)
            p[0, full.index(t) + 1] = p[1, 0] = 1
            rows += [*p]
        rows = np.array(rows)
        return whole.judge_tags(np.log(rows @ merger(full, bare, letters)),
                                np.log(rows @ tagger(full)), words, bare)[0]

    good = both("m a j̃ a q u: l u q a b Q l a n ɛ: r i rˤ a bb i")
    assert all(whole.doubt(w) < 0 for w in good)
    assert all(v < -5 for w in good for v in w["missed"].values())
    assert set(good[3]["missed"]) == {"imala", "tafkhim"}
    miss = both("m a n j a q u: l u q a b l a n a: rˤ i r a bb i")
    assert all(whole.doubt(w) < 0 for w in miss)
    assert miss[0]["missed"]["idgham"] > 5 and miss[1]["missed"]["idgham"] > 5
    assert miss[2]["missed"]["qalqala"] > 5 and miss[3]["missed"]["imala"] > 5
    assert miss[3]["missed"]["tafkhim"] > 5 and miss[4]["missed"]["tafkhim"] > 5
    wrong = both("m a j̃ a q i: l u q a b Q l a n ɛ: r i rˤ a bb i")
    assert whole.doubt(wrong[1]) > 5 and whole.doubt(wrong[2]) < 0
    assert wrong[2]["missed"]["qalqala"] < -5


def test_what_the_large_model_says_of_hafs_by_habit_is_not_taught():
    from simple import TAGS, hafs_tagger

    full = ["Q", "a:", "aˤ:", "l", "lˤ", "ɛ:", "ñ"]
    m = hafs_tagger(full)
    tag = lambda t: [TAGS[i] for i in np.flatnonzero(m[1 + full.index(t), 1:])]
    assert tag("ɛ:") == ["plain"] and tag("l") == tag("lˤ") == []
    assert tag("Q") == ["qalqala"] and tag("ñ") == ["ghunna"]


def test_two_layers_are_taught_to_speak_at_one_time():
    import torch
    from student import teach, teach_together

    torch.manual_seed(0)
    a, b = torch.randn(3, 9, 4), torch.randn(3, 9, 5)
    x, y = torch.rand(3, 9, 4), torch.rand(3, 9, 5)
    x, y = x / x.sum(-1, keepdim=True), y / y.sum(-1, keepdim=True)
    n, has = torch.tensor([9, 7, 8]), torch.tensor([True, True, False])
    one, two = teach_together([(a, x), (b, y)], n, has)
    # No better than each at its own best time, and the same with one alone.
    assert one >= teach(a, x, n, has) - 1e-6 and two >= teach(b, y, n, has) - 1e-6
    assert torch.allclose(teach_together([(a, x)], n, has)[0],
                          teach(a, x, n, has))
