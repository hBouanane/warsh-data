"""What the small model's two last layers write, in either of two ways.

Warsh's 72 sounds say at once which letter it is and how it is recited.

``small-full``     one layer writes ``simple``: the letters, and with sounds of
                   their own imala, idgham and qalqala, which a user may turn
                   off. The other writes all 72.
``letters-rules``  one layer writes ``letters`` and nothing of any rule. The
                   other writes no letter: for each sound it says the rule
                   heard in it (``TAGS``), as ``b`` and qalqala, or ``a:`` and
                   imala.

To miss a rule is not to say another word, so ``ways`` gives a word with and
without them, and whether the rule was kept is asked apart.
"""

from __future__ import annotations

import collections
import re
from typing import Dict, List, Optional, Sequence

MERGED = {"ŋ": "n", "rˤ": "r", "rˤrˤ": "rr", "lˤ": "l", "lˤlˤ": "ll",
          "aˤ:": "a:", "ʔ̞": "ʔ"}
SINGLE = {"ñ": "n", "m̃": "m", "j̃": "j", "w̃": "w"}
"""Doubled with a hum, and the letter that is doubled."""

BARE = {"ñ": "nn", "m̃": "mm", "j̃": "jj", "w̃": "ww", "ɛ:": "a:"}

TAGS = ("plain", "imala", "qalqala", "ghunna", "idgham", "ikhfa", "tafkhim",
        "tashil")
TAG = {"ɛ:": "imala", "Q": "qalqala", "ñ": "ghunna", "m̃": "ghunna",
       "j̃": "idgham", "w̃": "idgham", "ŋ": "ikhfa", "ʔ̞": "tashil",
       "rˤ": "tafkhim", "rˤrˤ": "tafkhim", "lˤ": "tafkhim",
       "lˤlˤ": "tafkhim", "aˤ:": "tafkhim"}
"""The rule in each of the 72 sounds; ``plain`` for the others. None has two:
a letter that is always heavy, as ``sˤ``, is so by its name."""

RULES = ("imala", "idgham", "qalqala")

VOWELS = {"a", "i", "u", "a:", "i:", "u:"}
CLOSE = [{"ħ", "h"}, {"sˤ", "s"}, {"tˤ", "t"}, {"dˤ", "d"}, {"ð", "z"},
         {"q", "k"}, {"ʕ", "ʔ"}, {"θ", "s"}, {"ðˤ", "ð"}, {"dˤ", "ðˤ"},
         {"x", "ħ"}, {"ɣ", "x"}]
"""Letters a beginner's tongue puts between one another."""

TANWEEN = re.compile("[\u064b-\u064d\u0656\u0657\u065e\u06e2]")
HARAKAT = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed]")


def simple(tokens: Sequence[str]) -> List[str]:
    return [MERGED.get(t, t) for t in tokens]


def letters(tokens: Sequence[str]) -> List[str]:
    """``simple`` without the rules either."""
    return [BARE.get(t, t) for t in simple(tokens) if t != "Q"]


def vocabulary(tokens: Sequence[str], to=simple) -> List[str]:
    """What is left of ``tokens``, by ``simple`` or ``letters``; the pause
    stays last."""
    left = set(to(tokens))
    return sorted(left - {"|"}) + (["|"] if "|" in left else [])


def merger(tokens: Sequence[str], simpler: Sequence[str], to=simple):
    """``[full + 1, simple + 1]``: probabilities times this are merged ones.
    The blank is 0 in both, and takes what is dropped."""
    import numpy as np

    at = {t: i + 1 for i, t in enumerate(simpler)}
    out = np.zeros((len(tokens) + 1, len(simpler) + 1), np.float32)
    out[0, 0] = 1
    for i, t in enumerate(tokens):
        left = to([t])
        out[i + 1, at[left[0]] if left else 0] = 1
    return out


def tagger(tokens: Sequence[str]):
    """``[full + 1, tags + 1]``, as ``merger``: which rule, not which letter."""
    import numpy as np

    out = np.zeros((len(tokens) + 1, len(TAGS) + 1), np.float32)
    out[0, 0] = 1
    for i, t in enumerate(tokens):
        out[i + 1, 1 + TAGS.index(TAG.get(t, "plain"))] = 1
    return out


def hafs_tagger(tokens: Sequence[str]):
    """``tagger`` for who recites Hafs. The large model hears Warsh's habits in
    them: its imala is a plain ``a:`` there, and of raa and laam, whose weight
    is not the same in both, nothing is said: a row of noughts."""
    out = tagger(tokens)
    for i, t in enumerate(tokens):
        if t == "ɛ:":
            out[i + 1] = 0
            out[i + 1, 1 + TAGS.index("plain")] = 1
        elif MERGED.get(t, t) in {"r", "rr", "l", "ll"}:
            out[i + 1] = 0
    return out


def hafs_merger(tokens: Sequence[str], simpler: Sequence[str]):
    """``merger`` for who recites Hafs, which has no imala here: the large
    model writes it out of habit, in the place it has in Warsh."""
    out = merger(tokens, simpler)
    if "ɛ:" in simpler:
        tilt, plain = (simpler.index(t) + 1 for t in ("ɛ:", "a:"))
        out[:, plain] += out[:, tilt]
        out[:, tilt] = 0
    return out


def _ends_in_noon(text: str) -> bool:
    return bool(TANWEEN.search(text[-3:])) or \
        HARAKAT.sub("", text).endswith("ن")


def _single(token: str) -> Optional[str]:
    if token in SINGLE:
        return SINGLE[token]
    half = len(token) // 2
    return token[:half] if half and token[:half] * 2 == token else None


def simple_words(words: Sequence[Dict[str, object]]) -> List[dict]:
    """The words in simple sounds, each with what ``ways`` has to know."""
    out = []
    for n, w in enumerate(words):
        full = list(w["forms"].values())
        after = (words[n + 1]["forms"]["join", "join"].split()
                 if n + 1 < len(words) else [])
        joined = w["forms"]["join", "join"].split()
        bare = HARAKAT.sub("", w["text"])
        rule = {
            # Its first letter is double only because of the word before.
            "first": {simple(f.split())[0] for f in full if f.split()},
            # A noon, or a meem, that goes into the next word or hides.
            "last": ("n" if joined and joined[-1] in {"a", "i", "u"}
                     and _ends_in_noon(w["text"]) and after
                     else "m" if joined and joined[-1] in {"a", "i", "u"}
                     and bare.endswith("م")
                     and any(f.split()[-1:] == ["m"] for f in full) else ""),
            # Stopped on with its ending still said, it is the same word.
            "on": {" ".join(simple(w["forms"][begin, "stop"].split())):
                   " ".join(simple(w["forms"][begin, "join"].split()))
                   for begin in ("join", "start")},
            # Hidden before a baa it is nearly a meem.
            "lips": [i for i, t in enumerate(joined) if t == "ŋ" and (
                (joined + after)[i + 1:i + 2] or [""])[0] in {"b", "bb"}]}
        out.append({**w, "rule": rule, "forms": {
            k: " ".join(simple(f.split())) for k, f in w["forms"].items()},
            "phonemes": " ".join(simple(w["phonemes"].split()))})
    return out


def letter_words(words: Sequence[dict]) -> List[dict]:
    """Those of ``simple_words`` again, in letters only."""
    bare = lambda text: " ".join(letters(text.split()))
    return [{**w, "forms": {k: bare(f) for k, f in w["forms"].items()},
             "phonemes": bare(w["phonemes"]),
             "rule": {**w["rule"], "first": set(letters(w["rule"]["first"])),
                      "on": {bare(a): bare(b)
                             for a, b in w["rule"]["on"].items()}}}
            for w in words]


def ways(expected: Sequence[str], rule: dict, keep: Sequence[str] = ()
         ) -> List[List[str]]:
    """Every way of saying ``expected`` that is still the word; only those
    that keep the rules ``keep``."""
    out = [list(expected)]
    if not expected:
        return out

    def also(change) -> None:
        for w in list(out):
            for made in change(w):
                if made and made not in out:
                    out.append(made)

    on = rule.get("on", {}).get(" ".join(expected), "").split()
    also(lambda w: [on])
    if "idgham" not in keep:
        def apart(w):
            one = _single(w[0])
            if one and one in rule["first"]:
                yield [one, *w[1:]]
                if w[0] in SINGLE:             # gone in, but with no hum
                    yield [one * 2, *w[1:]]
        also(apart)
        if rule["last"]:
            also(lambda w: [w + [rule["last"]]]
                 if w[-1] in {"a", "i", "u"} else [])
    if rule["lips"]:
        also(lambda w: [["m" if t == "n" and (
            i == len(w) - 1 or w[i + 1] in {"b", "bb"}) else t
            for i, t in enumerate(w)]])
    if "qalqala" not in keep:
        also(lambda w: [[t for t in w if t != "Q"]])
    if "imala" not in keep:
        also(lambda w: [["a:" if t == "ɛ:" else t for t in w]])
    return out


def hand_back(judged: List[dict], words: Sequence[dict]) -> List[dict]:
    """The noon of ``man`` said plainly before ``yaquulu`` belongs to ``man``.

    The alignment knows only ``ma`` there, and may give the noon to the next
    word, making that wrong."""
    for n, word in enumerate(words[:len(judged) - 1]):
        last, mine, its = word["rule"]["last"], judged[n], judged[n + 1]
        said, want = its["heard"].split(), its["expected"].split()
        if (last and mine["sounds"] and len(said) > 1 and said[0] == last
                and want and _single(want[0]) != last and want[0] != last
                and mine["heard"].split()[-1] in {"a", "i", "u"}):
            mine["heard"] += " " + last
            mine["sounds"] = [*mine["sounds"], its["sounds"][0]]
            its["heard"] = " ".join(said[1:])
            its["sounds"] = its["sounds"][1:]
    return judged


def is_close(a: str, b: str) -> bool:
    """One letter for its neighbour, single or double alike."""
    a, b = _single(a) or a, _single(b) or b
    return {a, b} in CLOSE


ALMOST, WRONG, CLOSER = 2.0, 5.0, 3.0
"""Where a word becomes doubtful, where wrong, and how much more it takes when
what was heard is only a neighbour of the letter. To be set by a teacher's
answers on beginners; until then these are guesses."""


def result(scored: dict, almost: float = ALMOST, wrong: float = WRONG,
           closer: float = CLOSER) -> str:
    """``ok``, ``almost`` or ``wrong`` for what ``whole.score`` returned."""
    from whole import doubt

    change = scored["instead"].split(" → ")
    near = (scored["near"] is not None and len(change) == 2
            and is_close(*change) and doubt(scored) == scored["near"])
    much = doubt(scored)
    if much > wrong + (closer if near else 0):
        return "wrong"
    return "almost" if much > almost else "ok"


def habits(judged: Sequence[dict], least: int = 3, share: float = 0.4
           ) -> List[dict]:
    """Letters that keep coming out as the same neighbour.

    ``judged``: words with ``expected``, ``result`` and ``instead``. Said once
    this helps; said at every word it only discourages.
    """
    had, went = collections.Counter(), collections.Counter()
    for w in judged:
        letters = {_single(t) or t for t in w["expected"].split()}
        had.update(letters)
        change = (w.get("instead") or "").split(" → ")
        if w["result"] != "ok" and len(change) == 2 and is_close(*change):
            went[tuple(_single(t) or t for t in change)] += 1
    return [{"letter": a, "like": b, "times": n, "of": had[a]}
            for (a, b), n in went.most_common()
            if n >= least and n >= share * had[a]]
