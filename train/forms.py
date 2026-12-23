"""Every way a word can correctly be said, asked of the phonemiser.

How a word sounds depends on what is either side of it. Read on, it joins its
neighbours; stopped on, its ending changes; begun from rest, its opening does.
``huwa`` stops as ``huu``, ``kufu'an`` as ``kufu'aa``, ``allahu`` starts with a
hamza it does not otherwise have. Those are the phonemiser's rules, and it
applies all of them -- so they are read from it, never restated here.

There are two sides and two states for each, so four forms:

    ("join", "join")    read through
    ("join", "stop")    waqf on this word
    ("start", "join")   ibtida from this word
    ("start", "stop")   the word alone

A boundary only affects the two words it lies between, so four passes cover
every word of a passage: no stops, a stop everywhere, and a stop after every
other word, both ways round. ``test_forms`` checks that against passages
phonemised whole with stops placed at random.
"""

from __future__ import annotations

import collections
import re
from typing import Dict, List, Sequence, Tuple

Form = Tuple[str, str]
JOIN, START, STOP = "join", "start", "stop"


def mend(phonemes: str) -> str:
    """``wa-llayli`` where the phonemiser has ``waljli``.

    Warsh's text writes the word with one lam and no shadda, and joined to
    ``wa`` or ``bi`` it is read letter by letter: 14 words, and the only ones
    in the Qur'an with three consonants in a row but the names of letters.
    """
    return re.sub(r"(?<!\S)([ai]) l j l(?!\S)", r"\1 ll a j l", phonemes)


def _analyse(phonemizer, ref: str, stops: Sequence[str] = ()):
    result = phonemizer.analyse(ref, stop_refs=list(stops))
    by_word = collections.defaultdict(list)
    for sound in result.sounds:
        by_word[sound.word_id.value].append(sound.token)
    return [(w.ref, w.text, mend(" ".join(by_word[w.id.value])))
            for w in result.words]


def _with_neighbours(phonemizer, first: str, last: str):
    """The passage and an ayah either side, or as much of that as exists.

    The last word needs something after it or it has no joined form at all,
    and a reciter who stops on it with the ending still sounded could not be
    told apart from one who said another word.
    """
    s1, a1 = (int(x) for x in first.split(":")[:2])
    s2, a2 = (int(x) for x in last.split(":")[:2])
    lead = f"{s1}:{max(1, a1 - 1)}"
    for tail in (f"{s2}:{a2 + 1}", f"{s2 + 1}:1", f"{s2}:{a2}"):
        ref = lead if lead == tail else f"{lead}-{tail}"
        try:
            return ref, _analyse(phonemizer, ref)
        except ValueError:
            continue
    raise ValueError(f"no text around {first}-{last}")


def word_forms(phonemizer, ref: str) -> List[Dict[str, object]]:
    """The words of ``ref``, each with its four forms."""
    asked = [w[0] for w in _analyse(phonemizer, ref)]
    wide, joined = _with_neighbours(phonemizer, asked[0], asked[-1])
    refs = [w[0] for w in joined]
    everywhere = _analyse(phonemizer, wide, refs)
    after_even = _analyse(phonemizer, wide, refs[0::2])
    after_odd = _analyse(phonemizer, wide, refs[1::2])

    out: List[Dict[str, object]] = []
    lo = refs.index(asked[0])
    for i in range(lo, lo + len(asked)):
        stopped, started = ((after_even, after_odd) if i % 2 == 0
                            else (after_odd, after_even))
        forms = {(JOIN, JOIN): joined[i][2], (JOIN, STOP): stopped[i][2],
                 (START, JOIN): started[i][2], (START, STOP): everywhere[i][2]}
        if i == lo:
            # A recitation begins from rest, whatever the text before it.
            forms[(JOIN, JOIN)] = forms[(START, JOIN)]
            forms[(JOIN, STOP)] = forms[(START, STOP)]
        out.append({"ref": refs[i], "text": joined[i][1],
                    "phonemes": forms[(JOIN, JOIN)], "forms": forms})
    return out
