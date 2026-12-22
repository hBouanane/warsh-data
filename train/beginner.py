"""Judge a beginner: the right word with the right harakat, and nothing else.

The strict check holds a reader to a professional's recitation. A beginner is
asked for less, and the line is drawn by what each kind of fault means:

    a letter from a slightly wrong makhraj   not flagged: if the letter that
                                             was due is among the model's top
                                             three guesses there, it was meant
    a wrong, missing or added haraka         flagged
    a missing or added shadda                flagged
    a hamza that is not in Warsh, or the
    other way about; the Hafs form of a word flagged, and said to be Hafs
    how long a madd is held, ghunna, ikhfa,
    idgham, tafkhim, qalqala                 not judged
    stopping anywhere; saying words again    not judged

A hamza never gets the benefit of the three guesses. ``al-mu'minuna`` for
``al-muminuna`` is a clear reading of another riwayah, not a makhraj.

What Hafs says is asked of the phonemiser, like every other form.
"""

from __future__ import annotations

import difflib
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from verdict import ALLOPHONES, LENGTH, PAUSE, SAME_SOUND, VOWELS, forms_of

GUESSES = 3
HAMZA = "ʔ"
QALQALA = {"q", "tˤ", "b", "ʒ", "d"}
ASSIMILATED = {"ñ", "m̃", "w̃", "j̃"}

WINDOW, OVERLAP = 16.0, 4.0
"""Seconds. Attention costs the square of a clip's length, and twenty seconds
is the most a 4 GB card holds."""


class Unit(NamedTuple):
    sound: str            # the letter or vowel, without length or shadda
    double: bool
    token: str            # as written
    at: int               # its place in the list it came from


def _single(token: str) -> Tuple[str, bool]:
    half = len(token) // 2
    if half and token[:half] == token[half:]:
        return token[:half], True
    return token, False


def sound_of(token: str) -> Optional[str]:
    """The letter or vowel a token is, or None for a stop or a qalqala."""
    if token == "ɛ:":
        return token
    folded = ALLOPHONES.get(token, token)
    if folded is None:
        return None
    return _single(LENGTH.get(folded, folded))[0]


def units(tokens: Sequence[str]) -> List[Unit]:
    """The letters and vowels. A qalqala with no letter before it stands for
    the letter: the release was heard, so the letter was said."""
    out: List[Unit] = []
    kept = [(i, t) for i, t in enumerate(tokens)
            if sound_of(t) is not None
            or t == "Q" and (not i or sound_of(tokens[i - 1]) not in QALQALA)]
    skip = False
    for k, (i, token) in enumerate(kept):
        if skip:
            skip = False
            continue
        after = kept[k + 1][1] if k + 1 < len(kept) else None
        if token == "Q":
            out.append(Unit("Q", False, token, i))
            continue
        skip = (token, after) in SAME_SOUND       # ``i j`` is one long i
        out.append(Unit(sound_of(token), _single(
            ALLOPHONES.get(token, token) or "")[1], token, i))
    return out


# ------------------------------------------------------------ reading audio

def guesses(probs, vocab, count: int = GUESSES):
    """``(tokens, where each began in frames, the likeliest sounds there)``.

    The guesses are distinct letters: ``d`` and ``dd`` are one guess.
    """
    sounds = [sound_of(t) for t in vocab.tokens]
    tokens, frames, peaks, best, previous = [], [], [], [], 0
    top = probs.max(-1)
    for frame, (i, p) in enumerate(zip(top.indices.tolist(),
                                       top.values.tolist())):
        if i and i != previous:
            tokens.append(vocab.tokens[i - 1])
            frames.append(frame)
            peaks.append(frame)
            best.append(p)
        elif i and p > best[-1]:
            peaks[-1], best[-1] = frame, p
        previous = i
    near = []
    for frame in peaks:
        found: List[str] = []
        for i in probs[frame].argsort(descending=True).tolist():
            s = sounds[i - 1] if i else None
            if s and s not in found:
                found.append(s)
                if len(found) == count:
                    break
        near.append(found)
    return tokens, frames, near


def read_long(run, wave, rate: int = 16000, window: float = WINDOW,
              overlap: float = OVERLAP):
    """The probabilities for a recording of any length, read in pieces.

    ``run`` takes a wave and gives its frames. Neighbouring pieces share a few
    seconds and are joined at a frame both of them call blank, so that no
    sound is cut in two or counted twice, and neither piece is believed near
    its own edge, where it has heard only half of what is there.
    """
    import torch

    size, step = int(window * rate), int((window - overlap) * rate)
    if len(wave) <= size:
        return run(wave)
    whole, start = None, 0
    while True:
        piece = run(wave[start:start + size])
        per_frame = min(size, len(wave) - start) / len(piece)
        if whole is None:
            whole = piece
            scale = per_frame
        else:
            offset = round(start / scale)
            shared = min(len(whole) - offset, len(piece))
            quiet = torch.minimum(whole[offset:offset + shared, 0],
                                  piece[:shared, 0])
            middle = shared // 2
            order = sorted(range(shared), key=lambda i: abs(i - middle))
            cut = next((i for i in order if quiet[i] > 0.9),
                       int(quiet.argmax()))
            whole = torch.cat([whole[:offset + cut], piece[cut:]])
        if start + size >= len(wave):
            return whole
        start += step


# ---------------------------------------------------------- the Hafs reading

def hafs_forms(hafs, words: Sequence[Dict[str, object]],
               reach: int = 6) -> List[List[List[str]]]:
    """For each Warsh word, how Hafs says it: read on, and stopped on.

    The two number their ayat differently, so the words are matched by their
    letters over a few ayat either side. A word with no clear match has none.
    """
    from forms import _analyse

    def bones(tokens):
        return "".join(u.sound for u in units(tokens)
                       if u.sound not in VOWELS and u.sound != HAMZA)

    out: List[List[List[str]]] = [[] for _ in words]
    by_surah: Dict[int, List[int]] = {}
    for n, w in enumerate(words):
        by_surah.setdefault(int(str(w["ref"]).split(":")[0]), []).append(n)
    for surah, members in by_surah.items():
        ayat = [int(str(words[n]["ref"]).split(":")[1]) for n in members]
        lo, joined = max(1, min(ayat) - reach), None
        for hi in range(max(ayat) + reach, lo - 1, -1):
            try:
                ref = f"{surah}:{lo}-{surah}:{hi}"
                joined = _analyse(hafs, ref)
                break
            except ValueError:
                continue
        if not joined:
            continue
        stopped = _analyse(hafs, ref, [w[0] for w in joined])
        mine = [bones(forms_of(words[n])["join", "join"]) for n in members]
        theirs = [bones(w[2].split()) for w in joined]
        for tag, a, b, c, d in difflib.SequenceMatcher(
                a=mine, b=theirs, autojunk=False).get_opcodes():
            if tag == "equal" or (tag == "replace" and b - a == d - c):
                for i in range(b - a):
                    out[members[a + i]] = [joined[c + i][2].split(),
                                           stopped[c + i][2].split()]
    return out


# ------------------------------------------------------------------ judging

def _doubling_matters(first: bool) -> bool:
    """Not on a word's first letter, where the shadda is idgham's doing."""
    return not first


def compare(want: Sequence[Unit], got: Sequence[Unit],
            near: Sequence[Sequence[str]]) -> List[tuple]:
    """The faults, as ``(kind, wanted unit, heard unit)`` in order."""

    def forgiven(w: Unit, g: Unit) -> bool:
        if HAMZA in (w.sound, g.sound):
            return False
        if w.token in ASSIMILATED and g.sound == "n":
            return True
        return w.sound in near[g.at]

    def price(i: int, g: Unit) -> Tuple[float, Optional[str]]:
        w = want[i]
        if g.sound == "Q":
            return (0.0, None) if w.sound in QALQALA else (2.5, "other")
        if (w.sound, g.sound) == ("a", "ɛ:"):
            # Warsh tilts more of these than the text marks, at a stop above
            # all, and nobody arrives at it by mistake.
            return 0.05, None
        if w.sound == g.sound:
            if (w.double != g.double and w.sound not in VOWELS
                    and _doubling_matters(i == 0)):
                return 0.9, "shadda"
            return 0.0, None
        if (w.sound in VOWELS) != (g.sound in VOWELS):
            return 2.5, "other"
        if w.sound in VOWELS:
            return 1.0, "vowel"
        return (0.1, None) if forgiven(w, g) else (1.4, "letter")

    rows, cols = len(want), len(got)
    cost = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        for j in range(cols + 1):
            if i or j:
                cost[i][j] = min(
                    ([cost[i - 1][j] + 1] if i else [])
                    + ([cost[i][j - 1] + 1] if j else [])
                    + ([cost[i - 1][j - 1] + price(i - 1, got[j - 1])[0]]
                       if i and j else []))
    faults, i, j = [], rows, cols
    # A qalqala that matched no letter was only a qalqala.
    heard = lambda fs: [f for f in fs if not (
        f[0] == "added" and f[2].sound == "Q")]
    while i or j:
        if i and j:
            paid, kind = price(i - 1, got[j - 1])
            if abs(cost[i][j] - cost[i - 1][j - 1] - paid) < 1e-9:
                if kind:
                    faults.append((kind, want[i - 1], got[j - 1]))
                i, j = i - 1, j - 1
                continue
        if j and abs(cost[i][j] - cost[i][j - 1] - 1) < 1e-9:
            faults.append(("added", None, got[j - 1]))
            j -= 1
        else:
            faults.append(("missing", want[i - 1], None))
            i -= 1
    return heard(faults[::-1])


def _found_in(run: Sequence[str], text: Sequence[str]) -> bool:
    """Is ``run`` said, near enough, somewhere in ``text``?"""
    row = [0] * (len(text) + 1)
    for i, a in enumerate(run, 1):
        new = [i]
        for j, b in enumerate(text, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (a != b)))
        row = new
    return min(row) <= len(run) * 0.25


def _trimmed(got: Sequence[Unit], before: Sequence[str], word: Sequence[str],
             opening: bool):
    """What was heard, whole and without each stretch before it that was only
    earlier words said again -- or, at the start, said before beginning."""
    yield got, False
    sounds = [u.sound for u in got]
    for k in range(3, len(got) - 1):
        if (opening and k >= 6) or _found_in(sounds[:k], [*before, *word]):
            yield got[k:], opening


def _without_repeats(faults: List[tuple], before: Sequence[str],
                     word: Sequence[str], opening: bool) -> List[tuple]:
    """Drop what was added by saying words again, or before beginning."""
    out, k = [], 0
    while k < len(faults):
        end = k
        while (end < len(faults) and faults[end][0] == "added"
               and faults[end][2].at == faults[k][2].at + sum(
                   1 for _ in range(k, end))):
            end += 1
        if end == k:
            out.append(faults[k])
            k += 1
            continue
        run = [f[2].sound for f in faults[k:end]]
        again = (len(run) >= 3 and _found_in(run, [*before, *word])
                 or len(run) >= 2 and list(word[:len(run)]) == run
                 or opening and len(run) >= 6)
        if not again:
            out.extend(faults[k:end])
        k = end
    return out


NAMES = {"a": "fatha", "i": "kasra", "u": "damma", "ɛ:": "ɛ:"}


def _say(fault: tuple) -> str:
    kind, want, got = fault
    name = lambda u: NAMES.get(u.sound, u.sound)
    if kind == "vowel":
        return f"{name(got)} instead of {name(want)}"
    if kind == "shadda":
        return (f"missing shadda on {want.sound}" if want.double
                else f"shadda added on {want.sound}")
    if kind == "added":
        if got.sound == HAMZA:
            return "a hamza that Warsh does not have here"
        return f"added {name(got)}"
    if kind == "missing":
        return f"missing {name(want)}"
    return f"{name(got)} instead of {name(want)}"


def judge(judged: Sequence[Dict[str, object]],
          words: Sequence[Dict[str, object]], heard: Sequence[str],
          near: Sequence[Sequence[str]],
          hafs: Sequence[List[List[str]]] = ()) -> List[Dict[str, object]]:
    """The strict verdicts, judged again for a beginner.

    ``judged`` is only used for which sounds belong to which word.
    """
    forms = [[f for f in dict.fromkeys(
        tuple(v) for v in forms_of(w).values())] for w in words]
    reached = [n for n, w in enumerate(judged) if w.get("sounds")]
    last = reached[-1] if reached else -1
    if hafs:
        forms = [_respelt(f, h) for f, h in zip(forms, hafs)]
    out = []
    for n, w in enumerate(judged):
        entry = {**w, "verdict": "ok", "detail": ""}
        out.append(entry)
        here = [i for i in w.get("sounds") or [] if heard[i] != PAUSE]
        if not here:
            if w["verdict"] == "ok":
                continue
            entry.update(verdict="unread" if n > last else "wrong",
                         detail="not read")
            continue
        tokens = [heard[i] for i in here]
        got = units(tokens)
        close = [near[i] for i in here]
        before = [u.sound for m in range(max(0, n - 12), n)
                  for u in units(forms[m][0])]
        best = None
        for form in forms[n]:
            want = units(form)
            faults = _fewest(want, got, close, before, n == reached[0])
            if (faults and faults[-1][0] == "added"
                    and faults[-1][2].sound == "n" and n + 1 < len(words)):
                # ``min`` before a letter it should have melted into.
                first = units(forms[n + 1][0])[:1]
                if first and (first[0].double or first[0].token in ASSIMILATED):
                    faults = faults[:-1]
            if best is None or len(faults) < len(best):
                best = faults
        other = hafs[n] if n < len(hafs) else []
        is_hafs = _is_hafs(tokens, forms[n], other)
        if best or is_hafs:
            said = "; ".join(_say(f) for f in best)
            if is_hafs:
                said = "this is the Hafs reading" + (f": {said}" if said else
                                                     " (the length differs)")
            entry.update(verdict="wrong", detail=said)
    return out


def _fewest(want, got, near, before, opening) -> List[tuple]:
    word = [u.sound for u in want]
    best = None
    extra = len(got) - len(want)
    for part, joined in (_trimmed(got, before, word, opening) if extra >= 3
                         else [(got, False)]):
        faults = _without_repeats(compare(want, part, near), before, word,
                                  opening)
        if (joined and faults and faults[0][0] == "missing"
                and faults[0][1] is want[0] and want[0].sound == HAMZA):
            faults = faults[1:]         # run on from the basmala
        if best is None or len(faults) < len(best):
            best = faults
    return best


def _respelt(forms, hafs) -> List[Tuple[str, ...]]:
    """``al-a'laa`` before ``alladhi`` is written with a yaa, and the
    phonemiser reads it out. Hafs, which spells it otherwise, shows there is
    none to say."""
    out = list(forms)
    ends = [f[-1:] for f in hafs]
    for f in forms:
        if f[-2:] == ("a", "j") and hafs and ["j"] not in ends:
            out.append(f[:-1])
    return out


def _is_hafs(tokens: Sequence[str], warsh, hafs) -> bool:
    """Said just as Hafs has it, where that is not also how Warsh has it."""
    from verdict import fold

    def plain(ts):
        return [t if t == "ɛ:" else {"aˤ:": "a:"}.get(t, t) for t in fold(ts)]

    said = plain(tokens)
    return (any(plain(f) == said for f in hafs)
            and all(plain(f) != said for f in warsh))


def summarise(judged: Sequence[Dict[str, object]]) -> Dict[str, object]:
    wrong = sum(w["verdict"] == "wrong" for w in judged)
    read = sum(w["verdict"] != "unread" for w in judged)
    line = (f"All {read} words right." if not wrong else
            f"{wrong} of {read} words to look at.")
    return {"words": read, "wrong": wrong, "madd": 0, "line": line}
