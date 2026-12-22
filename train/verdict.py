"""Judge a recitation word by word, not phoneme by phoneme.

A phoneme-level report is unusable. Two flags on a correct reading --

    at 83: said 'i:', expected 'i j'
    at 167: dropped 'n'

-- ask the reciter to map an IPA position back onto a word they were reading
rather than hearing, and both of those are the same sound written two ways.
Nothing was wrong. A checker that reports them is a checker people turn off.

So the unit is the word, and the question for each is the one a teacher asks:
*is this the word they meant?* A word whose consonants are right and whose
vowels differ only in length was said correctly. A word with a consonant
wrong is a different word.

The line is drawn at the consonant skeleton, which is also where the riwayat
differ. Dropping or adding a hamza is not a small thing -- it is most of what
separates Warsh from Hafs -- so it counts as a consonant error even when a
single phoneme is involved. Vowel length, by contrast, is madd: worth saying,
never worth calling the word wrong.

Three outcomes:

    ok      the word they meant, said correctly
    minor   the right word; the madd or the tanween differs
    wrong   a different word

The middle one exists because madd is the single largest source of
disagreement between this inventory and a human reader, and because the
inventory cannot represent it anyway: a: is a: whether held two counts or
six.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VOWELS = {"a", "i", "u", "a:", "i:", "u:", "aˤ:", "ɛ:"}

LENGTH = {"a:": "a", "i:": "i", "u:": "u", "aˤ:": "a", "ɛ:": "a"}
"""Long to short. Madd is a duration, and the inventory does not carry it."""

SAME_SOUND = {
    ("i", "j"): "i:",
    ("u", "w"): "u:",
}
"""Sequences that are one sound written as two.

A yaa after a kasra with no vowel of its own *is* the long i -- ``i j`` and
``i:`` are the same thing, and which one comes out depends on how the text
was pointed, not on what was said. Same for waw after damma. These produced
the flag quoted above.
"""

ALLOPHONES = {
    "ŋ": "n", "ñ": "n", "m̃": "m", "w̃": "w", "j̃": "j",
    "rˤ": "r", "rˤrˤ": "rr", "lˤ": "l", "lˤlˤ": "ll",
    "aˤ:": "a:",
    "ʔ̞": "ʔ",
    "Q": None,
    "|": None,
}
"""Sounds a tajweed rule produces from a letter, folded back to the letter.

Ikhfa, idgham, iqlab, ghunna, tafkheem, tashil, qalqalah. The letter is the
same; the rule changed how it is said. ``ʔ̞`` folds to ``ʔ`` rather than
vanishing: tashil softens a hamza, it does not remove it, and a hamza that
is simply absent is a different reading.
"""

STRICT = {"sˤ", "dˤ", "tˤ", "ðˤ", "sˤsˤ", "dˤdˤ", "tˤtˤ", "ðˤðˤ", "ʔ"}
"""Never folded away. Saad is not seen, and a hamza is not optional."""

PAUSE = "|"
"""The stop, which is not itself an error.

It used to be in STRICT, and that was wrong, because it confused the two jobs
the token has. In the *label* it is essential: a reciter who stops drops the
final vowel, and without a token saying why, the model sees that word
sometimes with its vowel and sometimes without, with nothing to explain the
difference -- so it learns the vowel is optional everywhere and can no longer
tell anyone they dropped one.

In the *verdict* it must not appear at all. Stopping for breath in the middle
of an ayah is not a wrong word, a wrong ayah, or a wrong diacritic -- it is
not an error this checks for -- and flagging it is a false alarm on correct
recitation, which is the thing that must be rare. It is also unreliable in
the one place it is most tempting to use: every training clip ends at a stop,
so a stop at the end of a recording says only that the audio ended.

So the token decides which form of a word the reciter is held to -- the one
they stopped on, and the one they began from after it -- and is itself never
judged. The forms come from the phonemiser (see forms.py), not from rules here.
"""


def fold(tokens: Sequence[str]) -> List[str]:
    """One token per sound, with rule-produced variants folded to the letter."""
    out: List[str] = []
    i = 0
    tokens = list(tokens)
    while i < len(tokens):
        pair = (tokens[i], tokens[i + 1] if i + 1 < len(tokens) else None)
        if pair in SAME_SOUND:
            out.append(SAME_SOUND[pair])
            i += 2
            continue
        token = tokens[i]
        if token not in STRICT:
            mapped = ALLOPHONES.get(token, token)
            if mapped is None:
                i += 1
                continue
            token = mapped
        out.append(token)
        i += 1
    return out


def skeleton(tokens: Sequence[str]) -> List[str]:
    """The consonants, in order. What makes the word this word."""
    return [t for t in fold(tokens) if t not in VOWELS]


def shorten(tokens: Sequence[str]) -> List[str]:
    """Folded, with every vowel reduced to its short form."""
    return [LENGTH.get(t, t) for t in fold(tokens)]


JOIN, START, STOP = "join", "start", "stop"
STATES = [(i, o) for i in (JOIN, START) for o in (JOIN, STOP)]


def forms_of(word: Dict[str, object]) -> Dict[Tuple[str, str], List[str]]:
    """The word's four forms as token lists; see ``forms.word_forms``.

    A word that comes with only its phonemes is taken to sound the same in
    every position.
    """
    given = word.get("forms") or {}
    return {s: str(given.get(s, word["phonemes"])).split() for s in STATES}


# ---------------------------------------------------------------- alignment

INSERT, DELETE = 1.0, 1.0
SILENT = 0.3
"""Qalqalah coming or going. It is never judged, so it should not steer."""

STRAY_STOP = 6.0
"""A stop heard inside a word rather than after one. Dearer than any ending
a reciter could wrongly sound before it, or ``ahadun |`` would be read as the
joined form with a stop floating after it instead of as a bad stop."""

RUN, RUN_EACH = 1.5, 0.4
"""A passage the reference does not have: a basmala, a phrase said again.

Charged once and then little per sound. At full price for every sound it is
cheaper to pass the passage off as badly said versions of the words around
it, and one basmala marks every word of the surah wrong.
"""

SKIP, SKIP_WORD, SKIP_EACH = 0.5, 0.2, 0.3
"""Words not read at all, for the same reason: a reciter who jumps an ayah
should find that ayah missing and the next one untouched. SKIP is charged once
for the whole jump, because the text repeats itself: where two ayat share a
phrase, one jump is likelier than two either side of it."""

UNREAD = 0.25
"""Per phoneme of the reference left over when the recording ends."""


def _distance(want: str, got: str) -> float:
    if want == got:
        return 0.0
    if PAUSE in (want, got):
        return float("inf")
    a, b = ALLOPHONES.get(want, want), ALLOPHONES.get(got, got)
    if a == b:
        return 0.1
    if a is None or b is None:
        return DELETE + INSERT
    if (a in VOWELS) != (b in VOWELS):
        return DELETE + INSERT
    if a in VOWELS:
        return 0.3 if LENGTH.get(a, a) == LENGTH.get(b, b) else 0.7
    return 1.4


def _align(forms: Sequence[Dict[Tuple[str, str], List[str]]],
           got: Sequence[str]) -> List[Tuple[Tuple[str, str], List[int]]]:
    """``(state, heard positions)`` for each word reached.

    One shortest path through the whole recitation, choosing for every word
    which of its forms was said along with where. The choice is not free: a
    word can only be in its stopped form if a stop was heard there, and only
    a stopped word is followed by one begun from rest. So the stop decides
    which form each side of it is held to, and nothing else does.

    The recording may begin or end mid-passage (live mode reads it through a
    window), so the first word may be in either state, and the end of the
    audio may stand in for a stop.
    """
    n = len(got)
    same = lambda a, b: a == b or abs(a - b) < 1e-6
    paid = np.array([0.0] + [STRAY_STOP if t == PAUSE else
                             SILENT if t == "Q" else INSERT for t in got])
    paid = np.cumsum(paid)
    # Before the first word nothing is due yet, so a stop there is no fault.
    opening = np.arange(n + 1) * RUN_EACH
    between = np.cumsum([0.0] + [STRAY_STOP if t == PAUSE else RUN_EACH
                                 for t in got])
    against: Dict[str, np.ndarray] = {}

    def extend(row):
        """Let sounds the reference does not have be heard at this point."""
        return np.minimum.accumulate(row - paid) + paid

    def enter(row, run):
        """Arrive at a word, having perhaps said something else on the way."""
        return np.minimum(
            extend(row), np.minimum.accumulate(row + RUN - run) + run)

    def step(row, token):
        if token not in against:
            against[token] = np.array([_distance(token, t) for t in got])
        out = np.full(n + 1, np.inf)
        if token == PAUSE:
            out[n] = row[n]                       # the end of the audio
        else:
            out = row + (SILENT if token == "Q" else DELETE)
        out[1:] = np.minimum(out[1:], row[:-1] + against[token])
        return extend(out)

    origin = np.full(n + 1, np.inf)
    origin[0] = 0.0
    entry = {JOIN: origin, START: origin}
    jumped = {JOIN: np.full(n + 1, np.inf), START: np.full(n + 1, np.inf)}
    tables, ends = [], []
    left = [len(f[JOIN, JOIN]) for f in forms]
    unread = sum(left)
    for word, size in zip(forms, left):
        table = {}
        run = between if tables else opening
        for state in STATES:
            tokens = word[state] + ([PAUSE] if state[1] == STOP else [])
            rows = [enter(entry[state[0]], run)]
            for token in tokens:
                rows.append(step(rows[-1], token))
            table[state] = (tokens, rows)
        skip = SKIP_WORD + SKIP_EACH * size
        tables.append((table, entry, run, jumped))
        # Skipping a word leaves the reciter as they were: from rest, or not.
        jumped = {e: np.minimum(entry[e] + SKIP, jumped[e]) + skip
                  for e in (JOIN, START)}
        entry = {
            nxt: np.minimum(np.minimum(table[JOIN, o][1][-1],
                                       table[START, o][1][-1]), jumped[nxt])
            for nxt, o in ((JOIN, JOIN), (START, STOP))}
        unread -= size
        ends.append(min(entry[JOIN][n], entry[START][n]) + UNREAD * unread)

    # Walk back. Where costs tie, a sound between two words goes to the later
    # one: it was said on the way into it.
    k, j = int(np.argmin(ends)), n
    out: List[Tuple[Tuple[str, str], List[int]]] = []
    exits, jumping = (JOIN, STOP), False
    leaves = [t[3] for t in tables[1:]] + [jumped]
    while k >= 0:
        table, entry, run, already = tables[k]
        state = min((s for s in STATES if s[1] in exits),
                    key=lambda s: table[s][1][-1][j])
        passed = min((JOIN if o == JOIN else START for o in exits),
                     key=lambda e: leaves[k][e][j])
        if jumping or leaves[k][passed][j] < table[state][1][-1][j]:
            out.append(((passed, JOIN), []))
            exits = (JOIN,) if passed == JOIN else (STOP,)
            jumping = bool(already[passed][j] < entry[passed][j] + SKIP)
            k -= 1
            continue
        tokens, rows = table[state]
        r, where = len(tokens), []
        while r:
            here = rows[r][j]
            token = tokens[r - 1]
            if j and same(here, rows[r - 1][j - 1] + against[token][j - 1]):
                where.append(j - 1)
                r, j = r - 1, j - 1
            elif j and same(here, rows[r][j - 1] + paid[j] - paid[j - 1]):
                where.append(j - 1)
                j -= 1
            else:
                r -= 1
        # Then back over whatever was said before the word itself.
        came = entry[state[0]][:j + 1]
        began = int(np.argmin(np.minimum(
            came + paid[j] - paid[:j + 1],
            came + np.where(np.arange(j + 1) < j, RUN, 0.0)
            + run[j] - run[:j + 1]) + np.arange(j + 1) * 1e-7))
        where.extend(range(j - 1, began - 1, -1))
        j = began
        out.append((state, where[::-1]))
        exits = (JOIN,) if state[0] == JOIN else (STOP,)
        k -= 1
    return out[::-1]


# ----------------------------------------------------------------- verdict

IMALA = "ɛ:"


def _imala(expected: Sequence[str], said: Sequence[str]) -> Optional[str]:
    """What to say if the only fault is ``ɛ:`` read as ``a:``, or the reverse.

    Its own case because the two are near neighbours: a reader and a model can
    both be unsure which it was, so it is raised as something to check.
    """
    plain = lambda ts: [LENGTH[t] if t in ("a:", IMALA) else t for t in ts]
    want, got = fold(expected), fold(said)
    if want == got or plain(want) != plain(got):
        return None
    for a, b in zip(want, got):
        if a != b and IMALA in (a, b):
            return (f"check your {IMALA} here: it sounded like {b}"
                    if a == IMALA else f"sounded like {IMALA}, not {a}")
    return None


def _wrong_vowels(expected: Sequence[str], said: Sequence[str]) -> List[str]:
    """``i instead of a`` for each vowel of the wrong quality."""
    want, got = shorten(expected), shorten(said)
    if len(want) != len(got):
        return []
    return [f"{b} instead of {a}" for a, b in zip(want, got)
            if a != b and a in VOWELS and b in VOWELS]


def word_verdict(forms: Dict[Tuple[str, str], Sequence[str]],
                 state: Tuple[str, str],
                 heard: Sequence[str]) -> Tuple[str, str]:
    """``(outcome, detail)`` for one word, held to the form it was due.

    If it is not that form but is one of the others, the word is right and
    the joining is not: a stop with the ending still sounded, say. Which
    ending that is never has to be known here.
    """
    said = [t for t in heard if t != PAUSE]
    expected = forms[state]
    if fold(expected) == fold(said):
        return "ok", ""

    tilted = _imala(expected, said)
    if tilted:
        return "minor", tilted

    # Nearest first, so the fault named is the one side that is wrong.
    others = sorted((s for s in STATES if s != state),
                    key=lambda s: (s[0] != state[0]) + (s[1] != state[1]))
    for same in (fold, shorten):
        if same is shorten and shorten(expected) == shorten(said):
            return "minor", "held a different length"
        for other in others:
            if said and same(forms[other]) == same(said):
                if other[1] != state[1]:
                    return "minor", (
                        "stopped here without dropping the ending"
                        if state[1] == STOP else
                        "read with its stopping form, but no stop was heard")
                return "minor", (
                    "started here with its joined form"
                    if state[0] == START else
                    "read with its starting form, but no stop came before it")

    want_bones, got_bones = skeleton(expected), skeleton(said)
    if want_bones != got_bones:
        lost = [t for t in want_bones if t not in got_bones]
        added = [t for t in got_bones if t not in want_bones]
        if added and not lost:
            return "wrong", f"added {' '.join(added)}"
        if lost and not added:
            return "wrong", f"missing {' '.join(lost)}"
        return "wrong", "a different word"
    vowels = _wrong_vowels(expected, said)
    if vowels:
        return "wrong", f"wrong vowel: {', '.join(vowels)}"
    return "minor", "a vowel was left out or added"


def judge_words(words: Sequence[Dict[str, object]], heard: str,
                times: Optional[Sequence[float]] = None
                ) -> List[Dict[str, object]]:
    """Attribute the heard phonemes to the reference words, then judge each.

    The alignment is done once over the whole clip, because a word's own
    boundaries are not audible -- the reciter does not pause between words --
    and aligning each separately would let one insertion shift every
    following word.
    """
    got = heard.split()
    forms = [forms_of(w) for w in words]

    # Live mode passes everything still to come, which can be a whole surah
    # against a few seconds of audio. Words that far off were not reached.
    reach, size = 0, 0
    while reach < len(forms) and size <= 3 * len(got) + 60:
        size += len(forms[reach][JOIN, JOIN])
        reach += 1
    placed = _align(forms[:reach], got) if got and forms else []

    out = []
    for n, word in enumerate(words):
        state, where = placed[n] if n < len(placed) else ((JOIN, JOIN), [])
        heard_here = [got[i] for i in where]
        outcome, detail = word_verdict(forms[n], state, heard_here)
        entry = {"text": word["text"], "ref": word.get("ref"),
                 "verdict": outcome, "detail": detail,
                 "expected": " ".join(forms[n][state]),
                 "heard": " ".join(heard_here), "sounds": list(where)}
        if times and where:
            first = min(where)
            last = max(where)
            if first < len(times):
                # A little either side: a phoneme cut exactly at its onset is
                # hard to recognise played back on its own.
                entry["start"] = round(max(0.0, times[first] - 0.15), 3)
                entry["end"] = round((times[last] if last < len(times)
                                      else times[-1]) + 0.35, 3)
        out.append(entry)
    return out


def summarise(judged: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Counts, and a sentence a person can act on."""
    wrong = [w for w in judged if w["verdict"] == "wrong"]
    madd = [w for w in judged if w["verdict"] == "minor"]
    if not wrong and not madd:
        line = "Every word matched."
    elif not wrong:
        line = (f"All {len(judged)} words were the right words. "
                f"{len(madd)} to check (ɛ:, length or tanween).")
    else:
        names = ", ".join(str(w["text"]) for w in wrong[:3])
        line = f"{len(wrong)} word(s) differ: {names}"
        if len(wrong) > 3:
            line += f" and {len(wrong) - 3} more"
    return {"words": len(judged), "wrong": len(wrong), "madd": len(madd),
            "line": line}
