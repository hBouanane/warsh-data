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

import difflib
from typing import Dict, List, Optional, Sequence, Tuple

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
"""The stop, which is reported to nobody.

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

So the token exists so that *vowels* can be judged, and is itself never
judged. ALLOPHONES folds it away for both sides of the comparison.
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


NASALS = {"n", "m"}


SHORT_VOWELS = {"a", "i", "u"}


def _drop_restart_hamza(expected: Sequence[str],
                        heard: Sequence[str]) -> List[str]:
    """Take off the hamza a word gains by being started after a stop.

    Hamzat wasl is elided when the reciter reads on and sounded when they
    begin from it. The reference carries the continuous form -- the previous
    word ends in the wasl vowel and this one starts at its consonant -- so a
    reciter who stops and begins again says one sound the reference does not
    carry, correctly. Reported as written it is "added ʔ", a false alarm on
    the most ordinary thing anyone does: stopping at the end of an ayah and
    starting the next.

    Only where the word does not already begin with a hamza of its own,
    which is a letter and has to keep being judged.
    """
    tokens = list(heard)
    if len(tokens) < 2 or tokens[0] not in ("ʔ", "ʔ̞"):
        return tokens
    if tokens[1] not in SHORT_VOWELS:
        return tokens
    want = fold(expected)
    if want and want[0] == "ʔ":
        return tokens
    return tokens[2:]


def _only_final_nasal(want: Sequence[str], got: Sequence[str]) -> bool:
    """Whether the sole difference is a nasal at the end of the word.

    That is tanween, and tanween drops at a stop: a reciter who pauses on
    a word says it without the final n, correctly. The same n in the middle
    of a word is a letter and is not covered here.
    """
    if list(want[:-1]) != list(got) or not want:
        return False
    return want[-1] in NASALS


def _stops_after(heard: Sequence[str]) -> bool:
    """Whether the stop falls at the *end* of this word.

    Position is the whole question. A stop before a word says nothing about
    that word -- the reciter paused and then said it, which is not an error
    of any kind -- while a stop after it decides whether its ending should
    have been dropped. Asking only whether a stop appears anywhere read a
    leading one as a trailing one: it reported "stopped here without dropping
    the ending" on the word *after* the pause, whose ending had not been
    reached, and passed the word actually stopped on as correct. One false
    alarm and one miss from the same line.
    """
    tokens = list(heard)
    return bool(tokens) and tokens[-1] == PAUSE


def _pausal(expected: Sequence[str], heard: Sequence[str]) -> bool:
    """Whether the word is the expected one said in its pausal form.

    A stop drops the final short vowel, so the word read at a waqf is one
    token shorter than the same word read on. That is correct Arabic, not a
    missing vowel, and it is only correct where a stop was actually heard --
    which is the one thing the stop token is good for.
    """
    if not _stops_after(heard):
        return False
    want, got = fold(expected), fold(heard)
    if not want or want[-1] not in VOWELS:
        return False
    # More than one token can go. "ahadun" read into the next ayah carries
    # the tanween and then the wasl vowel that joins it -- u n i -- and a
    # reciter who stops says "ahad" for all three. Comparing against one
    # dropped vowel only, the word came back wrong for being read correctly.
    # Every intermediate form counts, not just the shortest: how much goes
    # depends on where the reader stopped.
    trimmed = list(want)
    while trimmed and trimmed[-1] in SHORT_VOWELS:
        trimmed = trimmed[:-1]
        if got == trimmed:
            return True
    return False


def _stopped_on_a_vowel(expected: Sequence[str], heard: Sequence[str]) -> bool:
    """Whether the reciter stopped here with the word's ending still sounded.

    A stop takes the pausal form. Stopping on a sounded vowel is the one thing
    about a stop that is worth reporting, and it is the opposite of _pausal:
    there the vowel is gone and a stop was heard, which is right; here the
    vowel is there and a stop was heard, which is not.

    It only fires where the reference carries on -- a word mid-phrase, whose
    continuous form ends in a short vowel. The last word of a recitation is
    already in its pausal form, so it cannot match.
    """
    if not _stops_after(heard):
        return False
    want, got = fold(expected), fold(heard)
    return bool(want) and want[-1] in VOWELS and got == want


def word_verdict(expected: Sequence[str],
                 heard: Sequence[str],
                 after_stop: bool = False) -> Tuple[str, str]:
    """``(outcome, detail)`` for one word.

    ``after_stop`` says the reciter began this word from silence, which
    changes what counts as correct at its start.
    """
    if after_stop:
        heard = _drop_restart_hamza(expected, heard)
    want_bones, got_bones = skeleton(expected), skeleton(heard)
    if want_bones != got_bones:
        if _only_final_nasal(want_bones, got_bones):
            # The detail always claimed this was correct at a stop without
            # being able to see one. Now it can: with a stop heard there is
            # nothing to report, and without one the reader dropped an
            # ending mid-flow, which is worth saying.
            if _stops_after(heard):
                return "ok", ""
            return "minor", "tanween dropped with no stop heard"
        if _only_final_nasal(got_bones, want_bones):
            return "minor", "tanween sounded -- correct when continuing"
        lost = [t for t in want_bones if t not in got_bones]
        added = [t for t in got_bones if t not in want_bones]
        if added and not lost:
            return "wrong", f"added {' '.join(added)}"
        if lost and not added:
            return "wrong", f"missing {' '.join(lost)}"
        return "wrong", "a different word"

    if _pausal(expected, heard):
        return "ok", ""
    if _stopped_on_a_vowel(expected, heard):
        return "minor", "stopped here without dropping the ending"
    if shorten(expected) == shorten(heard):
        if fold(expected) == fold(heard):
            return "ok", ""
        return "minor", "held a different length"
    return "minor", "the madd differs"


def judge_words(words: Sequence[Dict[str, str]], heard: str,
                times: Optional[Sequence[float]] = None
                ) -> List[Dict[str, object]]:
    """Attribute the heard phonemes to the reference words, then judge each.

    The alignment is done once over the whole clip, because a word's own
    boundaries are not audible -- the reciter does not pause between words --
    and aligning each separately would let one insertion shift every
    following word.
    """
    spans, pos = [], 0
    for word in words:
        n = len(word["phonemes"].split())
        spans.append((pos, pos + n))
        pos += n

    want = " ".join(w["phonemes"] for w in words).split()
    got = heard.split()

    # expected position -> the heard tokens aligned to it
    # Indices rather than tokens, so each word can also be given the span of
    # audio it was heard in -- a flagged word the reciter cannot replay is
    # one they have to take on trust.
    mapped: List[List[int]] = [[] for _ in want]
    trailing: List[int] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=want, b=got, autojunk=False).get_opcodes():
        if tag in ("equal", "replace"):
            for k, idx in enumerate(range(i1, i2)):
                lo = j1 + k
                if lo < j2:
                    mapped[idx].append(lo)
            for extra in range(j1 + (i2 - i1), j2):
                if i2 - 1 < len(mapped):
                    mapped[i2 - 1].append(extra)
        elif tag == "insert":
            # A stop goes to the word it follows, every other inserted sound
            # to the word it precedes. An added phoneme belongs where it was
            # said, but a stop is a boundary: it marks the end of the word
            # just finished, and attaching it forward both invents an error
            # on the next word and hides the real one on the last.
            for idx in range(j1, j2):
                if got[idx] == PAUSE and i1 > 0:
                    mapped[i1 - 1].append(idx)
                elif i1 < len(mapped):
                    mapped[i1].insert(0, idx)
                else:
                    trailing.append(idx)
    if trailing and mapped:
        mapped[-1] += trailing

    # One list of heard positions per word, before any of it is judged, so a
    # stop can be allowed to end its word.
    places = [[i for group in mapped[lo:hi] for i in group]
              for lo, hi in spans]

    # A stop is only ever the last thing in a word. Two ways it lands wrong:
    # the aligner can leave it at the head of the following word (a stop plus
    # a restart hamza reads as a replacement, not an insertion, so it goes
    # forward with the rest), or it can keep tokens after it that were said
    # once the silence was over. Both lose the pausal reading -- the word
    # comes back "a different word" for having been recited correctly.
    #
    # Settled rather than swept once, because moving a stop back can leave
    # the word that received it with tokens after a stop, which then have to
    # move forward in their turn.
    def _is_stop(i: int) -> bool:
        return i < len(got) and got[i] == PAUSE

    for _ in range(len(places) + 1):
        moved = False
        for n in range(len(places)):
            # A stop at the head belongs to the word just finished.
            while n and places[n] and _is_stop(places[n][0]):
                places[n - 1].append(places[n].pop(0))
                moved = True
            # Anything after a stop was said after the silence.
            here = places[n]
            stop = max((k for k, i in enumerate(here) if _is_stop(i)),
                       default=None)
            if n + 1 < len(places) and stop is not None and stop < len(here) - 1:
                places[n + 1] = here[stop + 1:] + places[n + 1]
                places[n] = here[:stop + 1]
                moved = True
        if not moved:
            break

    out = []
    for n, (word, (lo, hi)) in enumerate(zip(words, spans)):
        expected = word["phonemes"].split()
        where = places[n]
        heard_here = [got[i] for i in where if i < len(got)]
        began_after_stop = bool(
            n and places[n - 1]
            and got[places[n - 1][-1]] == PAUSE
            and places[n - 1][-1] < len(got))
        outcome, detail = word_verdict(expected, heard_here, began_after_stop)
        entry = {"text": word["text"], "ref": word.get("ref"),
                 "verdict": outcome, "detail": detail,
                 "expected": " ".join(expected),
                 "heard": " ".join(heard_here)}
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
                f"{len(madd)} differ on length or tanween only.")
    else:
        names = ", ".join(str(w["text"]) for w in wrong[:3])
        line = f"{len(wrong)} word(s) differ: {names}"
        if len(wrong) > 3:
            line += f" and {len(wrong) - 3} more"
    return {"words": len(judged), "wrong": len(wrong), "madd": len(madd),
            "line": line}
