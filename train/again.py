"""Going back is no mistake: of a passage said twice, only the last counts.

Someone reciting from memory stops, goes back a few words and reads on, or
says a word again to put it right. ``judge_words`` walks through the passage
once and would have to take the first reading, or the second, for badly said
words around it. So what was said before going back is left out first, here,
by a walk that may also step back to the beginning of an earlier word.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from verdict import (DELETE, INSERT, JOIN, PAUSE, SILENT, _distance, forms_of)

BACK, REST = 3.0, 1.5
"""The price of going back to a word, and after a pause. As much as three
sounds that do not belong: less, and a word badly said is one begun again."""

AHEAD = 5.0
"""The price of leaving words out, so that a skipped ayah stays one."""

BEFORE = 0.4
"""Of a sound before the first word: a basmala, say."""


def last_reading(words: Sequence[Dict[str, object]], heard: Sequence[str]
                 ) -> List[int]:
    """Which of the sounds ``heard`` to judge: all, but for those of words
    that were gone back to."""
    n = len(heard)
    sounds: List[str] = []
    starts: List[int] = []
    for word in words:
        if len(sounds) > 3 * n + 60:
            break
        starts.append(len(sounds))
        sounds += [t for t in forms_of(word)[JOIN, JOIN] if t != PAUSE]
    if not sounds or n < 2:
        return list(range(n))
    size = len(sounds) + 1
    places = np.arange(size)
    first = np.zeros(size, bool)
    first[starts] = True
    out = np.concatenate([[0.0], np.cumsum(
        [SILENT if t == "Q" else DELETE for t in sounds])])
    against = {t: np.array([_distance(want, t) for want in sounds])
               for t in set(heard) if t != PAUSE}

    def lowest(row, late=False):
        """The least so far, and where it was; from the right if ``late``."""
        if late:
            row = row[::-1]
        least = np.minimum.accumulate(row)
        where = np.maximum.accumulate(np.where(row == least, places, 0))
        return ((least[::-1], size - 1 - where[::-1]) if late
                else (least, where))

    def leave_out(row, came):
        least, where = lowest(row - out)
        return least + out, came[where]

    cost = np.full(size, np.inf)
    cost[0] = 0.0
    moved, consumed = [], []
    for i, token in enumerate(heard):
        # From here on to a later sound, or back to where a word begins.
        row, came = leave_out(cost, places)
        back = REST if i and heard[i - 1] == PAUSE else BACK
        behind, whence = lowest(row, late=True)
        on, since = lowest(row)
        for least, where, price in ((behind, whence, back), (on, since, AHEAD)):
            better = first & (least + price < row - 1e-9)
            came = np.where(better, came[where], came)
            row = np.where(better, least + price, row)
        row, came = leave_out(row, came)
        moved.append(came)
        extra = np.full(size, SILENT if token in (PAUSE, "Q") else INSERT)
        extra[0] = min(extra[0], BEFORE)
        stay = row + extra
        step = np.full(size, np.inf)
        if token != PAUSE:
            step[1:] = row[:-1] + against[token]
        consumed.append(step <= stay)
        cost = np.minimum(step, stay)

    at = int(np.argmin(cost))
    path = []                              # from, to, and the sound's place
    for i in range(n - 1, -1, -1):
        said = bool(consumed[i][at])
        to = at - said
        at = int(moved[i][to])
        path.append((i, at, to, to if said else to - 0.5))
    kept: List[tuple] = []
    for i, was, to, place in reversed(path):
        if to < was:
            begin = max(s for s in starts if s <= to)
            while kept and kept[-1][1] >= begin:
                kept.pop()
            if heard[i] == PAUSE:          # the rest before going back
                continue
        kept.append((i, place))
    return [i for i, _ in kept]
