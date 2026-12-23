"""Go from one passage into another, so the next word cannot be remembered.

A model that has heard the Qur'an many times knows what follows, and writes
that rather than what is said. Here the beginning of one clip goes on into the
end of another by the same reciter, so what follows is new, and only listening
can tell.

    one    ... m i n  [b] a ʕ d i ...
    other  ... m i n  [b] a y n i ...
    made   ... m i n  [b] a y n i ...

The join is made only where nothing can be heard of it:

* inside a consonant for which the mouth closes, where the voice stops of
  itself for some hundredths of a second;
* where both recordings really are quiet there, which is measured;
* where the two sounds before and the one closing are the same in both, so
  that the mouth is coming from, and going to, the same place, and a rule that
  depends on the neighbours still holds.

No sound is replaced and none is cut into: each was said whole by the reciter.
Made as clips are loaded and never written down.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

RATE = 16000

CLOSED = {"t", "k", "q", "tˤ", "tt", "kk", "qq", "tˤtˤ"}
"""Sounds that begin with the mouth shut and no voice. ``b`` and ``d`` close it
too, but hum meanwhile: 11 dB under the speech, where these are 17."""

WINDOW = 0.016
"""Seconds that must be quiet: the crossfade happens inside them."""

QUIET_DB = 14.0
"""How far under the clip's speech the join must be, in both recordings. The
quietest hundredth of a clip is about 16 under: the room still sounds."""

SAME = 0.03
"""Seconds by which the two may differ in how long before the sound they cut."""

LEAST = 4
"""Sounds each piece keeps, so that none is a scrap."""


class Join(NamedTuple):
    clip: int
    i: int                   # the closing sound, first of the later piece
    after: tuple             # the sounds that follow it


def joinable(tokens: Sequence[str], i: int) -> bool:
    return (LEAST <= i <= len(tokens) - LEAST and tokens[i] in CLOSED
            and "|" not in tokens[i - 2:i + 1]
            and "Q" not in tokens[i - 2:i + 1])


class Index:
    """Where each reciter closes on each sound after each two others."""

    def __init__(self, clips: Sequence[Tuple[str, Sequence[str]]],
                 most: int = 60, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.at: Dict[tuple, List[Join]] = defaultdict(list)
        seen: Dict[tuple, int] = defaultdict(int)
        for n, (reciter, tokens) in enumerate(clips):
            for i in range(2, len(tokens)):
                if not joinable(tokens, i):
                    continue
                key = (reciter, *tokens[i - 2:i + 1])
                seen[key] += 1
                here = Join(n, i, tuple(tokens[i + 1:i + 1 + LEAST]))
                if len(self.at[key]) < most:
                    self.at[key].append(here)
                elif rng.random() < most / seen[key]:
                    self.at[key][rng.randrange(most)] = here

    def options(self, reciter: str, tokens: Sequence[str], n: int
                ) -> List[Tuple[int, Join]]:
        """``(where in this clip, where to go on)``. What follows must
        differ, or nothing would be new."""
        return [(i, p) for i in range(2, len(tokens)) if joinable(tokens, i)
                for p in self.at.get((reciter, *tokens[i - 2:i + 1]), ())
                if p.clip != n
                and p.after != tuple(tokens[i + 1:i + 1 + LEAST])]


def speech_level(wave: np.ndarray) -> float:
    """How loud the reciting is, leaving out its silences."""
    n = int(0.02 * RATE)
    rows = wave[:wave.size // n * n].reshape(-1, n)
    return float(np.percentile(np.sqrt((rows ** 2).mean(1)), 80)) + 1e-9


def closure(wave: np.ndarray, times: Sequence[float], i: int
            ) -> Optional[int]:
    """The middle of the quiet before sound ``i`` is heard, or None.

    Not after: the mouth may have opened by then, and the sound be lost.
    """
    n = int(WINDOW * RATE)
    a = int(times[i - 1] * RATE)
    b = min(int(times[i] * RATE), wave.size)
    if b - a < 2 * n or a < 0:
        return None
    power = np.convolve(wave[a:b].astype(np.float64) ** 2, np.ones(n) / n,
                        "valid")
    k = int(power.argmin())
    if 10 * np.log10(power[k] / speech_level(wave) ** 2 + 1e-12) > -QUIET_DB:
        return None
    return a + k + n // 2


def meet(one: np.ndarray, times: Sequence[float], i: int, other: np.ndarray,
         other_times: Sequence[float], j: int) -> Optional[Tuple[int, int]]:
    """Where to leave ``one`` and where to enter ``other``, or None.

    Both at the same moment of the sound, or some of it is said twice or not
    at all.
    """
    a, b = closure(one, times, i), closure(other, other_times, j)
    if a is None or b is None:
        return None
    apart = (times[i] - a / RATE) - (other_times[j] - b / RATE)
    return (a, b) if abs(apart) <= SAME else None


def go_on(one: np.ndarray, at: int, other: np.ndarray, start: int
          ) -> Tuple[np.ndarray, float]:
    """``one`` up to ``at``, then ``other`` from ``start``, equally loud.

    Also the seconds by which times in ``other`` have moved.
    """
    half = int(WINDOW * RATE) // 2
    gain = np.float32(np.clip(speech_level(one) / speech_level(other),
                              0.3, 3.0))
    up = np.linspace(0, 1, 2 * half, dtype=np.float32)
    left, right = one[:at + half], other[start - half:] * gain
    middle = left[-2 * half:] * (1 - up) + right[:2 * half] * up
    return (np.concatenate([left[:-2 * half], middle, right[2 * half:]]
                           ).astype(np.float32), (at - start) / RATE)
