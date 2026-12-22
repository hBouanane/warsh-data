"""Put a sound where the Qur'an never has it, with a label that says so.

Half of every ``ð`` in the corpus stands in one of eighteen surroundings; a
quarter of them in ``alladhina`` alone. ``d`` needs a hundred and seventy-four
to reach half. So a model can write ``ð`` from the sounds around it without
listening to it, and does: a reciter who says ``alladina`` is corrected. The
same goes for ``ɛ:``, which the text has only in certain words.

No amount of correct recitation can teach otherwise, because in it the
surroundings always are right. So a piece of one clip is replaced by the same
piece of another where the middle sound differs:

    host    ... ll a [ð] i: n a ...
    donor   ... m  a [d] i: n a ...      the same reciter
    made    ... ll a [d] i: n a ...      labelled  d

The piece runs from inside the sound before to inside the sound after, and
both of those are the same sounds in the two clips. The joins therefore fall
within a held vowel or consonant and not at the change between two, which is
where a splice is heard. Every sound in the result was really said by that
reciter; only the order is new.

Made as clips are loaded and never written down.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

RATE = 16000

PAIRS = [("ð", "d"), ("θ", "t"), ("ɛ:", "a:"), ("q", "k"), ("s", "sˤ"),
         ("dˤ", "d"), ("tˤ", "t"), ("ħ", "h"), ("ðˤ", "ð"), ("θ", "s"),
         ("ð", "z"), ("a", "i"), ("a", "u"), ("i", "u")]
"""What a reciter confuses, both ways round."""

WEIGHT = {"ð": 6.0, "ɛ:": 6.0, "θ": 4.0, "ðˤ": 3.0}
"""How much sooner to change a sound that is tied to its surroundings."""

VOWELS = {"a", "i", "u", "a:", "i:", "u:", "aˤ:", "ɛ:"}

INSTEAD: Dict[str, List[str]] = defaultdict(list)
for _a, _b in PAIRS:
    INSTEAD[_a].append(_b)
    INSTEAD[_b].append(_a)

FADE = 0.008
SEEK = 0.006
"""Seconds: how long the crossfade is, and how far a join may move to fall
where the two waves are in step."""


class Place(NamedTuple):
    clip: int
    i: int                   # which token of the clip


def swappable(tokens: Sequence[str], i: int) -> bool:
    """Has a sound either side to join inside, and a vowel beside it.

    A consonant must have its vowel after it: at a sukun some letters are
    released and others not, and changing one would change that too.
    """
    if not 0 < i < len(tokens) - 1 or tokens[i] not in INSTEAD:
        return False
    before, after = tokens[i - 1], tokens[i + 1]
    if "|" in (before, after) or "Q" in (before, after):
        return False
    return tokens[i] in VOWELS or after in VOWELS


class Donors:
    """Where each reciter says each sound between each two others."""

    def __init__(self, clips: Sequence[Tuple[str, Sequence[str]]],
                 most: int = 40, seed: int = 0) -> None:
        """``clips`` is ``(reciter, tokens)`` for each clip with timings."""
        rng = random.Random(seed)
        self.at: Dict[tuple, List[Place]] = defaultdict(list)
        seen: Dict[tuple, int] = defaultdict(int)
        for n, (reciter, tokens) in enumerate(clips):
            for i in range(len(tokens)):
                if not swappable(tokens, i):
                    continue
                key = (reciter, *tokens[i - 1:i + 2])
                seen[key] += 1
                if len(self.at[key]) < most:
                    self.at[key].append(Place(n, i))
                elif rng.random() < most / seen[key]:
                    self.at[key][rng.randrange(most)] = Place(n, i)

    def options(self, reciter: str, tokens: Sequence[str], i: int
                ) -> List[Tuple[str, List[Place]]]:
        if not swappable(tokens, i):
            return []
        found = []
        for other in INSTEAD[tokens[i]]:
            places = self.at.get((reciter, tokens[i - 1], other,
                                  tokens[i + 1]))
            if places:
                found.append((other, places))
        return found

    def choose(self, reciter: str, tokens: Sequence[str], rng: random.Random,
               most: int = 2) -> List[Tuple[int, str, Place]]:
        """Up to ``most`` changes, far enough apart not to touch."""
        open_ = [(i, self.options(reciter, tokens, i))
                 for i in range(1, len(tokens) - 1)]
        open_ = [(i, o) for i, o in open_ if o]
        out: List[Tuple[int, str, Place]] = []
        while open_ and len(out) < most:
            weights = [max(WEIGHT.get(tokens[i], 1.0),
                           max(WEIGHT.get(x, 1.0) for x, _ in o))
                       for i, o in open_]
            i, o = rng.choices(open_, weights)[0]
            other, places = rng.choices(
                o, [WEIGHT.get(x, 1.0) for x, _ in o])[0]
            out.append((i, other, rng.choice(places)))
            open_ = [(k, x) for k, x in open_ if abs(k - i) > 3]
        return sorted(out)


def _in_step(left: np.ndarray, right: np.ndarray, a: int, b: int) -> int:
    """How far to move ``b`` in ``right`` so the waves continue each other."""
    half, seek = int(0.010 * RATE), int(SEEK * RATE)
    if (a - half < 0 or a + half > left.size
            or b - half - seek < 0 or b + half + seek > right.size):
        return 0
    want = left[a - half:a + half]
    best, move = -np.inf, 0
    for d in range(-seek, seek + 1):
        have = right[b + d - half:b + d + half]
        score = float(want @ have) / (float(np.linalg.norm(have)) + 1e-6)
        if score > best:
            best, move = score, d
    return move


def _join(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """``left`` then ``right``, each carrying half a fade past the join."""
    n = min(2 * int(FADE * RATE / 2), left.size, right.size)
    if n < 2:
        return np.concatenate([left, right])
    up = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    middle = left[-n:] * (1 - up) + right[:n] * up
    return np.concatenate([left[:-n], middle.astype(left.dtype), right[n:]])


def splice(host: np.ndarray, start: int, end: int, donor: np.ndarray,
           d_start: int, d_end: int) -> Optional[np.ndarray]:
    """``host`` with samples ``start:end`` replaced by ``donor[d_start:d_end]``."""
    pad = int(FADE * RATE / 2)
    d_start += _in_step(host, donor, start, d_start)
    end += _in_step(donor, host, d_end, end)
    if (d_end - d_start < 4 * pad or end - start < 4 * pad or start < pad
            or end + pad > host.size or d_start < pad
            or d_end + pad > donor.size):
        return None
    piece = donor[d_start - pad:d_end + pad]
    # As loud as what it joins, judged at the two ends it shares.
    near = int(0.02 * RATE)
    level = lambda x, a, b: float(np.sqrt(np.mean(np.concatenate(
        [x[max(0, a - near):a + near], x[max(0, b - near):b + near]]) ** 2)))
    gain = level(host, start, end) / max(level(donor, d_start, d_end), 1e-5)
    piece = piece * np.float32(np.clip(gain, 0.4, 2.5))
    return _join(_join(host[:start + pad], piece), host[end - pad:])


def apply(host: np.ndarray, tokens: Sequence[str], times: Sequence[float],
          changes, audio_of) -> Tuple[np.ndarray, List[str], int]:
    """``(wave, tokens, how many were made)``.

    ``times`` is when each token was heard, in seconds. ``audio_of`` gives a
    donor's ``(wave, times)``. From the last change back, so that earlier
    times stay good.
    """
    wave, out, made = host, list(tokens), 0
    for i, other, place in sorted(changes, reverse=True):
        got = audio_of(place.clip)
        if got is None:
            continue
        donor, d_times = got
        new = splice(wave, int(times[i - 1] * RATE), int(times[i + 1] * RATE),
                     donor, int(d_times[place.i - 1] * RATE),
                     int(d_times[place.i + 1] * RATE))
        if new is not None:
            wave, out[i], made = new, other, made + 1
    return wave, out, made


def align(log_probs: np.ndarray, ids: Sequence[int]) -> Optional[List[int]]:
    """The frame each token is said at, given that these are the tokens.

    The likeliest CTC path through the label, and for each token the frame of
    its span where it is most itself.
    """
    frames, states = len(log_probs), 2 * len(ids) + 1
    if not len(ids) or frames < len(ids):
        return None
    label = np.zeros(states, int)
    label[1::2] = ids
    emit = log_probs[:, label]
    hop = np.zeros(states, bool)
    hop[3::2] = label[3::2] != label[1:-2:2]
    score = np.full(states, -np.inf)
    score[:2] = emit[0, :2]
    back = np.zeros((frames, states), np.int8)
    for t in range(1, frames):
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.where(hop, np.concatenate([[-np.inf] * 2, score[:-2]]), -np.inf)
        moves = np.stack([score, one, two])
        back[t] = moves.argmax(0)
        score = moves.max(0) + emit[t]
    s = states - 1 if score[-1] >= score[-2] else states - 2
    if not np.isfinite(score[s]):
        return None
    best = [(-np.inf, 0)] * len(ids)
    for t in range(frames - 1, -1, -1):
        if s % 2:
            best[s // 2] = max(best[s // 2], (emit[t, s], t))
        s -= int(back[t, s])     # an int8 cannot hold a long label
    return [t for _, t in best]
