"""Exchange a letter for another the same reciter really said.

    python train/swaps.py --data out/student --teacher out/teacher \
        --sources flac --spans out/spans.jsonl --out out/swaps.jsonl

So many ``ð`` stand in the same few words that a model can write them without
listening. Here one is replaced by a ``d`` of the same reciter, and a ``d`` by
a ``ð``, so that only hearing the letter tells which it is; and so for the
other letters that are confused.

    host    ... ll a [ð] i: n a ...
    donor   ... m  a [d] i: n a ...
    made    ... ll a [d] i: n a ...      labelled  d

A vowel, if one is in PAIRS, goes with the letters either side of it, so that
the joins still fall in other vowels; or, at the end of an ayah, with the
silence after it, and then there is one join only.

The donor is the one most like what it replaces: the same vowels either side,
and at the joins the nearest pitch, tone and loudness. The joins fall in the
vowels, clear of the letter, which is found by its sound: a model reports a
letter some 40 ms after it is said.

A join can still be heard by a machine. So that it says nothing, every place
is as often given another of its own letter, joined in the same way.

The teacher hears only the untouched clip, and its guesses for the two letters
are exchanged where the letter was. Only which piece goes where is written
down; the audio is made as clips are loaded.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

RATE, HOP = 16000, 80
PER = RATE / HOP                       # frames a second
PAIRS = [("ð", "d"), ("θ", "t"), ("ð", "z"),
         ("sˤ", "s"), ("dˤ", "d"), ("tˤ", "t"), ("q", "k"), ("ħ", "h"),
         ("ʕ", "ʔ")]
"""What a reciter confuses, both ways round. ``("ɛ:", "a:")`` can be added and
is not: few match, and whether the vowel came out right could not be told.
hafs.py has that one in real recitation. ``("ðˤ", "ð")`` was heard to be
another sound altogether, and ``("θ", "s")`` came out right too seldom."""

WEIGHT = {"ð": 4, "d": 2, "θ": 2, "dˤ": 2, "tˤ": 2, "sˤ": 2, "z": 2,
          "ħ": 2}
"""How much sooner to change a letter: by how tied it is to its words, and so
that the rare are not lost among the common."""

INSTEAD: Dict[str, List[str]] = collections.defaultdict(list)
for _a, _b in PAIRS:
    INSTEAD[_a].append(_b)
    INSTEAD[_b].append(_a)
INSTEAD.default_factory = None         # asking for another is a mistake
VOWELS = {"a", "i", "u", "a:", "i:", "u:"}
ANY_VOWEL = VOWELS | {"ɛ:", "aˤ:"}
BEFORE, AFTER = 0.35, 0.45             # seconds kept about a place
FADE = 192                             # samples
CLEAR = 0.08
"""Seconds from the middle of a letter within which nothing is cut: at 45 ms
the end of the old one was still heard."""
FAR = 6.5
"""How unlike two places may be. What listeners called unnatural was 8 and 9."""
DRY = 18.0
"""Decibels the quiet between sounds must be under the speech. In an echo the
old letter rings on past the cut: the reciter heard as unnatural has 15, the
one heard as perfect 21."""
NEAR = 0.09                            # seconds about where a sound is said


# ------------------------------------------------------------ what is heard

def _bands(n_fft: int = 512, bands: int = 40, top: float = 7600.0):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edge = 700 * (10 ** (np.linspace(0, mel(top), bands + 2) / 2595) - 1)
    f = np.arange(n_fft // 2 + 1) * RATE / n_fft
    up = (f - edge[:-2, None]) / (edge[1:-1] - edge[:-2])[:, None]
    down = (edge[2:, None] - f) / (edge[2:] - edge[1:-1])[:, None]
    out = np.maximum(0, np.minimum(up, down))
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)


BANDS = _bands()


def tone(wave: np.ndarray) -> np.ndarray:
    """Decibels in each band every 5 ms, over 25 ms."""
    rows = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 256), 512)
    power = np.abs(np.fft.rfft(rows[::HOP] * np.hanning(512))) ** 2
    db = 10 * np.log10(power @ BANDS.T + 1e-7)
    whole = np.cumsum(np.pad(db, ((3, 2), (0, 0)), mode="edge"), 0)
    return ((whole[5:] - whole[:-5]) / 5).astype(np.float32)


LAG = 640                              # samples either side of a frame
HANN = np.hanning(2 * LAG)
_self = lambda x: np.fft.irfft(np.abs(np.fft.rfft(x, 2048)) ** 2)[..., :400]
FLAT = _self(HANN) / _self(HANN)[0]


def pitch(wave: np.ndarray, frames: Optional[np.ndarray] = None
          ) -> Tuple[np.ndarray, np.ndarray]:
    """``(semitones, how surely there is a voice)`` at those 5 ms frames, or
    at all."""
    rows = np.lib.stride_tricks.sliding_window_view(np.pad(wave, LAG),
                                                    2 * LAG)[::HOP]
    rows = rows if frames is None else rows[frames]
    rows = rows - rows.mean(1, keepdims=True)
    ac = _self(rows * HANN)
    ac = ac / (ac[:, :1] + 1e-9) / FLAT
    low, high, row = RATE // 450, RATE // 70, np.arange(len(ac))
    lag = ac[:, low:high].argmax(1) + low
    sure = ac[row, lag]
    for part in (3, 2):          # twice the period fits as well: take the least
        less = np.round(lag / part).astype(int)
        fits = (less >= low) & (ac[row, np.clip(less, 0, 399)] > 0.9 * sure)
        lag = np.where(fits, less, lag)
    return 12 * np.log2(RATE / lag), sure


def piece(tokens: Sequence[str], i: int) -> Optional[Tuple[int, int]]:
    """The first and last token that go when sound ``i`` does, or None if it
    cannot. Outside them is a vowel to join in, or the end."""
    n = len(tokens)
    if tokens[i] not in INSTEAD:
        return None
    if tokens[i] not in ANY_VOWEL:
        fits = (2 <= i < n - 2 and tokens[i - 1] in VOWELS
                and tokens[i + 1] in VOWELS and "|" not in tokens[i - 2:i + 3])
        return (i, i) if fits else None
    if not (2 <= i < n - 1 and tokens[i - 1] not in ANY_VOWEL
            and tokens[i - 2] in ANY_VOWEL):
        return None
    if tokens[i + 1] == "|":
        return (i - 1, i + 1) if i + 2 == n and tokens[i - 1] != "Q" else None
    fits = (i + 2 < n and tokens[i + 1] not in ANY_VOWEL
            and tokens[i + 2] in ANY_VOWEL
            and not {"Q", "|"} & set(tokens[i - 1:i + 2]))
    return (i - 1, i + 1) if fits else None


class Spot:
    """A sound that can be exchanged, and where it could be cut."""

    def __init__(self, clip: str, i: int, tokens: Sequence[str],
                 wave: np.ndarray, start: float, times: Sequence[float]
                 ) -> None:
        """``wave`` begins ``start`` seconds into the clip; ``times`` is when
        each token is reported, in the clip."""
        self.clip, self.i, self.start = clip, i, start
        self.letter, self.at = tokens[i], times[i]
        first, last = piece(tokens, i)
        self.ends = tokens[last] == "|"
        self.key = tuple(t for k, t in enumerate(
            tokens[first - 1:last + 2], first - 1) if k != i)
        self.wide = list(tokens[max(0, i - 3):i + 4])
        self.db = tone(wave)
        n = len(self.db)
        self.semitones, self.voice = np.zeros((2, n))
        self.level = np.median(np.sort(self.db.mean(1))[-n // 3:])
        frame = lambda k: (times[k] - start) * PER
        one = self._letter(n, frame(first - 1), frame(first + 1))
        two = one if first == last else None if self.ends else (
            self._letter(n, frame(last - 1), frame(last + 1)))
        self.good = one is not None and (self.ends or two is not None)
        if not self.good:
            return
        on, self.dip, _ = one
        clear = int(CLEAR * PER)
        self.lefts = np.arange(max(6, on - 16), min(on - 2, self.dip - clear))
        self.good = self._sung(wave, self.lefts, 3)
        if not self.ends:
            _, self.last_dip, off = two
            self.rights = np.arange(max(off + 4, self.last_dip + clear),
                                    min(n - 12, off + 34))
            self.good = self.good and self._sung(
                wave, self.rights, 5)

    def _sung(self, wave: np.ndarray, frames: np.ndarray, least: int
              ) -> bool:
        if len(frames) < least:
            return False
        self.semitones[frames], self.voice[frames] = pitch(wave, frames)
        return float(np.median(self.voice[frames])) > 0.6

    def _letter(self, n: int, prev: float, next_: float
                ) -> Optional[Tuple[int, int, int]]:
        """Where the letter between two vowels begins, is least, and ends:
        it is the dip between them."""
        first, last = int(max(2, prev - 4)), int(min(n - 14, next_ + 8))
        if last - first <= 20:
            return None
        loud = self.db[:, 6:30].mean(1)
        dip = first + 4 + int(loud[first + 4:last - 4].argmin())
        left = loud[max(0, dip - 36):dip].max()
        right = loud[dip:min(n, dip + 36)].max()
        on = off = dip
        while on > 4 and loud[on] < left - 0.35 * (left - loud[dip]):
            on -= 1
        while off < n - 8 and loud[off] < right - 0.35 * (right - loud[dip]):
            off += 1
        if min(left, right) - loud[dip] < 4 or off - on > 44:
            return None                              # not one clear letter
        return on, dip, off


def _side(a: Spot, b: Spot, A: np.ndarray, B: np.ndarray, dip: str):
    """``(how far apart, where in a, where in b)`` at the best place."""
    gap = (a.db[A][:, None] - a.level) - (b.db[B][None] - b.level)
    mean = gap.mean(2, keepdims=True)
    shape = np.sqrt(((gap - mean) ** 2).mean(2))
    high = np.abs(a.semitones[A][:, None] - b.semitones[B][None])
    late = np.abs((A - getattr(a, dip))[:, None]
                  - (B - getattr(b, dip))[None]) / PER
    hoarse = (a.voice[A][:, None] < 0.6) | (b.voice[B][None] < 0.6)
    cost = (shape / 3 + np.abs(mean[..., 0]) / 6 + high + late / 0.08
            + 2 * hoarse)
    k = np.unravel_index(cost.argmin(), cost.shape)
    return float(cost[k]), int(A[k[0]]), int(B[k[1]])


def closest(host: Spot, donors: Sequence[Spot], most: int) -> List[dict]:
    found = []
    for d in donors:
        if d.clip == host.clip:
            continue
        l, a, b = _side(host, d, host.lefts, d.lefts, "dip")
        r, c, e = (l, None, None) if host.ends else _side(
            host, d, host.rights, d.rights, "last_dip")
        apart = 0.3 * sum(x != y for x, y in zip(host.wide, d.wide))
        found.append((l + r + apart, a, c, b, e, d))
    found.sort(key=lambda f: f[0])
    # No second cut means to the end of the clip.
    sec = lambda spot, k: None if k is None else round(
        spot.start + k / PER, 4)
    return [{"clip": host.clip, "i": host.i, "to": d.letter,
             "donor": d.clip, "host_cut": [sec(host, a), sec(host, c)],
             "donor_cut": [sec(d, b), sec(d, e)],
             "host_at": round(host.at, 4), "donor_at": round(d.at, 4),
             "far": round(cost, 3)}
            for cost, a, c, b, e, d in found[:most]]


# ---------------------------------------------------------------- the audio

def _step(left, right, a: int, b: int, seek: int = 80) -> int:
    """``b`` moved so that ``right`` from there carries on ``left`` at ``a``."""
    h = 200
    if a - h < 0 or a + h > left.size or b - h - seek < 0 or (
            b + h + seek > right.size):
        return b
    want = left[a - h:a + h]
    score = lambda m: float(want @ right[b + m - h:b + m + h]) / (float(
        np.linalg.norm(right[b + m - h:b + m + h])) + 1e-6)
    return b + max(range(-seek, seek + 1), key=score)


def _fade(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    up = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, FADE))
    middle = left[-FADE:] * (1 - up) + right[:FADE] * up
    return np.concatenate([left[:-FADE], middle.astype(np.float32),
                           right[FADE:]])


class Made(NamedTuple):
    wave: np.ndarray
    was: List[float]        # seconds: where the piece began, the sound was
    now: List[float]        # said, and the piece ended; and where they are now


def splice(host: np.ndarray, donor: np.ndarray, change: dict
           ) -> Optional[Made]:
    a, c = (None if t is None else int(t * RATE) for t in change["host_cut"])
    b, e = (None if t is None else int(t * RATE) for t in change["donor_cut"])
    h, near = FADE // 2, 300
    b = _step(host, donor, a, b)
    ends = c is None
    if ends:
        c, e = host.size, donor.size
    else:
        c = _step(donor, host, e, c)
        if c + near > host.size or e + near > donor.size:
            return None
    if min(a, b) < near or c - a < 2 * FADE or e - b < 2 * FADE:
        return None
    level = lambda x, *at: float(np.sqrt(np.mean(np.concatenate(
        [x[p - near:p + near] for p in at]) ** 2)))
    gain = np.float32(np.clip(
        level(host, *((a,) if ends else (a, c)))
        / max(level(donor, *((b,) if ends else (b, e))), 1e-5), 0.4, 2.5))
    if ends:
        wave = _fade(host[:a + h], donor[b - h:] * gain)
    else:
        wave = _fade(_fade(host[:a + h], donor[b - h:e + h] * gain),
                     host[c - h:])
    was = [a / RATE, change["host_at"], c / RATE]
    now = [a / RATE, a / RATE + change["donor_at"] - b / RATE,
           (a + e - b) / RATE]
    if not (was[0] < was[1] < was[2] and now[0] < now[1] < now[2]):
        return None
    return Made(wave, was, now)


# -------------------------------------------------------------- the teacher

def exchange(ids: np.ndarray, rows, one: int, other: int) -> np.ndarray:
    """The guesses for two sounds, each given to the other, in ``rows``."""
    out = ids.copy()
    part = ids[rows]
    out[rows] = np.where(part == one, other, np.where(part == other, one,
                                                      part))
    return out


def follow(said, made: Made, one: int, other: int):
    """The teacher's ``(when, ids, probabilities)`` for the clip as made, or
    None if it had not heard the sound that was there."""
    when, ids, probs = said
    if one != other:
        here = np.abs(when - made.was[1]) <= NEAR
        of = lambda x: float(np.where(ids[here] == x, probs[here], 0).sum())
        if of(one) <= of(other):
            return None
        ids = exchange(ids, here, one, other)
    longer = made.now[2] - made.was[2]
    moved = np.where(when >= made.was[2], when + longer, np.where(
        when > made.was[0], np.interp(when, made.was, made.now), when))
    return moved, ids, probs


class Swaps:
    """What may be exchanged in each clip."""

    def __init__(self, path) -> None:
        self.at: Dict[str, Dict[int, List[dict]]] = {}
        with Path(path).open(encoding="utf-8") as fh:
            for row in map(json.loads, fh):
                self.at.setdefault(row["clip"], {}).setdefault(
                    row["i"], []).append(row)

    def __len__(self) -> int:
        return sum(map(len, self.at.values()))

    def donors(self) -> set:
        return {r["donor"] for places in self.at.values()
                for rows in places.values() for r in rows}

    def choose(self, clip: str, tokens: Sequence[str], rng: random.Random
               ) -> Optional[dict]:
        """One change to a clip: as often to its own letter as to another."""
        places = self.at.get(clip)
        if not places:
            return None
        at = sorted(places)
        i = rng.choices(at, [WEIGHT.get(tokens[k], 1) for k in at])[0]
        same = rng.random() < 0.5
        rows = [r for r in places[i] if (r["to"] == tokens[i]) == same]
        return rng.choice(rows) if rows else None


# ----------------------------------------------------------------- the plan

def places(tokens: Sequence[str]) -> List[int]:
    return [i for i in range(len(tokens)) if piece(tokens, i)]


def dryness(waves: Sequence[np.ndarray]) -> float:
    """How far, in decibels, the quiet between sounds is under the speech."""
    each = []
    for wave in waves:
        loud = tone(wave)[:, 6:30].mean(1)
        each.append(np.percentile(loud, 85) - np.percentile(loud, 10))
    return float(np.median(each)) if each else 0.0


def match(spots: Sequence[Spot], hosts: set, each: int, most: int,
          share: float, rng: random.Random) -> List[dict]:
    """The nearest ``share`` of all changes, where both kinds can be made."""
    by = collections.defaultdict(list)
    for s in spots:
        by[s.letter, s.key].append(s)
    rows = []
    for s in spots:
        if s.clip not in hosts:
            continue
        for to in (s.letter, *INSTEAD[s.letter]):
            pool = by[to, s.key]
            if len(pool) > most:
                pool = rng.sample(pool, most)
            rows += [{**r, "from": s.letter} for r in closest(s, pool, each)]
    kinds = collections.defaultdict(list)
    for r in rows:
        kinds[r["from"], r["to"]].append(r["far"])
    limit = {k: np.quantile(v, share) for k, v in kinds.items()}
    near = [r for r in rows
            if r["far"] <= min(FAR, limit[r["from"], r["to"]])]
    kept = collections.defaultdict(set)
    for r in near:
        kept[r["clip"], r["i"]].add(r["to"])
    return [r for r in near if r["from"] in (k := kept[r["clip"], r["i"]])
            and len(k) > 1]


def _reciter(job) -> Tuple[str, int, List[dict]]:
    slug, clips, hosts, args = job
    from train_ctc import ClipStore

    store = ClipStore("", None, sources=args.sources,
                      spans={s: v for c, _, _, v in clips
                             for s in c.segment_ids})
    spots = []
    some = [store.waveform(row[0]) for row in clips[:40]]
    dry = dryness([w for w in some if w is not None])
    if dry < DRY:
        return f"{slug} (echo: {dry:.0f} dB)", 0, []
    for clip, at, times, _ in clips:
        wave = store.waveform(clip)
        if wave is None:
            continue
        tokens = clip.phonemes.split()
        seconds = wave.size / RATE
        said = [t * seconds for t in times]
        for i in at:
            first, last = piece(tokens, i)
            start = max(0.0, said[first - 1] - BEFORE)
            stop = (seconds if last + 1 == len(tokens)
                    else min(seconds, said[last + 1] + AFTER))
            spot = Spot(clip.example_id, i, tokens,
                        wave[int(start * RATE):int(stop * RATE)], start, said)
            if spot.good:
                spots.append(spot)
    return slug, len(spots), match(spots, hosts, args.each, args.most,
                                   args.share, random.Random(slug))


def main(argv=None) -> None:
    import multiprocessing

    from teach import Heard
    from train_ctc import read_examples
    from train_student import first_clips, read_spans

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--spans", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--first", type=int, default=0,
                        help="change only the clips --first trains on")
    parser.add_argument("--donors", type=int, default=2500,
                        help="clips to look in, for each reciter")
    parser.add_argument("--most", type=int, default=80,
                        help="letters to compare each with")
    parser.add_argument("--each", type=int, default=2,
                        help="changes of each kind for a letter")
    parser.add_argument("--share", type=float, default=0.5,
                        help="keep this much of the changes, the nearest")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        print("matched already")
        return
    heard, spans = Heard(Path(args.teacher)), read_spans(args.spans)
    alone = [c for c in read_examples(Path(args.data) / "train.jsonl")
             if len(c.segment_ids) == 1]
    hosts = first_clips(alone, args.first) if args.first else {
        c.example_id for c in alone}
    by = collections.defaultdict(list)
    random.Random(0).shuffle(alone)
    # Those to be changed first, so that the limit does not leave them out.
    alone.sort(key=lambda c: c.example_id not in hosts)
    for c in alone:
        tokens = c.phonemes.split()
        at = places(tokens)
        if not at or c.example_id not in heard or heard.over(
                c.example_id) > 1:
            continue
        times = heard.times(c.example_id)
        span = spans.get(c.segment_ids[0])
        rows = by[c.reciter_slug]
        if len(times) == len(tokens) and span and (
                len(rows) < args.donors or c.example_id in hosts):
            rows.append((c, at, times, span))
    jobs = [(slug, rows, hosts, args) for slug, rows in by.items()]
    jobs.sort(key=lambda j: -len(j[1]))
    total: collections.Counter = collections.Counter()
    fresh = out.with_suffix(".part")
    with fresh.open("w", encoding="utf-8") as fh, multiprocessing.Pool(
            args.workers) as pool:
        for slug, spots, rows in pool.imap_unordered(_reciter, jobs):
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n"
                          for r in rows)
            total.update(f"{r['from']}→{r['to']}" for r in rows)
            print(f"{slug}: {spots} letters, {len(rows)} changes", flush=True)
    fresh.replace(out)
    print(dict(total))


if __name__ == "__main__":
    main()
