"""Take the repeated and the silent out of the ordinary recordings.

    python train/clean_ordinary.py --clips student/folk6/clips.jsonl \
        --held student/folk6/held.jsonl --flac flac

Made by ordinary.py from the open Tarteel recordings. On 25 December 2026 this
took 2,048 repeats (one recording was there 55 times) and 799 silent clips out
of the 64 thousand, and left 60,784: 134.4 hours. The list as it was is kept
beside the new one, as ``clips.before-check.jsonl``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def look(path: Path) -> Tuple[str, float, float]:
    """What tells one recording from another, its loudest moment in dB, and
    the share of it that is no sound at all."""
    import soundfile as sf

    wave = sf.read(str(path), dtype="int16")[0]
    parts = (wave[: len(wave) // 640 * 640] / 32768).reshape(-1, 640)
    loud = 20 * np.log10(np.sqrt((parts ** 2).mean(1) + 1e-14))
    return (hashlib.md5(wave.tobytes()).hexdigest(), float(loud.max()),
            float((loud < -90).mean()))


def sift(clips: List[dict], held: List[dict],
         seen: Dict[str, Tuple[str, float, float]]):
    """``(kept, why each other went)``. A held out recording is never kept."""
    met = {seen[c["example_id"]][0] for c in held}
    kept, why = [], collections.Counter()
    for c in clips:
        same, loudest, nothing = seen[c["example_id"]]
        if loudest < -55 or nothing > .6:
            why["silent"] += 1
        elif same in met:
            why["repeated"] += 1
        else:
            met.add(same)
            kept.append(c)
    return kept, why


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", required=True, type=Path)
    parser.add_argument("--held", required=True, type=Path)
    parser.add_argument("--flac", required=True, type=Path)
    args = parser.parse_args()

    def read(path):
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    clips, held = read(args.clips), read(args.held)
    with ThreadPoolExecutor(4) as pool:
        seen = dict(zip(
            [c["example_id"] for c in clips + held],
            pool.map(lambda c: look(args.flac / f"{c['source_id']}.flac"),
                     clips + held)))
    kept, why = sift(clips, held, seen)
    before = args.clips.with_suffix(".before-check.jsonl")
    if before.exists():
        print(f"{before} is there already; this list was sifted before")
        return 1
    args.clips.rename(before)
    with args.clips.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in kept)
    print(f"{len(clips):,} -> {len(kept):,}, {dict(why)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
