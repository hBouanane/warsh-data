"""Labels for the small model: dataset5 with its known faults taken out.

    python train/prepare_student.py --data out/dataset5 \
        --suspects out/vm-backup/suspects-run3.jsonl --out out/student

Three things change.

The phonemiser reads out a yaa that is only spelling in four words -- al-a'laa
in 87:1, al-ashqaa in 87:11 and 92:15, al-atqaa in 92:17, each before a word
that joins to it. Hafs, spelt otherwise, has none. The ``j`` goes.

Clips the last training run found to say something other than their label are
dropped, and so is every join made from one: a join was only caught itself
about half the time. ``--teacher`` drops by the full check that ``teach.py``
makes, which hears every clip and not only those a run got round to.

And joins are written as the clips they are made of. The teacher then listens
to each clip once and not again for every join it is part of.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Dict, List, Optional

from forms import mend

SPELT = [("l a ʕ l a j ll", "l a ʕ l a ll", {87}),
         ("l a ʃ q a j ll", "l a ʃ q a ll", {87, 92}),
         ("l a t q a j ll", "l a t q a ll", {92})]


def respell(phonemes: str, surah: Optional[int]) -> str:
    phonemes = mend(phonemes)
    for wrong, right, where in SPELT:
        if surah in where:
            phonemes = phonemes.replace(wrong, right)
    return phonemes


def read(path: Path) -> List[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def bad_clips(rows: List[dict], suspects: List[dict], least: int) -> set:
    """The single clips not to use: those that were caught alone.

    A join that was caught condemns only itself. Which of its parts was at
    fault is not known, and the parts were heard on their own as well.
    """
    singles = {r["segment_ids"][0] for r in rows if len(r["segment_ids"]) == 1}
    return {s["id"] for s in suspects
            if s["over"] >= least and s["id"] in singles}


def prepare(rows: List[dict], bad: set, caught: set) -> Dict[str, object]:
    kept, why = [], collections.Counter()
    for r in rows:
        if r["example_id"] in caught:
            why["caught itself"] += 1
        elif bad & set(r["segment_ids"]):
            why["made from a bad clip"] += 1
        else:
            fixed = respell(r["phonemes"], r.get("surah_number"))
            why["respelt"] += fixed != r["phonemes"]
            kept.append({**r, "phonemes": fixed})
    return {"rows": kept, "why": why}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="out/dataset5")
    parser.add_argument("--suspects", nargs="*", default=[])
    parser.add_argument("--least", type=int, default=4,
                        help="extra sounds before a clip counts as bad")
    parser.add_argument("--out", default="out/student")
    args = parser.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suspects = [s for p in args.suspects for s in read(Path(p))]
    caught = {s["id"] for s in suspects if s["over"] >= args.least}
    for split in ("train", "val", "test"):
        rows = read(data / f"{split}.jsonl")
        done = prepare(rows, bad_clips(rows, suspects, args.least), caught)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for r in done["rows"]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        hours = sum(r["seconds"] for r in done["rows"]) / 3600
        print(f"{split}: {len(rows):,} -> {len(done['rows']):,}, "
              f"{hours:.0f} h; {dict(done['why'])}")
    (out / "vocab.json").write_text(
        (data / "vocab.json").read_text(encoding="utf-8"), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
