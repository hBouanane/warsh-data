"""Score a checkpoint on a split, strictly and tolerantly, per reciter.

Training reports a single validation PER on 400 clips. That is enough to
steer a run and not enough to judge a model: it says nothing about which
voices it fails on, nothing about whether the failures are tajweed or
letters, and nothing about the confusions behind them.

Two numbers per reciter, then. **Strict** holds the recitation to the
corpus's professionals. **Tolerant** folds away the sounds a tajweed rule
produces -- ikhfa, ghunna, tafkheem, taqlil, qalqalah -- and asks only
whether the letters were right. The gap between them is how much of the
model's disagreement is tajweed rather than error, which is the difference
between a checker someone will use and one they will turn off.

It also counts which phoneme pairs are confused, because "2% PER" does not
tell you the model cannot hear the difference between l and n.

    python train/evaluate.py --model Haitam03/warsh-ctc-v1 --split test

A baseline is only a baseline against the same data, so record the split
with the score: moving a reciter between train and val changes what the
number means, and a model evaluated on voices it trained on will flatter
itself.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import load_model, soften, transcribe  # noqa: E402
from train_ctc import Clip, ClipStore, per, read_examples  # noqa: E402


def confusions(expected: str, heard: str, counter: collections.Counter) -> None:
    """Count substituted phoneme pairs, one per aligned position."""
    want, got = expected.split(), heard.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=want, b=got, autojunk=False).get_opcodes():
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for a, b in zip(want[i1:i2], got[j1:j2]):
                counter[(a, b)] += 1
        elif tag == "delete":
            for a in want[i1:i2]:
                counter[(a, "-")] += 1
        elif tag == "insert":
            for b in got[j1:j2]:
                counter[("-", b)] += 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Haitam03/warsh-ctc-v1")
    parser.add_argument("--data", default="out/dataset")
    parser.add_argument("--split", default="test",
                        help="which <split>.jsonl under --data to score. Any "
                             "name, not only the three the corpus ships: a "
                             "chosen evaluation set is a file like any other, "
                             "and the point of choosing it is to score it")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--local", help="pulled shards, to avoid the network")
    parser.add_argument("--sources", metavar="DIR",
                        help="source recordings as 16 kHz flac, laid out as "
                             "<reciter>/<name>.flac. A clip is then cut from "
                             "its recording as one span, pause and all, "
                             "instead of being assembled from stored pieces")
    parser.add_argument("--spans", metavar="PATH", default="out/spans.jsonl",
                        help="where each segment sits in its recording; "
                             "needed with --sources")
    parser.add_argument("--gaps", metavar="PATH", default="out/gaps.json",
                        help="measured pause lengths per reciter")
    parser.add_argument("-n", type=int, default=400,
                        help="clips to score, sampled evenly per reciter")
    parser.add_argument("--all", action="store_true",
                        help="score every clip in the file as given, keeping "
                             "joined ones. For a set that was chosen rather "
                             "than sampled -- sampling it again, or dropping "
                             "its joins, discards the choosing")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", help="write the per-clip scores here")
    args = parser.parse_args(argv)

    import torch

    clips = read_examples(Path(args.data) / f"{args.split}.jsonl",
                          args.max_seconds)
    if not args.all:
        clips = [c for c in clips if len(c.segment_ids) == 1]  # singles only
    by_reciter: Dict[str, List[Clip]] = collections.defaultdict(list)
    for c in clips:
        by_reciter[c.reciter_slug].append(c)

    if args.all:
        chosen: List[Clip] = list(clips)
    else:
        # Evenly per reciter, not the first N: the file is ordered by
        # reciter, so a head would score one voice and call it the split.
        share = max(1, args.n // max(1, len(by_reciter)))
        import random

        chosen = []
        for slug, theirs in sorted(by_reciter.items()):
            rng = random.Random(hash(slug) & 0xFFFF)
            chosen += rng.sample(theirs, min(share, len(theirs)))

    print(f"{args.split}: {len(clips)} clips, {len(by_reciter)} reciters; "
          f"scoring {len(chosen)}")
    print(f"model: {args.model}")

    model, vocab, extractor = load_model(args.model)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # Same source-first path as training. Without it a checkpoint can only be
    # scored against the published shards, which is the network for every
    # clip and the assembled version of any joined one -- a different signal
    # from the one the model was trained and will be judged on.
    spans, gaps = {}, {}
    if args.sources:
        for line in Path(args.spans).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                spans[row["segment_id"]] = (row["start_ms"], row["end_ms"])
        if Path(args.gaps).exists():
            gaps = json.loads(Path(args.gaps).read_text(encoding="utf-8"))
        print(f"{len(spans):,} segment positions, "
              f"pauses measured for {len(gaps)} reciters", flush=True)
    store = ClipStore(args.repo, Path(args.local) if args.local else None,
                      sources=Path(args.sources) if args.sources else None,
                      spans=spans, gaps=gaps)

    scores: Dict[str, List[tuple]] = collections.defaultdict(list)
    confused: collections.Counter = collections.Counter()
    rows = []
    started = time.time()
    for n, clip in enumerate(chosen, 1):
        wave = store.waveform(clip)
        if wave is None:
            continue
        heard = transcribe(model, vocab, extractor, wave, device)
        strict = 1.0 - per(clip.phonemes, heard)
        lenient = 1.0 - per(soften(clip.phonemes), soften(heard))
        scores[clip.reciter_slug].append((strict, lenient))
        confusions(clip.phonemes, heard, confused)
        rows.append({"segment_id": clip.example_id,
                     "reciter_slug": clip.reciter_slug,
                     "strict": round(strict, 4), "tolerant": round(lenient, 4),
                     "heard": heard, "expected": clip.phonemes})
        if n % 50 == 0:
            rate = n / (time.time() - started)
            print(f"  {n}/{len(chosen)}  {rate:.1f} clips/s", flush=True)

    print()
    print(f"{'reciter':<28}{'clips':>7}{'strict':>9}{'tolerant':>10}{'gap':>8}")
    print("-" * 64)
    allp: List[tuple] = []
    for slug, pairs in sorted(scores.items(),
                              key=lambda kv: np.mean([p[0] for p in kv[1]])):
        s = float(np.mean([p[0] for p in pairs]))
        t = float(np.mean([p[1] for p in pairs]))
        print(f"{slug:<28}{len(pairs):>7}{s:>9.4f}{t:>10.4f}{t-s:>8.4f}")
        allp += pairs
    if allp:
        s = float(np.mean([p[0] for p in allp]))
        t = float(np.mean([p[1] for p in allp]))
        print("-" * 64)
        print(f"{'all':<28}{len(allp):>7}{s:>9.4f}{t:>10.4f}{t-s:>8.4f}")
        print()
        print(f"strict PER   {1-s:.4f}")
        print(f"tolerant PER {1-t:.4f}")
        print(f"of the disagreement, {(t-s)/max(1-s,1e-9):.0%} is tajweed "
              f"rather than letters")

    print()
    print("most confused pairs (expected -> heard, '-' is a drop or an insert)")
    for (a, b), count in confused.most_common(12):
        print(f"   {a:>6} -> {b:<6} {count}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8")
        print(f"\nper-clip scores -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
