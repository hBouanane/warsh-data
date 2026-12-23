"""The large model listens to every clip once and writes down what it thought.

    python train/teach.py --data out/student --teacher Haitam03/warsh-ctc-v2 \
        --revision 98bcfa3c96 --subfolder last --sources flac --out out/teacher

For each single clip: its best few guesses at every frame, when each sound of
the label was said, and how far what it heard is from the label. The small
model is trained on the first, passages are joined by the second, and clips
whose label does not match their audio are dropped by the third.

No audio is written. Stopped and started again, it carries on.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

GUESSES = 6


class Heard:
    """What the teacher wrote down, looked up by clip."""

    def __init__(self, *folders: Path) -> None:
        self.parts, self.where = [], {}
        for path in (p for folder in folders
                     for p in sorted(Path(folder).glob("part-*.npz"))):
            with np.load(path, allow_pickle=False) as z:
                part = {k: z[k] for k in z.files}
            frame = np.concatenate([[0], np.cumsum(part["frames"])])
            token = np.concatenate([[0], np.cumsum(part["tokens"])])
            for n, name in enumerate(part["names"].tolist()):
                self.where[name] = (len(self.parts), n, frame[n], frame[n + 1],
                                    token[n], token[n + 1])
            self.parts.append(part)

    def __contains__(self, name: str) -> bool:
        return name in self.where

    def over(self, name: str) -> int:
        """Sounds by which what was heard differs from the label."""
        p, n, *_ = self.where[name]
        return int(self.parts[p]["over"][n])

    def guesses(self, name: str):
        """``(ids, probabilities)``, each ``[frames, GUESSES]``."""
        p, _, a, b, *_ = self.where[name]
        return self.parts[p]["ids"][a:b], self.parts[p]["probs"][a:b]

    def times(self, name: str) -> np.ndarray:
        """When each token of the label is said, as a share of the clip."""
        p, _, a, b, c, d = self.where[name]
        return (self.parts[p]["at"][c:d] + 0.5) / max(b - a, 1)


def write_part(folder: Path, rows: List[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob("part-*.npz")))
    fresh = folder / "writing.npz"
    np.savez(fresh, names=np.array([r["name"] for r in rows]),
             frames=np.array([len(r["ids"]) for r in rows], np.int32),
             tokens=np.array([len(r["at"]) for r in rows], np.int32),
             over=np.array([r["over"] for r in rows], np.int16),
             ids=np.concatenate([r["ids"] for r in rows]),
             probs=np.concatenate([r["probs"] for r in rows]),
             at=np.concatenate([r["at"] for r in rows]))
    fresh.replace(folder / f"part-{n:05d}.npz")


def listen(probs, labels: List[int], name: str) -> Optional[dict]:
    """``probs`` is ``[frames, vocab]``. None if the label cannot fit."""
    from ctc_align import align
    from verdict_distance import edits

    best, ids = probs.topk(GUESSES, -1)
    at = align(probs.clamp_min(1e-9).log().numpy().astype("f8"), labels)
    if at is None:
        return None
    top = ids[:, 0].tolist()
    heard = [t for i, t in enumerate(top) if t and (not i or t != top[i - 1])]
    return {"name": name, "ids": ids.numpy().astype(np.uint8),
            "probs": best.numpy().astype(np.float16),
            "at": np.array(at, np.int16), "over": edits(labels, heard)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="out/student")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--teacher", default="Haitam03/warsh-ctc-v2")
    parser.add_argument("--revision")
    parser.add_argument("--subfolder", default="",
                        help="the repo keeps the best model at its root and "
                             "the latest under last/")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--local")
    parser.add_argument("--sources")
    parser.add_argument("--spans", default="out/spans.jsonl")
    parser.add_argument("--out", default="out/teacher")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batch-seconds", type=float, default=240.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0,
                        help="only so many clips of each split, for a trial")
    parser.add_argument("--part", type=int, default=2000)
    args = parser.parse_args()

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    from train_ctc import (ClipStore, CorpusDataset, LengthBucketSampler,
                           Vocab, collate, read_examples, worker_init)
    from train_student import read_spans

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = Vocab(json.loads((Path(args.data) / "vocab.json").read_text(
        encoding="utf-8")))
    out = Path(args.out)
    done = Heard(out)
    clips = []
    for split in args.splits:
        single = [c for c in read_examples(Path(args.data) / f"{split}.jsonl")
                  if len(c.segment_ids) == 1]
        if args.limit:             # the same ones each time, of every reciter
            single = random.Random(0).sample(single,
                                             min(args.limit, len(single)))
        clips += [c for c in single if c.example_id not in done]
    hours = sum(c.seconds for c in clips) / 3600
    print(f"{len(done.where):,} heard already, {len(clips):,} to go "
          f"({hours:.1f} h)", flush=True)
    if not clips:
        return 0

    source = {k: v for k, v in (("revision", args.revision),
                                ("subfolder", args.subfolder)) if v}
    processor = AutoFeatureExtractor.from_pretrained(args.teacher, **source)
    if Path(args.teacher).is_dir():
        # Tensor by tensor: a laptop cannot hold it twice over.
        from compare_models import Reader

        model = Reader(args.teacher)._load(device)
    else:
        model = AutoModelForCTC.from_pretrained(
            args.teacher, **source).to(device).eval()
    dtype = next(model.parameters()).dtype
    # As it was trained. Wholly in half precision, a batch of clips of
    # different lengths comes out as nan, all of it.
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported(
        including_emulation=False)

    def read(moved):
        with torch.no_grad(), torch.autocast(
                device, torch.bfloat16, enabled=bf16 and dtype == torch.float32):
            return model(**moved).logits.float().softmax(-1).cpu()
    store = ClipStore(args.repo, args.local, sources=args.sources,
                      spans=read_spans(args.spans))
    sampler = LengthBucketSampler([c.seconds for c in clips], args.batch_size,
                                  max_batch_seconds=args.max_batch_seconds)
    loader = torch.utils.data.DataLoader(
        CorpusDataset(clips, store, vocab, augment=False),
        batch_sampler=sampler, num_workers=args.workers,
        worker_init_fn=worker_init,
        collate_fn=lambda b: (collate(b, processor),
                              [x for x in b if x is not None]))
    rows, began, heard_seconds, lost = [], time.time(), 0.0, 0
    again = 0
    for n, (batch, items) in enumerate(loader):
        if batch is None:
            continue
        features, _, names = batch
        features.pop("labels")
        moved = {k: v.to(device, dtype) if v.is_floating_point()
                 else v.to(device) for k, v in features.items()}
        probs = read(moved)
        real = features["attention_mask"].sum(-1).tolist()
        width = features["attention_mask"].size(1)
        for i, item in enumerate(items):
            keep = max(1, round(probs.size(1) * real[i] / width))
            mine = probs[i, :keep]
            if mine.isnan().any():
                again += 1
                alone = processor([item["input"]], sampling_rate=16000,
                                  return_tensors="pt")
                mine = read({k: v.to(device, dtype) if v.is_floating_point()
                             else v.to(device) for k, v in alone.items()})[0]
            row = (None if mine.isnan().any() else
                   listen(mine, list(item["labels"]), names[i]))
            heard_seconds += item["input"].size / 16000
            if row is None:
                lost += 1
            else:
                rows.append(row)
        if len(rows) >= args.part:
            write_part(out, rows)
            rows = []
        if n % 20 == 0:
            took = time.time() - began
            print(f"  {heard_seconds / 3600:.2f} h heard in {took / 60:.1f} min,"
                  f" {heard_seconds / took:.0f}x", flush=True)
    if rows:
        write_part(out, rows)
    print(f"done: {heard_seconds / 3600:.1f} h, {again} clips read again alone,"
          f" {lost} lost")
    if lost > 0.01 * len(clips):
        print("too many lost to go on; something is wrong", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
