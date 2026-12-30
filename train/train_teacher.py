"""Correct the large model where it writes what it expects to hear.

    python train/train_teacher.py --model out/models/step2000 --data out/student \
        --heard teacher --sources flac --spans spans.jsonl --also hafs/now \
        --swaps swaps.jsonl --out out/teacher-run

It learned from Warsh alone, where a verse never comes but one way, and of
eight words said with a plain ``a:`` for ``ɛ:`` it wrote ``ɛ:`` for all eight.
So it goes on from an early checkpoint, briefly and slowly, with the lessons
made for the small model: Hafs reciters, who say ``a:`` there, and letters
exchanged in the sound and in the label alike. It learns from the labels only.
Its own older guesses hold the very mistake that is to go.

One Hafs reciter is never learned from and tells whether it worked: how often
``ɛ:`` is written where none is said. Warsh's own ``ɛ:`` has to stay.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from places import Places  # noqa: E402
from swaps import Swaps  # noqa: E402
from teach import Heard  # noqa: E402
from tracking import Tracker  # noqa: E402
from train_ctc import (ClipStore, LengthBucketSampler, Vocab,  # noqa: E402
                       _autocast_dtype, _frame_lengths, ctc_per_clip,
                       fit_batch, has_gradient, read_examples, worker_init)
from train_student import Lessons, heard_at, read_spans  # noqa: E402
from verdict_distance import edits  # noqa: E402

IMALA = "ɛ:"


def split_reciter(clips: Sequence, prefix: str):
    """``(to learn from, held out)``: one reciter is kept to score on."""
    out = [c for c in clips if c.example_id.startswith(prefix)]
    return [c for c in clips if not c.example_id.startswith(prefix)], out


def rate_at(step: int, steps: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    done = min(1.0, (step - warmup) / max(1, steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done))


class Together:
    """A batch as the large model takes it."""

    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, batch):
        import torch

        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        features = self.processor([b["wave"] for b in batch],
                                  sampling_rate=16000, return_tensors="pt",
                                  padding=True)
        labels = torch.full((len(batch), max(len(b["labels"]) for b in batch)),
                            -100, dtype=torch.long)
        for i, b in enumerate(batch):
            labels[i, :len(b["labels"])] = torch.tensor(b["labels"])
        features = dict(features)
        features["labels"] = labels
        return features, [b["tokens"] for b in batch]


def tally(rows: Sequence) -> Dict[str, float]:
    """``rows``: ``(said, written)``. The error, the ``ɛ:`` written for each
    that was said, and the ``ɛ:`` written where the clip has none."""
    wrong = total = said = kept = clips = false = 0
    for want, got in rows:
        wrong += edits(want, got)
        total += len(want)
        at = [i for i, t in enumerate(want) if t == IMALA]
        said += len(at)
        kept += sum(heard_at(want, got, i) == IMALA for i in at)
        if not at:
            clips += 1
            false += IMALA in got
    return {"per": wrong / max(total, 1), "imala_kept": kept / max(said, 1),
            "imala_made_up": false / max(clips, 1)}


def evaluate(model, loader, vocab, device, dtype) -> Dict[str, float]:
    import torch

    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            features, tokens = batch
            features = {k: v.to(device) for k, v in features.items()
                        if k != "labels"}
            with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
                logits = model(**features).logits
            frames = _frame_lengths(model, logits, features["attention_mask"])
            for want, ids, n in zip(tokens, logits.argmax(-1).tolist(),
                                    frames.tolist()):
                ids = ids[:n]
                rows.append((want, [vocab.tokens[t - 1] for k, t in
                                    enumerate(ids)
                                    if t and (not k or t != ids[k - 1])]))
    model.train()
    return tally(rows)


def save(folder: Path, model, processor, vocab, step: int, scores: dict,
         started_from: str) -> None:
    """Half precision, to try it with: 1.2 GB and not 2.4."""
    import torch
    from safetensors.torch import save_file

    part = folder.with_name(folder.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    save_file({k: v.detach().to(torch.float16 if v.is_floating_point()
                                else v.dtype).cpu().contiguous()
               for k, v in model.state_dict().items()},
              str(part / "model.safetensors"), metadata={"format": "pt"})
    model.config.save_pretrained(part)
    processor.save_pretrained(part)
    (part / "vocab.json").write_text(json.dumps(
        list(vocab.tokens), ensure_ascii=False), encoding="utf-8")
    (part / "metrics.json").write_text(json.dumps(
        {"step": step, **scores, "base_model": started_from}, indent=2))
    shutil.rmtree(folder, ignore_errors=True)
    part.replace(folder)


def small(state: dict) -> dict:
    """The optimiser's averages in 16 bits: 2.4 GB for a run to go on from,
    where the weights are those of the model saved beside it."""
    import torch

    return {**state, "state": {k: {n: v.to(torch.bfloat16).cpu()
                                   if torch.is_tensor(v) and v.ndim else v
                                   for n, v in one.items()}
                               for k, one in state["state"].items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default="out/student")
    parser.add_argument("--heard", required=True,
                        help="what teach.py wrote: when each sound is said")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--sources")
    parser.add_argument("--spans", default="out/spans.jsonl")
    parser.add_argument("--also", required=True, help="made by hafs.py")
    parser.add_argument("--also-times", type=int, default=8)
    parser.add_argument("--hold-out", default="hafs-ayyoub")
    parser.add_argument("--swaps", required=True)
    parser.add_argument("--swap", type=float, default=0.3)
    parser.add_argument("--places")
    parser.add_argument("--drop-over", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-clips", type=int, default=400)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--no-cudnn", action="store_true")
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb")
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    torch.manual_seed(0)
    random.seed(0)
    if args.no_cudnn:
        torch.backends.cudnn.enabled = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _autocast_dtype(device, "auto")
    data, also, out = Path(args.data), Path(args.also), Path(args.out)
    vocab = Vocab(json.loads((data / "vocab.json").read_text("utf-8")))
    theirs = json.loads((Path(args.model) / "vocab.json").read_text("utf-8"))
    if list(theirs) != list(vocab.tokens):
        raise SystemExit("the model writes with another list of sounds")
    heard = Heard(Path(args.heard), also / "teacher")

    def usable(split):
        return [c for c in read_examples(data / f"{split}.jsonl")
                if all(s in heard and heard.over(s) < args.drop_over
                       for s in c.segment_ids)]

    clips = usable("train")
    more, held = split_reciter([c for c in read_examples(also / "clips.jsonl")
                                if c.example_id in heard], args.hold_out)
    if not held or not more:
        raise SystemExit(f"nothing of {args.hold_out} to score on")
    clips += more * args.also_times
    val = [c for c in usable("val") if len(c.segment_ids) == 1]
    random.Random(0).shuffle(val)
    random.Random(0).shuffle(held)
    spans = {**read_spans(args.spans), **read_spans(also / "spans.jsonl")}
    store = lambda: ClipStore(args.repo, None, sources=Path(args.sources),
                              spans=spans)
    swaps = Swaps(args.swaps)
    names = swaps.donors()
    donors = {c.example_id: c for c in read_examples(data / "train.jsonl")
              if c.example_id in names}
    lessons = Lessons(clips, store(), vocab, heard, swaps=swaps, donors=donors,
                      swap=args.swap, voices=True,
                      places=Places(args.places) if args.places else None)
    can = sum(c.example_id in swaps.at for c in clips)
    print(f"{len(clips):,} clips ({sum(c.seconds for c in clips) / 3600:.0f} h)"
          f", {len(more) * args.also_times / len(clips):.1%} of them Hafs and "
          f"{can * lessons.swap / len(clips):.1%} with a letter exchanged",
          flush=True)

    processor = AutoFeatureExtractor.from_pretrained(args.model)
    together = Together(processor)

    def loader(set_, train):
        sampler = LengthBucketSampler([c.seconds for c in set_.clips],
                                      args.batch_size, shuffle=train)
        return sampler, torch.utils.data.DataLoader(
            set_, batch_sampler=sampler, collate_fn=together,
            num_workers=args.workers,
            worker_init_fn=worker_init if args.workers else None,
            pin_memory=device == "cuda")

    plain = lambda some: loader(Lessons(some[:args.eval_clips], store(), vocab,
                                        heard, augment=False), False)[1]
    score = {"warsh": plain(val), "hafs": plain(held)}
    model = AutoModelForCTC.from_pretrained(args.model).float().to(device)
    model.config.mask_time_prob = 0.0
    if not args.no_checkpointing:       # eight clips of 30 s do not fit else
        on = getattr(model, "activation_checkpointing_enable", None)
        if on:                          # its name in transformers 5
            on(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01)
    step = epoch = 0
    last = out / "trainer.pt"
    if args.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(AutoModelForCTC.from_pretrained(
            out / f"step-{state['step']}").float().state_dict())
        optimizer.load_state_dict(state["optimizer"])
        step, epoch = state["step"], 1000 + state["step"]
        print(f"carrying on from step {step}", flush=True)
        del state
    out.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(args.wandb, args.run_name, vars(args)).start()

    def look(step):
        began = time.time()
        got = {f"{w}/{k}": v for w, l in score.items() for k, v in
               evaluate(model, l, vocab, device, dtype).items()}
        print(f"== step {step}: " + "  ".join(
            f"{k} {v:.4f}" for k, v in got.items())
            + f"  ({time.time() - began:.0f} s)", flush=True)
        tracker.log(got, step=step)
        return got

    if not step:
        look(0)
    model.train()

    def loss_of(part):
        inputs = {k: v for k, v in part.items() if k != "labels"}
        with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
            logits = model(**inputs).logits
        return ctc_per_clip(model, logits, part["labels"],
                            inputs["attention_mask"]).mean()

    def release():
        if device == "cuda":
            torch.cuda.empty_cache()

    sampler, train = loader(lessons, True)
    share = 1.0 / (args.batch_size * args.accum)
    count, began, first, n = collections.Counter(), time.time(), step, 0
    while step < args.steps:
        lessons.epoch = sampler.epoch = epoch
        epoch += 1
        for batch in train:
            if batch is None:
                continue
            put = {k: v.to(device, non_blocking=True)
                   for k, v in batch[0].items()}
            made = fit_batch(put, loss_of, lambda x: x.backward(),
                             lambda: optimizer.zero_grad(set_to_none=True),
                             share, release)
            count.update(splits=made.splits, lost=made.skipped, nan=made.nan)
            if made.loss is not None:
                count.update(loss=made.loss, n=1)
            n += 1
            if n % args.accum or not has_gradient(model):
                continue
            for group in optimizer.param_groups:
                group["lr"] = args.lr * rate_at(step, args.steps, args.warmup)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if torch.isfinite(norm):
                optimizer.step()
            else:
                count.update(nan=1)
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                values = {"train/loss": count["loss"] / max(count["n"], 1),
                          "train/lr": optimizer.param_groups[0]["lr"],
                          "train/split": count["splits"],
                          "train/lost": count["lost"],
                          "train/nan": count["nan"],
                          "speed/seconds_a_step":
                              (time.time() - began) / (step - first)}
                print(f"step {step}: " + "  ".join(
                    f"{k.split('/')[1]} {v:.4g}" for k, v in values.items()),
                    flush=True)
                tracker.log(values, step=step)
                count.clear()
                began, first = time.time(), step
            if step % args.eval_every == 0 or step >= args.steps:
                scores = look(step)
                save(out / f"step-{step}", model, processor, vocab, step,
                     scores, args.model)
                last.unlink(missing_ok=True)      # no room for two of them
                torch.save({"step": step, "optimizer": small(
                    optimizer.state_dict())}, last.with_suffix(".tmp"))
                last.with_suffix(".tmp").replace(last)
                began, first = time.time(), step
            if step >= args.steps:
                break
    tracker.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
