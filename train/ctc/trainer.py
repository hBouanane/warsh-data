"""One training run: what it is made of, and its loop."""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from tracking import Tracker

from .audio import ClipStore
from .batches import CorpusDataset, LengthBucketSampler, collate, worker_init
from .checkpoints import Checkpoints, _resume
from .clips import Clip, Vocab, read_examples
from .loss import _frame_lengths, _ratio_lengths, ctc_per_clip, heard_lengths
from .memory import BatchOutcome, fit_batch, has_gradient
from .model import (DEFAULT_MODEL, HEAD_PREFIXES, _forget_capture, build_model,
                    freeze_encoder, wants_checkpointing)
from .optim import (_autocast_dtype, _warn_if_unstable, build_optimizer,
                    build_schedule)
from .score import evaluate


def read_cuts(path: Path, max_seconds: float, repeats: int) -> List[Clip]:
    """Clips that stop mid-phrase.

    Built separately because choosing where to cut each one needs a forced
    alignment pass. Training only: they teach the model that audio can end
    anywhere, and measuring on them would mean scoring against a held-out set
    that has no such clips in it.
    """
    extra = read_examples(path, max_seconds)
    # Each cut clip stores every safe word end the aligner found, around
    # five of them. One copy uses one of those per epoch, so a short run
    # leaves most of them unseen; a copy per cut point, each pinned to a
    # different one, spends them all within the epoch instead.
    if repeats > 1:
        spread = []
        for clip in extra:
            have = max(1, len(clip.cut_options))
            picks = min(repeats, have)
            # Spread across the clip rather than taking the first few. A
            # clip with twelve safe word ends and five copies should cut
            # early, middle and late, not five times in its opening -- the
            # options are ordered by position, so the first k cluster at
            # the start and the model would see the tail of such clips
            # only in the rare epoch that drew it.
            spread += [dataclasses.replace(clip, cut_pick=i * have // picks)
                       for i in range(picks)]
        extra = spread
    stopped = sum(1 for c in extra if c.tail_seconds > 0)
    print(f"cuts : {len(extra)} clips that stop mid-phrase "
          f"({stopped} of them on a sounded ending, with the stop token)")
    if repeats > 1:
        print(f"       {repeats} copies a clip, each pinned to a "
              f"different word end", flush=True)
    return extra


class Suspects:
    """Clips the model heard more of than their label holds.

    Written at every evaluation, because the whole point is to still have the
    list if the machine disappears.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: List[dict] = []

    def add(self, clip_id: str, step: int, over: int) -> None:
        self.rows.append({"id": clip_id, "step": step, "over": over})

    def flush(self) -> int:
        if not self.rows:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        written = len(self.rows)
        self.rows.clear()
        return written


@dataclasses.dataclass
class Losses:
    """What a run lost, or nearly lost, on the way."""

    nan: int = 0              # batches with a non-finite loss
    split_batches: int = 0    # batches halved to fit; nothing lost
    skipped_clips: int = 0    # clips that would not fit even alone
    lost_windows: int = 0     # windows cleared by a failure mid-backward


class Trainer:
    """Builds everything a run needs from its options, then runs it."""

    def __init__(self, args) -> None:
        # Before torch starts the allocator, which reads it once. Length-sorted
        # batches change shape constantly, and without expandable segments the
        # cache fragments until a batch that fits in total does not fit in any
        # one free block.
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                              "expandable_segments:True")
        import torch

        self.args = args
        self.out_dir = Path(args.out)
        self.step = 0
        self.first_epoch = 0
        self.lost = Losses()
        self.warned: list = []
        self.suspects = Suspects(Path(args.suspects) if args.suspects
                                 else self.out_dir / "suspects.jsonl")
        self.clip_weight = 1.0 / (args.batch_size * args.accum)
        #: What decides an epoch's batches. Resuming mid-epoch drops a prefix
        #: of them, which lands in the right place only if they are the same.
        self.batching = {"batch_size": args.batch_size,
                         "max_batch_seconds": args.max_batch_seconds}

        self._build_data()
        self.device = ("cuda" if torch.cuda.is_available()
                       and torch.cuda.device_count() else "cpu")
        self._build_model()
        self._build_optimizer()
        self.tracker = Tracker(
            project=args.wandb, name=args.run_name,
            config={k: v for k, v in vars(args).items() if k != "wandb"},
        ).start()
        self._build_precision()
        self.checkpoints = Checkpoints(self.out_dir, keep=args.keep,
                                       repo_id=args.push, private=args.private)
        if args.resume:
            self._pick_up()
        if self.checkpoints.best:
            print(f"{len(self.checkpoints.best)} checkpoint(s) already kept, "
                  f"best PER {self.checkpoints.best_score:.4f}", flush=True)

    # --------------------------------------------------------------- building

    def _build_data(self) -> None:
        args = self.args
        data = Path(args.data)
        self.vocab = Vocab.load(data / "vocab.json")
        print(f"vocabulary: {len(self.vocab)} symbols (including the CTC blank)")

        train = read_examples(data / "train.jsonl", args.max_seconds)
        val = read_examples(data / "val.jsonl", args.max_seconds)
        cuts = data / "cuts.jsonl"
        if cuts.exists():
            train += read_cuts(cuts, args.max_seconds, args.cut_repeats)
        if args.limit:
            train = train[: args.limit]
            val = val[: max(32, args.limit // 10)]
        for name, clips in (("train", train), ("val  ", val)):
            print(f"{name}: {len(clips)} clips "
                  f"({sum(c.seconds for c in clips)/3600:.1f} h)")

        store = self._clip_store()
        self.processor = self._feature_extractor()
        self.train_set = CorpusDataset(train, store, self.vocab,
                                       augment=not args.no_augment,
                                       scramble_prob=args.scramble)
        val_set = CorpusDataset(val, store, self.vocab, augment=False,
                                scramble_prob=0.0)
        self.train_loader, self.train_sampler = self._loader(
            self.train_set, train, True)
        self.val_loader, _ = self._loader(val_set, val, False)

    def _clip_store(self) -> ClipStore:
        args = self.args
        spans, gaps = {}, {}
        if args.sources:
            for line in Path(args.spans).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    spans[row["segment_id"]] = (row["start_ms"], row["end_ms"])
            if Path(args.gaps).exists():
                gaps = json.loads(Path(args.gaps).read_text(encoding="utf-8"))
            print(f"{len(spans):,} segment positions, "
                  f"pauses measured for {len(gaps)} reciters")
        return ClipStore(args.repo, Path(args.local) if args.local else None,
                         sources=Path(args.sources) if args.sources else None,
                         spans=spans, gaps=gaps)

    def _feature_extractor(self):
        from transformers import AutoFeatureExtractor

        # A checkpoint of our own may not carry one: the trainer saved weights
        # and a vocabulary and nothing else until recently, so warm-starting
        # from warsh-ctc-v1 died here with "Can't load feature extractor". The
        # base model's is the right one anyway -- the extractor is fixed by
        # the architecture, not learned.
        try:
            return AutoFeatureExtractor.from_pretrained(self.args.model)
        except Exception:
            print(f"  (no feature extractor in {self.args.model}; "
                  f"using {DEFAULT_MODEL})")
            return AutoFeatureExtractor.from_pretrained(DEFAULT_MODEL)

    def _loader(self, dataset, clips, shuffle: bool):
        import torch
        from torch.utils.data import DataLoader

        args = self.args
        sampler = LengthBucketSampler([c.seconds for c in clips],
                                      args.batch_size, shuffle=shuffle,
                                      max_batch_seconds=args.max_batch_seconds)
        return DataLoader(
            dataset, batch_sampler=sampler, num_workers=args.workers,
            worker_init_fn=worker_init if args.workers else None,
            collate_fn=functools.partial(collate, processor=self.processor),
            pin_memory=torch.cuda.is_available()), sampler

    def _build_model(self) -> None:
        import torch

        args = self.args
        checkpointing = wants_checkpointing(args.grad_checkpointing, self.device)
        self.model = build_model(self.vocab, args.model, args.early_head_layer,
                                 checkpointing, args.freeze_feature_encoder,
                                 args.add_adapter).to(self.device)
        print(f"device: {self.device}")
        if self.device == "cuda":
            total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
            how = ("asked for" if args.grad_checkpointing is not None
                   else f"auto, {total_gb:.0f} GB card")
            print(f"gradient checkpointing: {'on' if checkpointing else 'off'} "
                  f"({how})", flush=True)

    def _build_optimizer(self) -> None:
        args = self.args
        self.steps = max(1, len(self.train_loader) // args.accum) * args.epochs
        self.optimizer = build_optimizer(self.model, args.lr, args.adam8bit)
        self.finetune_lr = args.finetune_lr if args.finetune_lr else args.lr
        self.schedule = build_schedule(
            self.optimizer, args.warmup, self.steps,
            probe_steps=args.freeze_encoder_steps,
            finetune_scale=self.finetune_lr / args.lr,
            release_warmup=args.release_warmup)
        if args.freeze_encoder_steps:
            freeze_encoder(self.model, True)
            head = [n for n, _ in self.model.named_parameters()
                    if n.startswith(HEAD_PREFIXES)]
            print(f"encoder frozen for {args.freeze_encoder_steps} step(s): "
                  f"{len(head)} head tensor(s) at {args.lr:g}, then everything "
                  f"at {self.finetune_lr:g}", flush=True)
        else:
            print(f"learning rate: {args.lr:g} on every weight", flush=True)

    def _build_precision(self) -> None:
        import torch

        amp_dtype = _autocast_dtype(self.device, self.args.precision)
        # The scaler exists for fp16's narrow range; bf16 has float32's
        # exponent and needs none, and enabling it there only costs skipped
        # steps.
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=amp_dtype is torch.float16)
        self.amp_dtype = amp_dtype
        print(f"precision: "
              f"{str(amp_dtype).split('.')[-1] if amp_dtype else 'fp32'}"
              + ("  (grad scaler on)" if self.scaler.is_enabled() else ""))

    def _pick_up(self) -> None:
        """Go on from a checkpoint, at the batch where it stopped."""
        resume = self.args.resume
        path = self.checkpoints.latest() if resume == "auto" else Path(resume)
        if not path or not (path / "trainer_state.pt").exists():
            print(f"nothing to resume from in {self.out_dir}; starting fresh",
                  flush=True)
            return
        self.step, self.first_epoch, skip = _resume(
            self.model, self.optimizer, self.schedule, self.scaler, path,
            self.device, batching=self.batching)
        # The sampler is seeded by (seed, epoch), so an epoch's batch order is
        # reproducible and a prefix can be dropped to land where the run
        # stopped. Without this a stop late in a long epoch repeats nearly all
        # of it.
        self.train_sampler.skip = skip
        print(f"resumed from {path} at step {self.step}, epoch "
              f"{self.first_epoch}, skipping {skip} batch(es) already "
              f"seen this epoch", flush=True)

    # --------------------------------------------------------------- one batch

    def _loss(self, part: Dict):
        import torch

        args = self.args
        ids = part.get("_ids")
        inputs = {k: v for k, v in part.items() if not k.startswith("_")}
        with torch.amp.autocast("cuda", dtype=self.amp_dtype,
                                enabled=self.amp_dtype is not None):
            # Labels are kept out of the model call and the loss computed
            # here instead, so it arrives one value per clip. Averaged over
            # every clip it is the same number the model would have
            # returned.
            labels = inputs.pop("labels")
            output = self.model(**inputs)
            mask = inputs.get("attention_mask")
            per_clip = ctc_per_clip(self.model, output.logits, labels, mask)

            keep = None
            if args.detect_from and self.step >= args.detect_from:
                keep = self._trusted(output.logits, labels, mask, ids)
            loss = (per_clip[keep] if keep is not None else per_clip).mean()

            if args.early_head_layer and getattr(self.model, "_captured", None):
                hidden = self.model._captured.pop("hidden", None)
                if hidden is not None:
                    early = self.model.early_head(hidden)
                    early_clip = ctc_per_clip(
                        self.model, early, labels, mask,
                        input_lengths=_ratio_lengths(early, mask))
                    early_loss = (early_clip[keep] if keep is not None
                                  else early_clip).mean()
                    loss = loss + args.early_head_weight * early_loss
        return loss

    def _trusted(self, logits, labels, mask, ids):
        """Which clips to learn from: not those heard well past their label.

        None for all of them. Notes the doubtful ones as it goes.
        """
        import torch

        heard = heard_lengths(logits, _frame_lengths(self.model, logits, mask))
        over = (heard - (labels >= 0).sum(-1)).tolist()
        for n, extra in enumerate(over):
            if extra >= self.args.detect_extra and ids:
                self.suspects.add(ids[n], self.step, int(extra))
        drop = torch.tensor([e >= self.args.detect_mask_extra for e in over],
                            device=logits.device)
        # Never mask a whole batch: a window with nothing in it steps on no
        # gradient, and a batch where every clip looks wrong is more likely
        # the model than the data.
        if bool(drop.any()) and not bool(drop.all()):
            return ~drop
        return None

    def _backward(self, loss) -> None:
        self.scaler.scale(loss).backward()
        # Checkpointing replays the layer during backward, and the hook
        # captures the replay; nothing reads it.
        _forget_capture(self.model)

    def _release(self) -> None:
        import torch

        _forget_capture(self.model)
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _learn(self, batch) -> BatchOutcome:
        """Forward and backward on one batch from the loader."""
        features, _references, clip_ids = batch
        features = {k: v.to(self.device) for k, v in features.items()}
        # Carried in the batch so a clip can still be named after fit_batch
        # halves it; split_rows slices a list the same way it slices a
        # tensor. The underscore keeps it out of the model call.
        features["_ids"] = list(clip_ids)
        outcome = fit_batch(
            features, self._loss, self._backward,
            lambda: self.optimizer.zero_grad(set_to_none=True),
            self.clip_weight, self._release)
        self._count(outcome)
        return outcome

    def _count(self, outcome: BatchOutcome) -> None:
        lost = self.lost
        if outcome.splits:
            lost.split_batches += 1
            if lost.split_batches % 50 == 1:
                print(f"  split {lost.split_batches} batch(es) to fit memory",
                      flush=True)
        if outcome.resets:
            lost.lost_windows += outcome.resets
            print(f"  out of memory during backward: cleared the "
                  f"gradient of {lost.lost_windows} accumulation window(s) "
                  f"so far", flush=True)
        if outcome.skipped:
            lost.skipped_clips += outcome.skipped
            print(f"  {lost.skipped_clips} clip(s) too long to fit even "
                  f"alone; skipped", flush=True)
            if lost.skipped_clips > self.args.max_oom:
                raise RuntimeError(
                    f"{lost.skipped_clips} clips would not fit on this card "
                    f"even one at a time (torch.cuda.OutOfMemoryError). "
                    f"Lower --max-seconds from {self.args.max_seconds}, or "
                    f"add --grad-checkpointing if it is off. --batch-size "
                    f"and --max-batch-seconds cannot help a clip alone.")
        if outcome.nan:
            # NaN. Under fp16 a clip too short for its label after
            # downsampling produces one, and the grad scaler correctly
            # skips that step -- but a single NaN in the running mean
            # makes every reported loss NaN thereafter, so the one number
            # anyone watches stops saying anything. Counted instead.
            lost.nan += 1

    def _update(self) -> None:
        """One step of the optimiser, at the end of an accumulation window."""
        import torch

        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.schedule.step()
        self.step += 1

        # Released on the step boundary, not inside the window, so no
        # accumulation window is half frozen and half not.
        if (self.args.freeze_encoder_steps
                and self.step == self.args.freeze_encoder_steps):
            moved = freeze_encoder(self.model, False)
            print(f"  step {self.step}: encoder released, {moved} tensor(s) "
                  f"now training at {self.finetune_lr:g}", flush=True)

    # ----------------------------------------------------------------- the run

    def run(self) -> int:
        self.started = time.time()
        # from_pretrained hands the model back in eval mode, and until the
        # first validation called model.train() it stayed there. That turned
        # off dropout and SpecAugment for the opening thousand steps, and with
        # them gradient checkpointing, which the library applies only in
        # training mode -- so --grad-checkpointing did nothing while the first
        # batches were running out of memory for want of it.
        self.model.train()
        for epoch in range(self.first_epoch, self.args.epochs):
            self._epoch(epoch)
            self._end_of_epoch(epoch)
        self._finish()
        return 0

    def _epoch(self, epoch: int) -> None:
        args = self.args
        self.train_set.epoch = epoch
        self.train_sampler.epoch = epoch
        running: List[float] = []
        for i, batch in enumerate(self.train_loader):
            if batch is None:
                continue
            outcome = self._learn(batch)
            if outcome.loss is not None:
                running.append(outcome.loss)
            if (i + 1) % args.accum or not has_gradient(self.model):
                # Mid-window, or the whole window failed. Stepping on no
                # gradient would still move the schedule, and under fp16 the
                # scaler refuses a step it recorded nothing for.
                continue
            self._update()
            if self.step % args.log_every == 0:
                self._report(epoch, i, running)
            if args.eval_every and self.step % args.eval_every == 0:
                self._check(epoch, i)

    def _report(self, epoch: int, i: int, running: List[float]) -> None:
        import torch

        lost = self.lost
        elapsed = time.time() - self.started
        recent = running[-200:]
        shown = f"{np.mean(recent):.3f}" if recent else "n/a"
        note = f"  ({lost.nan} nan)" if lost.nan else ""
        print(f"  epoch {epoch} step {self.step}/{self.steps}  "
              f"loss {shown}{note}  {elapsed/60:.0f}m", flush=True)
        _warn_if_unstable(self.step, lost.nan, self.amp_dtype, self.warned)
        self.tracker.log({
            "train/loss": float(np.mean(recent)) if recent else None,
            "train/nan_share": lost.nan / max(1, i + 1),
            "train/lr": self.schedule.get_last_lr()[0],
            "train/nan_batches": lost.nan,
            "train/oom_split_batches": lost.split_batches,
            "train/oom_skipped_clips": lost.skipped_clips,
            "train/oom_lost_windows": lost.lost_windows,
            "train/epoch": epoch,
            "train/gpu_gb": (torch.cuda.max_memory_allocated() / 2**30
                             if self.device == "cuda" else 0),
        }, step=self.step)

    def _save(self, epoch: int, batch: int, ranked_on: float,
              per: float) -> Optional[Path]:
        """The ranked checkpoint, if it earns a place, and always the last."""
        def write(save, score):
            return save(self.model, self.vocab, self.step, score,
                        self.optimizer, self.schedule, self.scaler, epoch,
                        batch=batch, extra={"batching": self.batching},
                        extractor=self.processor, base_model=self.args.model)

        saved = write(self.checkpoints.save, ranked_on)
        write(self.checkpoints.save_last, per)
        return saved

    def _check(self, epoch: int, i: int) -> None:
        """Measure on some validation clips, save, and publish."""
        scores = evaluate(self.model, self.val_loader, self.vocab, self.device,
                          self.args.eval_clips)
        saved = self._save(epoch, i + 1, scores["per"], scores["per"])
        kept = self.suspects.flush()
        if kept:
            print(f"  {kept} clip(s) heard longer than their label; "
                  f"appended to {self.suspects.path.name}", flush=True)
        print(f"  >> val PER {scores['per']:.4f} on {scores['clips']} clips"
              + (f"  saved {saved.name}" if saved else "")
              + "  last written", flush=True)
        self.tracker.log({"val/per": scores["per"],
                          "val/best_per": self.checkpoints.best_score},
                         step=self.step)
        # Published as the run goes, not at the end: a spot VM can vanish, a
        # restart can hit a stockout, and a crash at hour forty would
        # otherwise leave nothing on the Hub at all. Pushed whether or not the
        # score improved: "last" moved even when nothing earned a ranked slot,
        # and that is exactly the run where the ranked three are stale.
        if self.args.push:
            try:
                self._push()
            except Exception as exc:
                print(f"  (push failed: {exc})", flush=True)

    def _push(self) -> Optional[str]:
        return self.checkpoints.push(
            self.vocab, notes=f"Trained from `{self.args.model}`.")

    def _end_of_epoch(self, epoch: int) -> None:
        """Measure on every validation clip, and save."""
        scores = evaluate(self.model, self.val_loader, self.vocab, self.device,
                          also=self.args.eval_clips)
        # Ranked on the slice, which is what every other checkpoint in the
        # list was ranked on. The number over the whole set is the one worth
        # reading, and it is reported rather than compared.
        ranked_on = scores.get("per_slice", scores["per"])
        # The epoch is finished, so the next one starts from its beginning.
        saved = self._save(epoch + 1, 0, ranked_on, scores["per"])
        # The clips noted since the last measurement would otherwise be lost
        # with a run that ends here.
        self.suspects.flush()
        print(f"epoch {epoch} done: val PER {scores['per']:.4f} on all "
              f"{scores['clips']} clips, {ranked_on:.4f} on the "
              f"{scores.get('clips_slice', 0)} it is ranked by"
              + (f"  saved {saved.name}" if saved else "")
              + "  last written", flush=True)
        self.tracker.log({"val/per_full": scores["per"], "val/epoch": epoch},
                         step=self.step)

    def _finish(self) -> None:
        lost, kept = self.lost, self.checkpoints
        print("")
        if lost.split_batches:
            print(f"split {lost.split_batches} batch(es) to fit memory; their "
                  f"clips all trained")
        if lost.skipped_clips:
            print(f"skipped {lost.skipped_clips} clip(s) too long to fit even "
                  f"alone")
        if lost.lost_windows:
            print(f"cleared {lost.lost_windows} accumulation window(s) after "
                  f"running out of memory mid-backward")
        if lost.nan:
            print(f"{lost.nan} batch(es) gave a non-finite loss and were "
                  f"skipped by the grad scaler")
        print(f"kept {len(kept.best)} checkpoint(s) in {self.out_dir}:")
        for score, _at, path in kept.best:
            print(f"  {path.name}   val PER {score:.4f}")
        tail = self.out_dir / "last"
        if (tail / "model.safetensors").exists():
            print(f"  last         step {kept._step_of(tail)} "
                  f"(unranked, where the run finished)")

        self.tracker.summary({"best_per": kept.best_score,
                              "nan_batches": lost.nan,
                              "oom_split_batches": lost.split_batches,
                              "oom_skipped_clips": lost.skipped_clips,
                              "oom_lost_windows": lost.lost_windows})
        if self.args.push:
            url = self._push()
            print(f"pushed best to {url}")
            self.tracker.summary({"model": url})
        self.tracker.finish()
