"""Fitting a batch on the card by halving it, so no long clip is lost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


def split_rows(features: Dict, lo: int, hi: int) -> Dict:
    """Rows ``lo:hi`` of a padded batch, trimmed to their own longest.

    Batches are length-sorted, so the shorter half of a split is padded out
    to the longer half's width; trimming gives that memory back, which is the
    whole reason for the split. Only along a mask, since without one there is
    no telling padding from silence.
    """
    part = {k: v[lo:hi] for k, v in features.items()}
    mask = part.get("attention_mask")
    if mask is not None and mask.dim() == 2:
        width = int(mask.sum(-1).max())
        if 0 < width < mask.shape[1]:
            for key in ("attention_mask", "input_features", "input_values"):
                if key in part:
                    part[key] = part[key][:, :width]
    labels = part.get("labels")
    if labels is not None and labels.dim() == 2:
        width = max(1, int((labels >= 0).sum(-1).max()))
        part["labels"] = labels[:, :width]
    return part


@dataclass
class BatchOutcome:
    """What became of one batch from the loader."""

    loss: Optional[float] = None   # mean over the clips that trained
    clips: int = 0                 # clips that trained
    skipped: int = 0               # clips that did not fit even alone
    splits: int = 0                # times a batch or part was halved
    resets: int = 0                # out of memory mid-backward: window lost
    nan: bool = False


def fit_batch(features: Dict, compute_loss, backward, zero_grad,
              clip_weight: float, release=None) -> BatchOutcome:
    """Forward and backward one batch, halving it until it fits.

    Skipping a batch that runs out of memory loses its clips for the epoch,
    and since batches are length-sorted the batches that do not fit are the
    long recitations -- so skipping is a silent filter on exactly the data
    that is hardest to get right. Halving keeps them: the two halves cost
    two smaller passes and hold no more memory than either alone. Only a
    clip that will not fit by itself is dropped.

    The loss of each part is weighted by its share of clips,
    ``clip_weight * n``, with ``clip_weight = 1 / (batch_size * accum)``.
    For a full batch that is the familiar ``loss / accum``; for halves it sums
    to the same gradient the whole batch would have given, so splitting
    changes the arithmetic and not the training.

    Out of memory in the *forward* pass costs nothing: no gradient has been
    touched. In the *backward* pass some parameters already hold part of this
    batch's gradient and there is no telling which, so the accumulated
    gradient is cleared rather than double-counted. That loses the earlier
    batches of the accumulation window, which is why it is counted
    separately; a card set up with checkpointing should rarely see one.
    """
    import torch

    outcome = BatchOutcome()
    total = 0.0

    def attempt(part: Dict) -> None:
        nonlocal total
        n = int(part["labels"].shape[0])
        loss, in_backward, failed = None, False, False
        try:
            loss = compute_loss(part)
            in_backward = True
            backward(loss * (clip_weight * n))
            value = float(loss.detach().float())
        except torch.cuda.OutOfMemoryError:
            failed = True
        # Cleaned up outside the handler: inside it the traceback still holds
        # every frame of the failed forward, activations included, and
        # emptying the cache there frees nothing.
        loss = None
        if not failed:
            if value != value:
                outcome.nan = True
            else:
                total += value * n
                outcome.clips += n
            return
        if release is not None:
            release()
        if in_backward:
            zero_grad()
            outcome.resets += 1
        if n == 1:
            outcome.skipped += 1
            return
        outcome.splits += 1
        half = n // 2
        attempt(split_rows(part, 0, half))
        attempt(split_rows(part, half, n))

    attempt(features)
    if outcome.clips:
        outcome.loss = total / outcome.clips
    return outcome


def has_gradient(model) -> bool:
    return any(p.grad is not None for p in model.parameters())
