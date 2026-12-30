"""How many sounds are wrong."""

from __future__ import annotations

from typing import Dict

import numpy as np

from .model import _forget_capture


def per(reference: str, hypothesis: str) -> float:
    """Phoneme error rate: edit distance over phonemes, not characters.

    Character distance would count ``rˤrˤ`` as four errors where it is one
    phoneme wrong, and would make a geminate look worse than a plain letter
    for no reason.
    """
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


def evaluate(model, loader, vocab, device, limit: int = 0,
             also: int = 0) -> Dict[str, float]:
    """PER over the loader, and optionally over its first ``also`` clips.

    Both from one pass. The periodic evaluation scores a fixed slice and the
    end of an epoch scores everything, and the two are not the same
    quantity -- different clips, different mean. Ranking an epoch's
    checkpoint by the whole set against a list built from the slice compares
    numbers that were never comparable, so the slice is carried alongside
    and the choosing is done on it.
    """
    import torch

    model.eval()
    scores, seen = [], 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            features, references, _ids = batch
            features = {k: v.to(device) for k, v in features.items()}
            labels = features.pop("labels")
            logits = model(**features).logits
            predicted = logits.argmax(-1).cpu().numpy()
            for row, reference in zip(predicted, references):
                scores.append(per(reference, vocab.decode(row.tolist())))
            seen += len(references)
            if limit and seen >= limit:
                break
    _forget_capture(model)
    model.train()
    out = {"per": float(np.mean(scores)) if scores else 1.0, "clips": seen}
    if also:
        head = scores[:also]
        out["per_slice"] = float(np.mean(head)) if head else 1.0
        out["clips_slice"] = len(head)
    return out
