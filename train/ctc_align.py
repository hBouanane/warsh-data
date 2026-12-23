"""Where in a clip each sound of its label is said."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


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
