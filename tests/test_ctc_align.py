"""Each token of a label is found at the frame where it is said."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from ctc_align import align  # noqa: E402


def test_aligning_finds_each_token_where_it_is_said():
    p = np.full((30, 4), 0.01); p[:, 0] = 0.97
    for t, k in ((4, 1), (11, 2), (12, 2), (20, 2), (27, 3)):
        p[t] = 0.01; p[t, k] = 0.97 if t != 11 else 0.6
    assert align(np.log(p), [1, 2, 2, 3]) == [4, 12, 20, 27]


def test_a_long_label_is_aligned_to_its_end():
    ids = [1 + n % 3 for n in range(150)]
    p = np.full((320, 4), 0.01)
    p[:, 0] = 0.97
    for n, k in enumerate(ids):
        p[2 * n + 5] = 0.01
        p[2 * n + 5, k] = 0.97
    assert align(np.log(p), ids) == [2 * n + 5 for n in range(150)]
