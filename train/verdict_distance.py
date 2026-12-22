"""Edit distance between two lists of sounds."""

from typing import Sequence


def edits(want: Sequence, got: Sequence) -> int:
    row = list(range(len(got) + 1))
    for i, a in enumerate(want, 1):
        new = [i]
        for j, b in enumerate(got, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]
