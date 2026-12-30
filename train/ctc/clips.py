"""What there is to learn from: the sounds, and the clips with their labels."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

SAMPLE_RATE = 16000

PAUSE = "|"
"""The stop token, as the labels write it."""


@dataclass
class Vocab:
    """Phoneme to id.  Index 0 is the CTC blank, which is not a phoneme."""

    tokens: List[str]

    def __post_init__(self) -> None:
        self.ids = {t: i + 1 for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens) + 1

    def encode(self, phonemes: str) -> List[int]:
        return [self.ids[t] for t in phonemes.split() if t in self.ids]

    def decode(self, ids: Sequence[int]) -> str:
        """Collapse repeats, then drop blanks -- the CTC rule, in that order.

        Order matters: a label that legitimately holds the same phoneme twice
        in a row is separated by a blank in the alignment, so dropping blanks
        first would merge the pair into one.  This inventory avoids the case
        by giving a geminate its own token (``ll``, not ``l l``), but the
        decoder must not depend on that.
        """
        out, previous = [], None
        for i in ids:
            if i != previous and i != 0:
                out.append(self.tokens[i - 1])
            previous = i
        return " ".join(out)

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class Clip:
    example_id: str
    segment_ids: List[str]
    source_id: str
    reciter_slug: str
    seconds: float
    phonemes: str
    #: Set on an example cut off mid-phrase: how much of it to keep, and how
    #: much silence to leave after. See Example.cut_seconds.
    cut_seconds: Optional[float] = None
    tail_seconds: float = 0.0
    #: Every word end this clip may be cut at, as ``(seconds, tokens)``. The
    #: forced alignment that finds one finds them all -- 6.2 a clip -- so the
    #: loader draws a different one each epoch rather than repeating a single
    #: cut three times. Same GPU hour, six times the variety.
    cut_options: List[tuple] = field(default_factory=list)
    #: Which stored cut point this copy takes. None draws at random;
    #: set, it pins the copy to one, so k copies of a clip cut at k
    #: different words instead of colliding by chance.
    cut_pick: Optional[int] = None


def read_examples(path: Path, max_seconds: float = 30.0) -> List[Clip]:
    out = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("phonemes") or row.get("seconds", 0) > max_seconds:
                continue
            out.append(Clip(
                example_id=row["example_id"],
                segment_ids=row["segment_ids"],
                source_id=row["source_id"],
                reciter_slug=row.get("reciter_slug", "?"),
                seconds=row.get("seconds", 0.0),
                cut_seconds=row.get("cut_seconds"),
                tail_seconds=row.get("tail_seconds", 0.0),
                cut_options=[tuple(o) for o in row.get("cut_options", [])],
                phonemes=row["phonemes"],
            ))
    return out
