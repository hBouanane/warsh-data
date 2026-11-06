"""A local browser for the corpus: pick a reciter, pick what is wrong, listen.

``review`` writes a static page, which means one command, one download and one
combination of filters.  Deciding whether a reciter needs re-segmenting means
moving between their longest, their shortest and their worst-matched segments,
and then doing the same for the next reciter -- fourteen more times.  As static
pages that is forty-odd commands and a download each.

So this serves instead of writing: the manifest is held in memory, every
filter is a request against it, and audio is fetched only for the clip being
played.  Corrections are appended to a file as they are made, so closing the
tab does not lose them.

Audio comes from a tree left by ``pull`` when there is one, and from the hub
otherwise.  The difference is large enough to be worth saying out loud in the
UI: a shard is tens of megabytes because the audio is in it, and there is no
way to fetch one segment's audio alone.
"""

from __future__ import annotations

import collections
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

__all__ = ["Corpus", "KINDS", "serve"]

#: What can be wrong with a segment, and how to order the worst to the front.
#: These are the questions, not arbitrary sorts: each one has a different
#: repair, which is why they are separate views rather than one sorted list.
KINDS = {
    "long": "Longest — a missed waqf, or a reciter who genuinely does not stop",
    "short": "Shortest — usually the tail of the previous phrase",
    "worst": "Worst matched — below ~0.65 is a real disagreement; 0.90+ is "
             "usually just Hafs spelling against a Warsh label",
    "nolabel": "No label — nothing was transcribed, so nothing was aligned",
    "all": "Everything, longest first",
}

#: Only these reach the browser.  The manifest carries sample offsets and
#: paths that the UI has no use for, and 141k rows of them is memory and
#: transfer spent on nothing.
_FIELDS = ("segment_id", "reciter_slug", "source_id", "index", "surah_number",
           "start_seconds", "end_seconds", "duration_seconds",
           "asr", "label", "ayah_start", "ayah_end", "align_distance",
           "align_ok", "is_formula", "is_repeat")


def _trim(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: row.get(k) for k in _FIELDS}


@dataclass
class Corpus:
    """The manifest in memory, indexed for the queries the UI makes."""

    rows: List[Dict[str, Any]]

    def __post_init__(self) -> None:
        self.by_reciter: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for row in self.rows:
            self.by_reciter[row.get("reciter_slug") or "?"].append(row)
        self.by_id = {r["segment_id"]: r for r in self.rows}

        # Each segment's predecessor, for the merge button.  Built once: it
        # needs the whole manifest, and recomputing it per request would walk
        # 141k rows every time a filter changed.
        self.previous: Dict[str, str] = {}
        by_source: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for row in self.rows:
            if row.get("source_id") and row.get("index") is not None:
                by_source[row["source_id"]].append(row)
        for group in by_source.values():
            group.sort(key=lambda r: r["index"])
            for earlier, later in zip(group, group[1:]):
                self.previous[later["segment_id"]] = earlier["segment_id"]

    @classmethod
    def load(cls, path: Path) -> "Corpus":
        rows = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(_trim(json.loads(line)))
        return cls(rows)

    def reciters(self) -> List[Dict[str, Any]]:
        """Every reciter with the counts that say whether to look at them."""
        out = []
        for slug, group in sorted(self.by_reciter.items()):
            lengths = [r["duration_seconds"] for r in group
                       if r.get("duration_seconds") is not None]
            out.append({
                "slug": slug,
                "segments": len(group),
                "hours": round(sum(lengths) / 3600.0, 1) if lengths else 0.0,
                "over_20": sum(1 for d in lengths if d > 20),
                "holes": sum(1 for r in group
                             if (r.get("duration_seconds") or 0) > 30
                             and not r.get("label")),
                "nolabel": sum(1 for r in group if not r.get("label")),
                "poor": sum(1 for r in group
                            if r.get("asr") and r.get("label")
                            and (r.get("align_distance") or 0) >= 0.2),
            })
        return out

    def select(self, kind: str, reciter: Optional[str] = None,
               min_seconds: float = 0.0, max_seconds: Optional[float] = None,
               limit: int = 50, query: str = "",
               max_match: Optional[float] = None) -> List[Dict[str, Any]]:
        rows = self.by_reciter.get(reciter, []) if reciter else self.rows

        picked = []
        for row in rows:
            seconds = row.get("duration_seconds")
            if seconds is None or seconds < min_seconds:
                continue
            if max_seconds is not None and seconds > max_seconds:
                continue
            if query and query not in (row.get("label") or "") \
                    and query not in (row.get("asr") or "") \
                    and query not in row["segment_id"]:
                continue
            if max_match is not None:
                # "worst" is a sort, not a threshold, so for a clean reciter
                # the top of the list is still good -- and good here looks
                # alarming, because the recogniser writes Hafs orthography
                # against a Warsh label and every segment pays a small
                # constant penalty for hamza seats and alif forms. A ceiling
                # is what separates "the worst of these" from "actually bad".
                distance = row.get("align_distance")
                if distance is None or (1.0 - distance) > max_match:
                    continue
            picked.append(row)

        if kind == "long" or kind == "all":
            picked.sort(key=lambda r: -r["duration_seconds"])
        elif kind == "short":
            picked.sort(key=lambda r: r["duration_seconds"])
        elif kind == "nolabel":
            picked = [r for r in picked if not r.get("label")]
            picked.sort(key=lambda r: -r["duration_seconds"])
        elif kind == "worst":
            # Both sides must exist. An untranscribed clip scores 1.0 against
            # a real span, which would fill this view with segmentation
            # failures while showing "none" for the two texts being compared.
            picked = [r for r in picked
                      if r.get("asr") and r.get("label")
                      and r.get("align_distance") is not None]
            picked.sort(key=lambda r: -r["align_distance"])
        else:
            raise KeyError(kind)

        out = []
        for row in picked[:limit]:
            item = dict(row)
            item["previous"] = self.previous.get(row["segment_id"])
            out.append(item)
        return out
