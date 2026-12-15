"""Turning the published corpus into something a model can train on.

Four decisions are made here, and each one exists because of a way this kind
of dataset is usually got wrong.

*Filter on the match, not on nothing.*  A segment whose transcript and chosen
label disagree badly is either misplaced or unreadable, and either way its
label is a lie the model would learn.

*Split by reciter, never by segment.*  A random split puts the same voice in
train and test, so validation measures memorisation of fifteen voices and says
nothing about the sixteenth.  The first model built here passed its own
validation and failed on its author's voice; holding out whole reciters is the
cheapest guard against repeating that.

*Join consecutive segments.*  Every clip in the corpus ends where a reciter
stopped, so a model trained on them alone learns that a pause means the end of
the audio.  Joining neighbours puts a pause in the middle, where it carries no
such promise, and costs nothing: both labels are already known.

*Keep the unlabelled rows out.*  A clip past the recogniser's window was never
transcribed, so its stored distance of 1.0 is the absence of a measurement
rather than a bad one.
"""

from __future__ import annotations

import collections
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["Example", "Split", "usable", "filter_rows", "split_by_reciter",
           "join_runs", "build_examples", "write_splits", "push_splits"]

#: Chosen over 0.80 deliberately: the 0.80-0.90 band is mostly the bootstrap
#: recogniser writing Hafs orthography against a Warsh label, which is noise in
#: the measurement rather than a wrong label -- but 0.90 still keeps 91% of the
#: corpus, and starting strict leaves room to loosen once the first model says
#: whether the extra 22 hours would have helped.
MIN_MATCH = 0.90

#: The model's input window.  Joins stop before exceeding it.
MAX_SECONDS = 30.0

#: Fixed, so two builds of the same corpus choose the same joins.
_JOIN_SEED = 20251215


@dataclass
class Example:
    """One training clip: audio to fetch, and the phonemes said in it."""

    example_id: str
    #: One or more corpus segments, in order; more than one means a join.
    segment_ids: List[str]
    source_id: str
    reciter_slug: str
    surah_number: Optional[int]
    seconds: float
    phonemes: str
    #: Word range in our reference, across the whole example.
    ref_start: Optional[int] = None
    ref_end: Optional[int] = None
    #: Where inside the clip the joins fall, in seconds from its start.  A
    #: model that only ever heard a pause at the end would learn that a pause
    #: means the end; these are the clips that teach it otherwise, and keeping
    #: the positions makes that checkable rather than assumed.
    inner_pauses: List[float] = field(default_factory=list)

    @property
    def joined(self) -> bool:
        return len(self.segment_ids) > 1

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class Split:
    name: str
    reciters: List[str]
    examples: List[Example] = field(default_factory=list)

    @property
    def hours(self) -> float:
        return sum(e.seconds for e in self.examples) / 3600.0


def usable(row: Dict[str, Any], min_match: float = MIN_MATCH) -> bool:
    """A row with a transcript, a label, and a score good enough to trust.

    Both texts are required, not just the transcript: a row with one and not
    the other was never compared, and its stored distance is the aligner's 1.0
    for an empty side.
    """
    if not row.get("asr") or not row.get("label"):
        return False
    distance = row.get("align_distance")
    if distance is None:
        return False
    return (1.0 - distance) >= min_match


def filter_rows(rows: Iterable[Dict[str, Any]],
                min_match: float = MIN_MATCH) -> List[Dict[str, Any]]:
    return [r for r in rows if usable(r, min_match)]


def split_by_reciter(rows: Sequence[Dict[str, Any]], n_holdout: int = 3,
                     holdout: Optional[Sequence[str]] = None
                     ) -> Tuple[List[str], List[str], List[str]]:
    """Choose which whole reciters are held out, as ``(train, val, test)``.

    Picked by size rather than at random, and deterministically: the held-out
    voices should be big enough that a score on them means something, and the
    same split has to come back on a later run or two experiments cannot be
    compared.  The largest are kept for training, so the holdout costs the
    least data it can.
    """
    counts = collections.Counter(r.get("reciter_slug") for r in rows)
    ordered = [slug for slug, _ in sorted(counts.items(),
                                          key=lambda kv: (-kv[1], kv[0]))]
    if holdout:
        chosen = [s for s in holdout if s in counts]
    else:
        # Taken from the middle of the size ranking: the largest are worth more
        # as training data, and the smallest are too thin to score on.
        middle = ordered[len(ordered) // 3:]
        chosen = middle[:n_holdout]

    test = chosen[: max(1, len(chosen) // 2)] if chosen else []
    val = [s for s in chosen if s not in test]
    train = [s for s in ordered if s not in chosen]
    return train, val, test


def join_runs(rows: Sequence[Dict[str, Any]], max_seconds: float = MAX_SECONDS,
              max_parts: int = 3) -> List[List[Dict[str, Any]]]:
    """Runs of consecutive segments of one recording that fit the window.

    Consecutive by ``index`` within a ``source_id``, so a run is audio that was
    adjacent in the original recording; anything else would join two unrelated
    passages and invent a transition that nobody recited.
    """
    by_source: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        if row.get("source_id") is not None and row.get("index") is not None:
            by_source[row["source_id"]].append(row)

    runs: List[List[Dict[str, Any]]] = []
    for group in by_source.values():
        group.sort(key=lambda r: r["index"])
        for i in range(len(group)):
            run = [group[i]]
            total = group[i].get("duration_seconds") or 0.0
            for j in range(i + 1, min(i + max_parts, len(group))):
                if group[j]["index"] != group[j - 1]["index"] + 1:
                    break
                nxt = group[j].get("duration_seconds") or 0.0
                if total + nxt > max_seconds:
                    break
                run.append(group[j])
                total += nxt
                runs.append(list(run))
    return runs


def _phonemes_for(index, rows: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Phonemes for a run, as one span when it is contiguous in the text.

    A single span is asked for rather than each part phonemised separately and
    concatenated, because the join between two segments is *not* a stop: the
    reciter paused but the sentence continued, so the word before the pause
    keeps its final vowel.  Phonemising the parts apart would put a pausal
    ending in the middle of the clip -- the exact error these joins exist to
    train away.

    Falls back to the fixed opening formulas, which the phonemiser's text does
    not contain: it begins al-Fatiha at ``الحمد``, so the basmala has no span
    to ask for -- neither as the isti'adha-and-basmala that precede a surah,
    nor as al-Fatiha's own first verse, which in our numbering it is.
    """
    from .phonemes import formula_phonemes

    if len(rows) == 1:
        formula = formula_phonemes(rows[0].get("label") or "")
        if formula:
            return formula

    surah = rows[0].get("surah_number")
    if surah is None:
        return None
    if any(r.get("surah_number") != surah for r in rows):
        return None
    starts = [r.get("ref_start") for r in rows]
    ends = [r.get("ref_end") for r in rows]
    if any(s is None for s in starts) or any(e is None for e in ends):
        return None
    return index.phonemes(surah, min(starts), max(ends))


def build_examples(index, rows: Sequence[Dict[str, Any]],
                   max_seconds: float = MAX_SECONDS, max_parts: int = 3,
                   joins_per_single: float = 1.0,
                   on_progress=None) -> List[Example]:
    """Single-segment examples, plus joined ones that put a pause inside.

    ``joins_per_single`` caps how many joined clips are made per single clip.
    Left uncapped the joins outnumber the singles several times over, and the
    corpus tilts towards long clips with pauses in them -- the opposite
    imbalance to the one being corrected.
    """
    out: List[Example] = []
    for row in rows:
        phonemes = _phonemes_for(index, [row])
        if not phonemes:
            continue
        out.append(Example(
            example_id=row["segment_id"],
            segment_ids=[row["segment_id"]],
            source_id=row["source_id"],
            reciter_slug=row.get("reciter_slug") or "?",
            surah_number=row.get("surah_number"),
            seconds=row.get("duration_seconds") or 0.0,
            phonemes=phonemes,
            ref_start=row.get("ref_start"),
            ref_end=row.get("ref_end"),
        ))
        if on_progress is not None and len(out) % 2000 == 0:
            on_progress(len(out))

    singles = len(out)
    budget = int(singles * joins_per_single)
    runs = join_runs(rows, max_seconds, max_parts)

    # Shuffled before the budget is applied, with a fixed seed so the set is
    # the same on a later run. Striding was tried and is wrong: the step is
    # len(runs) // budget, which is 1 whenever the budget exceeds half the
    # candidates, so it silently became "take the first N" -- and the list is
    # ordered by source, so the reciters sorting last got no joined clips at
    # all. Measured, three of twelve training voices never once heard a pause
    # mid-clip, which is the single thing these examples exist to teach.
    runs = list(runs)
    random.Random(_JOIN_SEED).shuffle(runs)
    for run in runs[:budget]:
        phonemes = _phonemes_for(index, run)
        if not phonemes:
            continue
        pauses, elapsed = [], 0.0
        for part in run[:-1]:
            elapsed += part.get("duration_seconds") or 0.0
            pauses.append(round(elapsed, 3))
        out.append(Example(
            example_id="+".join(r["segment_id"] for r in run),
            segment_ids=[r["segment_id"] for r in run],
            source_id=run[0]["source_id"],
            reciter_slug=run[0].get("reciter_slug") or "?",
            surah_number=run[0].get("surah_number"),
            seconds=round(sum(r.get("duration_seconds") or 0.0 for r in run), 3),
            phonemes=phonemes,
            ref_start=min(r["ref_start"] for r in run),
            ref_end=max(r["ref_end"] for r in run),
            inner_pauses=pauses,
        ))
    return out


def write_splits(splits: Sequence[Split], out_dir: Path) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for split in splits:
        path = out_dir / f"{split.name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for example in split.examples:
                fh.write(example.to_json() + "\n")
        written[split.name] = path
    return written


def vocabulary(examples: Iterable[Example]) -> List[str]:
    """Every phoneme seen, sorted.  The CTC blank is added by the trainer."""
    seen = set()
    for example in examples:
        seen.update(example.phonemes.split())
    return sorted(seen)

def push_splits(repo_id: str, out_dir: Path, token: Optional[str] = None,
                private: bool = False, extra: Sequence[Path] = ()) -> str:
    """Publish the training splits as parquet, audio excluded.

    The splits are a derived artefact: thirty minutes of manifest reading,
    phonemising and joining, and nothing but text at the end of it.  Keeping
    them only on the machine that built them means paying that again after
    every Colab restart, which is the normal case rather than the exception.

    Parquet rather than the jsonl on disk: a third of the size, typed, and
    ``load_dataset`` reads it directly.  The audio is deliberately absent --
    these rows name segments in the corpus repo, and duplicating 21 GB of
    FLAC to carry a label beside it would be absurd.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd, HfApi

    out_dir = Path(out_dir)
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=private,
                    exist_ok=True)

    operations = []
    staged = out_dir / ".parquet"
    staged.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in ("train", "val", "test"):
        source = out_dir / f"{name}.jsonl"
        if not source.exists():
            continue
        rows = [json.loads(line) for line in
                source.read_text(encoding="utf-8").splitlines() if line.strip()]
        counts[name] = len(rows)
        table = pa.Table.from_pylist(rows)
        local = staged / f"{name}.parquet"
        pq.write_table(table, local, compression="zstd")
        operations.append(CommitOperationAdd(
            path_in_repo=f"data/{name}.parquet", path_or_fileobj=str(local)))

    for path in [out_dir / "vocab.json", *extra]:
        if Path(path).exists():
            operations.append(CommitOperationAdd(
                path_in_repo=Path(path).name, path_or_fileobj=str(path)))

    if not operations:
        raise FileNotFoundError(f"nothing to push from {out_dir}")

    api.upload_file(
        path_or_fileobj=_readme(repo_id, counts).encode("utf-8"),
        path_in_repo="README.md", repo_id=repo_id, repo_type="dataset",
        commit_message="Describe the splits")
    api.create_commit(
        repo_id=repo_id, repo_type="dataset", operations=operations,
        commit_message=f"Publish splits: {', '.join(f'{k} {v}' for k, v in counts.items())}")
    return f"https://huggingface.co/datasets/{repo_id}"


def _readme(repo_id: str, counts: Dict[str, int]) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in counts.items())
    return f"""---
license: cc-by-nc-4.0
task_categories:
  - automatic-speech-recognition
language:
  - ar
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.parquet
      - split: validation
        path: data/val.parquet
      - split: test
        path: data/test.parquet
---

# {repo_id}

Phoneme labels for Warsh recitation, derived from
[Haitam03/warsh-v3](https://huggingface.co/datasets/Haitam03/warsh-v3).

| split | examples |
|---|---|
{rows}

**No audio here.** Each row names one or more `segment_ids` in the corpus repo;
fetch the audio from there.

Labels are IPA from
[quranic-phonemizer](https://github.com/QUD-Technologies/quranic-phonemizer)
(MIT), riwayah `warsh`. Madd length is not encoded: `a:` is `a:` whether held
two counts or six, because that is a duration rather than an identity.

Splits hold out **whole reciters**, never random segments. Some training rows
join consecutive segments so that a pause falls inside the clip rather than
only at its end; `inner_pauses` says where.

Built with [warsh-data](https://github.com/hBouanane/warsh-data).
"""
