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
    #: Seconds of the clip to keep, for an example cut off mid-phrase. The
    #: corpus ends every clip at a waqf, so the model otherwise never hears
    #: audio that stops anywhere else -- which is what every streaming window
    #: is, and measurably where it is weakest: PER 0.033 whole against 0.063
    #: cut. None means the whole clip.
    cut_seconds: Optional[float] = None
    #: Silence to leave after the cut. With it the clip is a person stopping,
    #: and stopping with the ending still pronounced, which is incorrect
    #: reading and the one mistake the corpus holds no other example of --
    #: every stop in it is a professional's, correctly in the pausal form.
    #: Without it the clip is a window that ran out and no stop was made.
    tail_seconds: float = 0.0

    @property
    def joined(self) -> bool:
        return len(self.segment_ids) > 1

    @property
    def cut(self) -> bool:
        return self.cut_seconds is not None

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


PAUSE = "|"
"""The stop. Emitted wherever the reciter actually stopped.

Without it the model has no way to say "you did not stop here". A listener
who runs two verses together drops no letter and changes no vowel -- the
only difference is a silence that is not there -- so a checker with no stop
token calls it correct. The same token lets the model report a stop it *did*
hear, which is what distinguishes waqf from sakt: the pause is brief in both,
but waqf drops the final vowel and sakt keeps it.
"""


def _phonemes_for(index, rows: Sequence[Dict[str, Any]],
                  pause: str = PAUSE,
                  stops: Optional[Dict[str, Sequence[int]]] = None
                  ) -> Optional[str]:
    """Phonemes for a run: each part phonemised apart, joined by the stop.

    I had this backwards, and it is worth writing down why, because the
    wrong version is the more plausible one.

    I reasoned that a join is not a stop -- the reciter paused for breath but
    the sentence continued, so the word before the pause should keep its
    final vowel -- and asked for one span across the whole run. The evidence
    I cited for it was the pair ``ʃ a d i: d Q`` against ``ʃ a d i: d u w̃``,
    the pausal form against the continuous one, and I read it as showing the
    single span was right.

    It showed the opposite. These segments are cut *at* waqf: the segmenter
    found a stop there, which is why there is a boundary to join at all. The
    reciter did stop, did drop the vowel, and the audio says so. A single
    span labels that word continuous, so every joined clip taught the model
    that a pausal ending is wrong -- and a model trained on it flags the stop
    a careful reciter makes. That is the false alarm: not a defect in the
    model but a defect in the label, learned faithfully.

    So each part is phonemised separately, which gives each its pausal form
    at its own end, and the parts are joined by an explicit stop token.

    Falls back to the fixed opening formulas, which the phonemiser's text
    does not contain: it begins al-Fatiha at ``الحمد``, so the basmala has no
    span to ask for -- neither as the isti'adha-and-basmala that precede a
    surah, nor as al-Fatiha's own first verse, which in our numbering it is.
    """
    from .phonemes import formula_phonemes

    # One surah per run. Two consecutive segments can cross a surah boundary
    # in the recording, and the audio of that is real -- but the reciter says
    # the basmala between them, and the phonemiser's text does not contain it,
    # so the label would be missing a whole phrase that is plainly audible.
    # That is the error just corrected in 263 openings; not worth
    # reintroducing for the handful of joins it would add.
    surahs = {r.get("surah_number") for r in rows}
    if len(surahs) > 1:
        return None

    parts: List[str] = []
    for row in rows:
        formula = formula_phonemes(row.get("label") or "")
        if formula:
            parts.append(formula)
            continue
        surah = row.get("surah_number")
        start, end = row.get("ref_start"), row.get("ref_end")
        if surah is None or start is None or end is None:
            return None
        # A stop the reciter made inside the segment, where the mushaf marks
        # one and the reciter is one of those who follows it. The span is cut
        # there and each piece becomes a part of its own, which is what gives
        # the word before the stop its pausal form: the span query applies
        # that at the span's end, and the end is now the marked word. The
        # refs are word-level, so no new machinery is needed for this --
        # which I had wrong, having assumed spans were verse-ranged.
        bounds = [start]
        for cut in stops.get(row["segment_id"], ()) if stops else ():
            if 0 < cut < end - start:
                bounds.append(start + cut)
        bounds.append(end)

        for first, last in zip(bounds, bounds[1:]):
            got = index.phonemes(surah, first, last)
            if not got:
                return None
            parts.append(got)

    if not parts:
        return None
    # The stop goes between the parts and at the end: every one of these
    # segments was cut at a waqf, the last one included.
    return f" {pause} ".join(parts) + f" {pause}"


def build_examples(index, rows: Sequence[Dict[str, Any]],
                   max_seconds: float = MAX_SECONDS, max_parts: int = 3,
                   joins_per_single: float = 1.0,
                   on_progress=None,
                   corrections: Optional[Dict[str, Any]] = None,
                   drop_sources: Sequence[str] = ()) -> List[Example]:
    """Single-segment examples, plus joined ones that put a pause inside.

    ``joins_per_single`` caps how many joined clips are made per single clip.
    Left uncapped the joins outnumber the singles several times over, and the
    corpus tilts towards long clips with pauses in them -- the opposite
    imbalance to the one being corrected.
    """
    stops = (corrections or {}).get("stops") or {}
    out: List[Example] = []
    for row in rows:
        if corrections and dropped([row["segment_id"]], corrections,
                                   drop_sources):
            continue
        phonemes = _phonemes_for(index, [row], stops=stops)
        if not phonemes:
            continue
        if corrections:
            phonemes = apply_correction(phonemes, row["segment_id"],
                                        corrections)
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
        ids = [r["segment_id"] for r in run]
        if corrections and dropped(ids, corrections, drop_sources):
            continue
        phonemes = _phonemes_for(index, run, stops=stops)
        if not phonemes:
            continue
        if corrections:
            phonemes = apply_correction(phonemes, ids[0], corrections)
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


def vocabulary(examples: Iterable[Example], pause: str = PAUSE) -> List[str]:
    """Every phoneme seen, sorted, with the stop last.

    The CTC blank is added by the trainer, which takes index 0.

    The stop goes at the end rather than in sort order, and that is not
    cosmetic. Sorted, "|" is U+007C and lands between ``zz`` and ``ð``,
    shifting the ids of the twenty tokens after it. A model warm-started from
    a checkpoint trained before the stop existed would then have twenty
    phonemes wired to the wrong row of its output head -- no crash, no
    warning, just a run that learns badly for a reason nothing reports.

    Kept last, every id a previous vocabulary assigned stays where it was and
    the stop takes the new one, so growing the head by a row is all that a
    warm start needs. Any token added later should go the same way.
    """
    seen = set()
    for example in examples:
        seen.update(example.phonemes.split())
    seen.discard(pause)
    return sorted(seen) + [pause]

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


def load_corrections(path: Optional[Path]) -> Dict[str, Any]:
    """Verdicts from `judge`, turned into label fixes and drops.

    Three outcomes, and the third is the interesting one.

    A clip whose basmala was recited but is missing from the label gets the
    basmala prepended -- 275 of the 286 openings checked. This is a wrong
    label that no automatic filter can see: the match score strips diacritics
    and compares skeletons, so an opening missing its whole first phrase
    still scores 0.98.

    A clip where the basmala is correctly absent needs nothing.

    A clip flagged as having a stop inside it is *dropped*, not fixed. The
    flag says the label is wrong -- it reads the junction as continuous where
    the reciter stopped -- but not at which word, and a stop token put at a
    guessed position would teach a stop that is not there. Twelve clips are
    not worth the risk of inventing their labels.

    **The basmala verdict wins.** This used to check the stop flag first, and
    that was a bug rather than a preference: twelve of the thirteen flagged
    clips are the same clips marked basmala-yes, because they are surah
    openings and the stop heard inside them is the one after the basmala.
    The basmala fix already writes a stop at exactly that word --

        BASMALA | <the rest of the label> |

    -- so the flag is satisfied by the correction, and dropping the clip
    threw away a hand-made label to avoid a problem the same label solved.
    """
    out: Dict[str, Any] = {"basmala": set(), "basmala_stop": set(),
                           "drop": set(), "stops": {}}
    if not path or not Path(path).exists():
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row.get("segment_id")
        if not sid:
            continue
        if row.get("verdict") == "yes":
            out["basmala"].add(sid)
            if row.get("waqf"):
                out["basmala_stop"].add(sid)
        elif row.get("waqf"):
            out["drop"].add(sid)
    return out


STOP_MARK = "\u06d6"
"""The only waqf sign this corpus's text carries.

Checked across all 128,923 labels: of the marks in the Arabic Extended-A
block only this one is a pause sign. The others are orthography -- U+06EC the
rounded high stop on a hamzat wasl, U+06E5/E6 the small waw and yeh, U+06E2
the small high meem for ikhfa, U+06DF the silent alef -- and counting them as
stops would put a stop inside nearly every segment.
"""

#: Reciters whose stops follow the mushaf closely enough that a mark inside a
#: label is taken as a real stop and labelled as one.
STOP_FROM_MARK = ("rachid-belalya",)

#: Reciters where a mark inside a label means the segment is unreliable and
#: is dropped. Deban stops at the mark sometimes and breaks off elsewhere, so
#: no rule fits him; sheim and lharraz are held out, where a wrong label
#: costs a wrong score rather than a wrong model.
DROP_ON_MARK = ("abdelaziz-sheim", "hicham-lharraz", "ahmad-deban")


def mark_policy(rows: Iterable[Dict[str, Any]],
                corrections: Optional[Dict[str, Any]] = None,
                stop_from: Sequence[str] = STOP_FROM_MARK,
                drop_on: Sequence[str] = DROP_ON_MARK,
                mark: str = STOP_MARK) -> Dict[str, Any]:
    """Apply the per-reciter rule for a stop mark sitting *inside* a label.

    A mark at the end of a label is the ordinary case and needs no rule: the
    segment was cut there, so the label already ends with a stop. What needs
    deciding is a mark with words still to come after it, which says the
    segmenter read through a place the mushaf marks as a stop.

    Three answers, by reciter:

    * ``stop_from`` -- the mark is believed, and the label is split there, so
      the word carrying the mark takes its pausal form and a stop token
      follows it.
    * ``drop_on`` -- the mark is not trusted and the segment goes.
    * everyone else -- nothing. Hussary and Abdulbasit were checked by ear at
      229 and 110 such places and do not stop at them; a mark is where a
      stop is *allowed*, not where one was made.

    Hand-made basmala corrections are left alone, whichever rule a reciter is
    under: they are the only labels in the corpus somebody listened to.
    """
    # Everything the caller already decided is carried through, then added to.
    # Listing the keys by hand lost `basmala_stop` the moment it was
    # introduced: 275 openings silently became "read straight on", including
    # the twelve judged as stopped. A whole annotated field, dropped by a
    # function that had no business knowing the field names.
    out: Dict[str, Any] = {k: (set(v) if isinstance(v, set) else dict(v)
                               if isinstance(v, dict) else v)
                           for k, v in (corrections or {}).items()}
    out.setdefault("basmala", set())
    out.setdefault("basmala_stop", set())
    out.setdefault("drop", set())
    out.setdefault("stops", {})

    stop_from, drop_on = set(stop_from), set(drop_on)
    for row in rows:
        slug = row.get("reciter_slug")
        if slug not in stop_from and slug not in drop_on:
            continue
        sid = row.get("segment_id")
        if not sid or sid in out["basmala"]:
            continue
        cuts = internal_marks(row.get("label") or "", mark)
        if not cuts:
            continue
        if slug in drop_on:
            out["drop"].add(sid)
        else:
            out["stops"][sid] = cuts
    return out


def internal_marks(label: str, mark: str = STOP_MARK) -> List[int]:
    """Word offsets after which a stop mark appears, excluding the last word.

    The returned offsets are cut points: ``[3]`` means the first three words
    are one span and the rest another. A mark on the final word gives nothing
    -- that is the label ending at a stop, which every label does.
    """
    words = label.split()
    return [i + 1 for i, word in enumerate(words[:-1]) if mark in word]


def apply_correction(phonemes: str, segment_id: str,
                     corrections: Dict[str, Any], pause: str = PAUSE) -> str:
    """Prepend the basmala where it was recited but not labelled.

    With a stop after it only where the reciter made one. Both facts are in
    the annotation -- ``verdict`` says the basmala is there, ``waqf`` says he
    paused after it -- and writing a stop for all 275 was the same class of
    error as the join bug, in the other direction: the join wrote a
    continuation where a stop happened, this wrote a stop where a reciter
    carried on. Benkirane reads straight from the basmala into ``alif lam ra``.

    The basmala's own ending moves with it. Stopped it is ``... rahim``;
    joined, ``ar-rahim`` is majrur and sounds its kasra, ``... rahimi``. So
    this is not only whether to write the token.
    """
    from .phonemes import BASMALA_JOINED, BASMALA_PHONEMES

    if segment_id not in corrections.get("basmala", ()):
        return phonemes
    if segment_id in corrections.get("basmala_stop", ()):
        return f"{BASMALA_PHONEMES} {pause} {phonemes}"
    return f"{BASMALA_JOINED} {phonemes}"


def dropped(clip_ids: Sequence[str], corrections: Dict[str, Any],
            drop_sources: Sequence[str] = ()) -> bool:
    """Whether an example should be left out entirely.

    ``drop_sources`` removes whole recordings. One is needed: a recording
    filed under abdelmoujib-benkirane is in fact Aloyoon al-Koshi's voice,
    found by comparing MFCC voiceprints -- 0.568 to Koshi against 0.888 and
    up to Benkirane's own recordings, where the baseline between two
    recordings of one reciter is 0.383. Koshi is in training and Benkirane is
    the test set, so leaving it in would put a training voice in the test
    set and flatter every score measured there.
    """
    if any(sid in corrections.get("drop", ()) for sid in clip_ids):
        return True
    return any(sid.rsplit("__", 1)[0] in set(drop_sources) for sid in clip_ids)
