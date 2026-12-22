"""Pick a validation set whose labels can be trusted, and say why each clip is in it.

The validation PER this run was selected on could not be relied upon. It was
the first 2000 lines of val.jsonl -- a slice, not a sample -- and it was drawn
from two reciters who stop wherever they run out of breath, whose stops are
not always written down. A model that gets *better* at hearing a stop then
emits one where the label has none and scores worse for it, which is the
opposite of what a metric is for.

So the clips are chosen rather than taken:

  no inner pause   The corpus records where a reciter paused inside a clip.
                   A clip with none was recited in one breath, so the only
                   stop in it is the one at the end, and that one is real.

  short            Breath is the failure mode. Under a few seconds nobody
                   runs out, so a stop at the end is a stop the reciter
                   chose, not one their lungs chose.

  label checked    Every clip must end with the stop token and carry no
                   stray one inside. Asserted here rather than assumed:
                   this is the property the whole set exists to guarantee.

Joined clips are kept apart from the rest. Two consecutive clips played as
one have a stop in the middle that is known to be real -- the reciter did
stop, the corpus recorded it -- and that is the only way to test an internal
stop against a label anyone can trust. There are few of them, because the
corpus is not contiguous, so they are reported as their own number instead of
being averaged into a figure they cannot move.

    python train/build_evalset.py --data out/dataset5 --out out/evalset

Nothing here reads audio. The selection is metadata, so it can be built on a
laptop and scored later wherever the recordings are.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PAUSE = "|"


def read(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def phonemes(clip: dict) -> List[str]:
    return (clip.get("phonemes") or "").split()


def label_is_sound(clip: dict) -> Optional[str]:
    """Why this clip's label cannot be trusted, or None if it can."""
    tokens = phonemes(clip)
    if not tokens:
        return "no phonemes"
    if tokens[-1] != PAUSE:
        return "does not end with the stop"
    if PAUSE in tokens[:-1]:
        return "a stop inside the clip"
    return None


def uncovered(scored: Path, extra: int) -> Dict[str, str]:
    """Clips whose label does not cover their audio, from a scoring pass.

    The label of a segment was built by matching a transcript to the text, so
    where the transcript missed words the label missed them too -- and
    ``align_distance``, which compares those two against each other and never
    against the audio, cannot see it. Both agree; both are short of what was
    recited.

    They are found by hearing more than the label holds. Not by scoring
    badly: a clip the model simply gets wrong must stay, or the set measures
    nothing. Only length, which a wrong guess does not inflate -- CTC emits
    roughly as many tokens as it hears -- and which can be checked by eye on
    any clip the list names.

    Filtering an evaluation set with the model it will judge is circular, so
    this is kept to the one failure that is visible without trusting the
    model's opinion, the dropped clips are written down by name, and the
    score before and after is reported.
    """
    out = {}
    with scored.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            over = len(row["heard"].split()) - len(row["expected"].split())
            if over >= extra:
                out[row["segment_id"]] = (
                    f"heard {over} tokens more than the label holds")
    return out


def single_clips(rows: Sequence[dict], seconds: float) -> List[dict]:
    """Clean, short, label-checked clips, with the reason kept on each."""
    out = []
    for clip in rows:
        if clip.get("inner_pauses"):
            continue
        if clip["seconds"] > seconds:
            continue
        if label_is_sound(clip):
            continue
        out.append(dict(clip, eval_kind="single"))
    return out


def joined_runs(rows: Sequence[dict], seconds: float,
                most: int = 3) -> List[dict]:
    """Runs of consecutive clean clips, to be played as one.

    Consecutive means the corpus says so -- one clip's end is the next one's
    start in the same recording -- not merely adjacent in the file. The
    middle stops are real, which is the point: every other clip in this set
    can only test a stop at the end.
    """
    by_source: Dict[str, List[dict]] = collections.defaultdict(list)
    for clip in rows:
        by_source[clip["source_id"]].append(clip)
    for clips in by_source.values():
        clips.sort(key=lambda c: c["ref_start"])

    usable = lambda c: (not c.get("inner_pauses") and c["seconds"] <= seconds
                        and not label_is_sound(c))

    runs = []
    for clips in by_source.values():
        i = 0
        while i < len(clips):
            run = [clips[i]] if usable(clips[i]) else []
            j = i + 1
            while (run and len(run) < most and j < len(clips)
                   and usable(clips[j])
                   and clips[j]["ref_start"] == run[-1]["ref_end"]):
                run.append(clips[j])
                j += 1
            if len(run) > 1:
                runs.append(run)
                i = j
            else:
                i += 1

    out = []
    for run in runs:
        # Every clip but the last keeps its stop; the label of the whole is
        # the labels in order, stops and all. That middle stop is the thing
        # being tested.
        out.append({
            "example_id": "+".join(c["example_id"] for c in run),
            "eval_kind": f"joined-{len(run)}",
            "source_id": run[0]["source_id"],
            "reciter_slug": run[0]["reciter_slug"],
            "surah_number": run[0]["surah_number"],
            "segment_ids": [s for c in run for s in c["segment_ids"]],
            "parts": [c["example_id"] for c in run],
            "ref_start": run[0]["ref_start"],
            "ref_end": run[-1]["ref_end"],
            "seconds": round(sum(c["seconds"] for c in run), 3),
            "inner_pauses": [],
            "phonemes": " ".join(c["phonemes"] for c in run),
        })
    return out


def report(name: str, clips: Sequence[dict]) -> dict:
    by_reciter = collections.Counter(c["reciter_slug"] for c in clips)
    stops = sum(phonemes(c).count(PAUSE) for c in clips)
    tokens = sum(len(phonemes(c)) for c in clips)
    hours = sum(c["seconds"] for c in clips) / 3600
    inner = sum(1 for c in clips for i, t in enumerate(phonemes(c))
                if t == PAUSE and i != len(phonemes(c)) - 1)
    print(f"{name:14s} {len(clips):5d} clips  {hours:5.2f} h  "
          f"{stops} stop(s), {inner} of them internal  "
          f"({stops / max(1, tokens):.2%} of tokens)")
    for who, n in by_reciter.most_common():
        print(f"               {who:24s} {n:5d}")
    return {"clips": len(clips), "hours": round(hours, 3),
            "stops": stops, "internal_stops": inner,
            "tokens": tokens, "by_reciter": dict(by_reciter)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="out/dataset5",
                        help="directory holding val.jsonl")
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", default="out/evalset")
    parser.add_argument("--seconds", type=float, default=7.0,
                        help="longest clip to trust (default: 7)")
    parser.add_argument("--join-most", type=int, default=3,
                        help="longest run to join (default: 3)")
    parser.add_argument("--no-join", action="store_true")
    parser.add_argument("--scored", metavar="PATH",
                        help="a scoring pass over this set, used to drop "
                             "clips whose label does not cover their audio")
    parser.add_argument("--max-extra", type=int, default=4,
                        help="tokens heard beyond the label before a clip is "
                             "treated as uncovered (default: 4)")
    args = parser.parse_args(argv)

    rows = read(Path(args.data) / f"{args.split}.jsonl")
    print(f"{args.split}: {len(rows)} clips")

    rejected = collections.Counter()
    for clip in rows:
        if clip.get("inner_pauses"):
            rejected["paused inside"] += 1
        elif clip["seconds"] > args.seconds:
            rejected["too long to trust the stop"] += 1
        elif (why := label_is_sound(clip)):
            rejected[why] += 1
    for why, n in rejected.most_common():
        print(f"  dropped {n:5d}  {why}")
    print()

    singles = single_clips(rows, args.seconds)
    joins = [] if args.no_join else joined_runs(rows, args.seconds, args.join_most)

    dropped: Dict[str, str] = {}
    if args.scored:
        dropped = uncovered(Path(args.scored), args.max_extra)
        before = len(singles)
        singles = [c for c in singles if c["example_id"] not in dropped]
        joins = [c for c in joins
                 if not any(p in dropped for p in c.get("parts", []))]
        print(f"dropped {before - len(singles)} clip(s) whose label does not "
              f"cover their audio, named in uncovered.txt")
        print()

    summary = {"singles": report("singles", singles)}
    if joins:
        summary["joined"] = report("joined", joins)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, clips in (("eval", singles), ("eval-joined", joins)):
        if not clips:
            continue
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for clip in clips:
                handle.write(json.dumps(clip, ensure_ascii=False) + "\n")
        print(f"wrote {path}")

    if dropped:
        (out_dir / "uncovered.txt").write_text(
            "".join(f"{k}\t{v}\n" for k, v in sorted(dropped.items())),
            encoding="utf-8")
        print(f"wrote {out_dir / 'uncovered.txt'}")
        summary["dropped_uncovered"] = len(dropped)
        summary["max_extra"] = args.max_extra
    summary["built_from"] = str(Path(args.data) / f"{args.split}.jsonl")
    summary["seconds"] = args.seconds
    (out_dir / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
