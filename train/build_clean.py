"""The training set with its bad clips out, each kind of clip on its own.

    python train/build_clean.py --data out/dataset5 --out out/clean \
        --heard out/heard --suspects out/vm-backup/suspects-run3.jsonl \
        --cuts out/vm-backup/cuts.jsonl --flac D:/projects/warsh-flac

Three kinds, each with its own train, validation and test files:

    single   one breath: from where the reciter began to where he stopped
    joined   two or three of those in a row, with the real silence between
    cut      a single that may end in the middle of a phrase, where no stop is

No sound is written. Every row says which recording it comes from and where it
begins and ends, so it is cut from the published audio.

What is taken out goes to ``removed.jsonl`` with its reason:

    label does not match   the large model hears ``--least`` sounds or more
                           that differ from the label (``--heard``, from
                           teach.py: every clip) or that the label lacks
                           (``--suspects``: only clips a training run met)
    made from a bad clip   a join or a cut of one of those
    long silence           a join whose parts are over 3 s apart
    voice in the silence   a join with recitation between its parts that
                           the label does not have
    repeated               the same words of the same recording twice

``--heard`` is the full check. Without it the set is a draft, and says so in
``report.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_student import read, respell

SPLITS = {"train": "train", "val": "validation", "test": "test"}
KINDS = ("single", "joined", "cut")
PAUSE = "|"
LONGEST_GAP = 3000      # ms; the loader never plays a longer one
LOOK_FROM = 1000        # ms; shorter silences are a breath
VOICE = 0.4             # seconds of voice in a silence before it counts


def voice_between(path: Path, first: Tuple[int, int],
                  second: Tuple[int, int]) -> float:
    """Seconds of voice in the silence between two clips of a recording.

    Voice is within 12 dB of the louder fifth of the sound around it.
    """
    import soundfile as sf

    gap, end = first[1], second[0]
    begin = max(first[0], gap - 3000)
    rate = sf.info(str(path)).samplerate
    wave = sf.read(str(path), start=begin * rate // 1000,
                   stop=min(second[1], end + 3000) * rate // 1000,
                   dtype="float32", always_2d=True)[0][:, 0]
    step = int(0.04 * rate)
    wave = wave[: len(wave) // step * step].reshape(-1, step)
    loud = 20 * np.log10(np.sqrt((wave ** 2).mean(1)) + 1e-7)
    # Four frames off each side: the ends of the clips themselves ring on.
    a = (gap - begin) // 40 + 4
    b = a + (end - gap) // 40 - 8
    return float((loud[a:max(a, b)] > np.percentile(loud, 80) - 12).sum() * .04)


def heard_apart(folders: Iterable[Path]) -> Dict[str, int]:
    """How far what the large model heard is from the label, clip by clip."""
    apart: Dict[str, int] = {}
    for path in (p for f in folders for p in sorted(Path(f).glob("*.npz"))):
        with np.load(path, allow_pickle=False) as z:
            apart.update(zip(z["names"].tolist(), z["over"].tolist()))
    return apart


def bad_singles(rows: List[dict], apart: Dict[str, int],
                suspects: Dict[str, int], least: int) -> set:
    names = {r["example_id"] for r in rows if len(r["segment_ids"]) == 1}
    return {n for n in names
            if apart.get(n, 0) >= least or suspects.get(n, 0) >= least}


def why_not(row: dict, bad: set, suspects: Dict[str, int], least: int,
            spans: Dict[str, Tuple[int, int]], voiced: set) -> Optional[str]:
    parts = row["segment_ids"]
    if len(parts) == 1:
        if parts[0] in bad:
            return ("label does not match" if row["example_id"] == parts[0]
                    else "made from a bad clip")
        if suspects.get(row["example_id"], 0) >= least:
            return "label does not match"
        return None
    if bad & set(parts):
        return "made from a bad clip"
    if suspects.get(row["example_id"], 0) >= least:
        return "label does not match"
    if any(spans[b][0] - spans[a][1] > LONGEST_GAP
           for a, b in zip(parts, parts[1:])):
        return "long silence"
    return "voice in the silence" if row["example_id"] in voiced else None


def finished(row: dict, kind: str, spans, texts, checked: bool) -> dict:
    parts = row["segment_ids"]
    out = {
        "id": row["example_id"],
        "reciter": row["reciter_slug"],
        "surah": row["surah_number"],
        "recording": row["source_id"],
        "start": spans[parts[0]][0] / 1000,
        "end": spans[parts[-1]][1] / 1000,
        "seconds": round((spans[parts[-1]][1] - spans[parts[0]][0]) / 1000, 3),
        "text": " ".join(texts.get(p, "") for p in parts).strip(),
        "phonemes": row["phonemes"],
        "segment_ids": parts,
        "word_start": row["ref_start"],
        "word_end": row["ref_end"],
        "checked": checked,
    }
    if kind == "joined":
        # Where each silence lies, in seconds from the start of the clip.
        out["pauses"] = [[round(spans[a][1] / 1000 - out["start"], 3),
                          round(spans[b][0] / 1000 - out["start"], 3)]
                         for a, b in zip(parts, parts[1:])]
    if kind == "cut":
        sounds = row["phonemes"].split()
        out["cuts"] = [{"seconds": float(s), "phonemes": " ".join(sounds[:n])}
                       for s, n in row["cut_options"]]
    return out


def cut_rows(rows: List[dict], whole: Dict[str, dict]) -> List[dict]:
    """Cuts whose places still count the same sounds.

    A cut names its place by a number of sounds, and correcting a spelling
    moves the count, so the few whose label was corrected are left out.
    """
    kept = []
    for r in rows:
        was = whole.get(r["segment_ids"][0])
        if was and respell(r["phonemes"], r["surah_number"]) == r["phonemes"]:
            kept.append(r)
    return kept


def build(rows: Dict[str, List[dict]], cuts: Dict[str, List[dict]], spans,
          texts, apart, suspects, least=4, voiced=frozenset()):
    kept = {k: {s: [] for s in SPLITS.values()} for k in KINDS}
    removed = []
    for split, name in SPLITS.items():
        bad = bad_singles(rows[split], apart, suspects, least)
        seen = set()
        for r in rows[split] + cuts.get(split, []):
            kind = ("cut" if "cut_options" in r else
                    "joined" if len(r["segment_ids"]) > 1 else "single")
            r = {**r, "phonemes": respell(r["phonemes"], r["surah_number"])}
            why = why_not(r, bad, suspects, least, spans, voiced)
            same = (kind, r["source_id"], spans[r["segment_ids"][0]][0],
                    spans[r["segment_ids"][-1]][1])
            if why is None and same in seen:
                why = "repeated"
            if why:
                removed.append({"id": r["example_id"], "kind": kind,
                                "split": name, "why": why})
                continue
            seen.add(same)
            kept[kind][name].append(finished(
                r, kind, spans, texts,
                all(p in apart for p in r["segment_ids"])))
    return kept, removed


def faults(kept) -> List[str]:
    """What must never be true of the finished set."""
    found, home = [], {}
    for kind, splits in kept.items():
        for split, rows in splits.items():
            ids = [r["id"] for r in rows]
            if len(set(ids)) != len(ids):
                found.append(f"{kind}/{split}: an id is there twice")
            for r in rows:
                if home.setdefault(r["recording"], split) != split:
                    found.append(f"{r['recording']} is in two splits")
                stops = r["phonemes"].split().count(PAUSE)
                if kind == "joined" and stops < len(r["segment_ids"]):
                    found.append(f"{r['id']}: a join without its stops")
                if not r["phonemes"] or r["seconds"] <= 0:
                    found.append(f"{r['id']}: empty")
    return sorted(set(found))


def card(report: dict) -> str:
    """The dataset's page, with its numbers from what was really built."""
    here = Path(__file__).resolve().parents[1] / "cards/warsh-clean.md"
    lines = ["| kind | split | clips | hours | reciters |",
             "|---|---|---|---|---|"]
    for kind, splits in report["kept"].items():
        for split, n in splits.items():
            if n["clips"]:
                lines.append(f"| {kind} | {split} | {n['clips']:,} | "
                             f"{n['hours']:,} | {n['reciters']} |")
    gone = ["| why | single | joined | cut |", "|---|---|---|---|"]
    for why in sorted({w for k in report["removed"].values() for w in k}):
        gone.append(f"| {why} | " + " | ".join(
            f"{report['removed'][k].get(why, 0):,}" for k in KINDS) + " |")
    configs = "\n".join(
        [f"  - config_name: {k}\n    data_files:" + "".join(
            f"\n      - split: {s}\n        path: {k}/{s}.parquet"
            for s, n in v.items() if n["clips"])
         for k, v in report["kept"].items() if any(
             n["clips"] for n in v.values())])
    draft = "" if report["fully_checked"] else (
        "> **Draft.** Only part of the clips have been heard by the large "
        "model.\n> The rows with `checked: false` have not.\n")
    text = here.read_text(encoding="utf-8")
    for name, value in (("CONFIGS", configs), ("KEPT", "\n".join(lines)),
                        ("REMOVED", "\n".join(gone)), ("DRAFT", draft)):
        text = text.replace("{{" + name + "}}", value)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="out/dataset5")
    parser.add_argument("--cuts", nargs="*", default=[],
                        help="cut lists; each row goes where its recording is")
    parser.add_argument("--spans", default="out/spans.jsonl")
    parser.add_argument("--texts", default="out/singles.jsonl")
    parser.add_argument("--heard", nargs="*", default=[])
    parser.add_argument("--suspects", nargs="*", default=[])
    parser.add_argument("--flac")
    parser.add_argument("--least", type=int, default=4)
    parser.add_argument("--out", default="out/clean")
    args = parser.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(args.out)
    spans = {r["segment_id"]: (r["start_ms"], r["end_ms"])
             for r in read(Path(args.spans))}
    texts = {r["segment_id"]: r["label"] or "" for r in read(Path(args.texts))}
    rows = {s: read(Path(args.data) / f"{s}.jsonl") for s in SPLITS}
    apart = heard_apart(args.heard)
    suspects: Dict[str, int] = {}
    for s in (s for p in args.suspects for s in read(Path(p))):
        suspects[s["id"]] = max(s["over"], suspects.get(s["id"], 0))

    whole = {s: {r["example_id"]: r for r in rows[s]} for s in SPLITS}
    all_cuts = [r for p in args.cuts for r in read(Path(p))]
    cuts = {s: cut_rows(all_cuts, whole[s]) for s in SPLITS}

    # Listen to the long silences, where the recording is here to listen to.
    ask, absent = [], set()
    for r in (r for s in SPLITS for r in rows[s]):
        for a, b in zip(r["segment_ids"], r["segment_ids"][1:]):
            if LOOK_FROM < spans[b][0] - spans[a][1] <= LONGEST_GAP:
                path = Path(args.flac or "") / f"{r['source_id']}.flac"
                if args.flac and path.exists():
                    ask.append((r["example_id"], path, (a, b)))
                else:
                    absent.add(r["example_id"])
    pairs = sorted({(p, ab) for _, p, ab in ask}, key=str)
    with ThreadPoolExecutor(6) as pool:
        voice = dict(zip(pairs, pool.map(
            lambda t: voice_between(t[0], spans[t[1][0]], spans[t[1][1]]),
            pairs)))
    voiced = {i for i, p, ab in ask if voice[p, ab] > VOICE}

    kept, removed = build(rows, cuts, spans, texts, apart, suspects,
                          args.least, voiced)
    wrong = faults(kept)
    if wrong:
        print("\n".join(wrong[:20]))
        return 1

    report = {
        "fully_checked": all(r["checked"] for k in kept.values()
                             for v in k.values() for r in v),
        "silences_listened_to": len(pairs),
        "joins_with_a_silence_not_listened_to": len(absent),
        "removed": {k: dict(collections.Counter(
            r["why"] for r in removed if r["kind"] == k)) for k in KINDS},
        "kept": {k: {s: {"clips": len(v),
                         "hours": round(sum(r["seconds"] for r in v) / 3600, 1),
                         "reciters": len({r["reciter"] for r in v}),
                         "checked": sum(r["checked"] for r in v)}
                     for s, v in kept[k].items()} for k in KINDS},
    }
    for kind, splits in kept.items():
        (out / kind).mkdir(parents=True, exist_ok=True)
        for split, v in splits.items():
            path = out / kind / f"{split}.parquet"
            if v:
                pq.write_table(pa.Table.from_pylist(v), path,
                               compression="zstd")
            elif path.exists():
                path.unlink()
    with (out / "removed.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in removed)
    (out / "vocab.json").write_text(
        (Path(args.data) / "vocab.json").read_text(encoding="utf-8"),
        encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=1),
                                     encoding="utf-8")
    (out / "README.md").write_text(card(report), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
