"""Where a training clip may stop in the middle of a phrase.

Every clip in the corpus ends at a waqf, because that is where the segmenter
cut, so the model has never heard audio that stops anywhere else -- and that
is what every streaming window is. Measured on the trained model: PER 0.033
on whole clips against 0.063 on cut ones, from nothing but where the audio
ends.

Only positions are written here. The audio is cut at load time, and the
loader draws one of a clip's safe word ends per epoch and decides there
whether silence follows it:

  With silence, sound then nothing is a person stopping -- and stopping with
  the word's ending still pronounced, which is waqf on a sounded vowel and
  incorrect reading. The label carries the words with their vowels and then
  the stop token. These are the only examples in 371 hours of a *wrong* stop;
  every other stop in the corpus is a professional's, taken correctly in the
  pausal form, so the model has had no way to recognise the mistake a learner
  actually makes.

  Without silence the clip is a window that ran out. Nothing followed, no
  stop was made, and the retained audio proves it -- the final vowel is
  articulated into a word that is no longer there. No stop token.

A cut point is only offered at a word end the rule allows: not where ikhfa,
iqlab or an idgham reaches into the word being removed, because there the
retained audio keeps the articulation of a word the label no longer has.

The alignment is of the known label, never of what the model heard -- a
pseudo-label's mistakes would compound into the next model -- and it is
batched, because the forward pass is the whole cost and one clip at a time
leaves a 24 GB card idle. Clips are grouped by length first: a batch is padded
to its longest member and attention is quadratic in length.
"""
import collections
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, "src")
sys.path.insert(0, "train")

import openend as O
from predict import load_model
from warshdata.phonemes import PhonemeIndex

# Where the labels are, which is not the same place on every machine: the
# machine that builds them has out/dataset5, the machine that trains has
# whatever pull-dataset wrote to. Hardcoding the first meant the cloud run
# looked for spans.jsonl in a directory that does not exist there, reported
# it could not place a cut, and training went ahead with none.
DATA = Path(os.environ.get("WARSH_DATA", "out/dataset5"))
OUT = DATA / "cuts.jsonl"
SOURCES = Path(os.environ.get("WARSH_FLAC", "D:/projects/warsh-flac"))
WANTED = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 8
TAIL = (0.25, 0.9)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    data = DATA
    # Beside the labels on a fresh machine, in out/ on the one that built
    # them. Reading only the first was a FileNotFoundError on whichever
    # machine was not the one it was written for.
    where = next((q for q in (data / "spans.jsonl", Path("out/spans.jsonl"))
                  if q.exists()), None)
    if where is None:
        print("no spans.jsonl: cannot place a cut without it", file=sys.stderr)
        return 1
    spans = {}
    for line in open(where, encoding="utf-8"):
        row = json.loads(line)
        spans[row["segment_id"]] = (row["start_ms"], row["end_ms"])

    rows = []
    for line in open(data / "train.jsonl", encoding="utf-8"):
        row = json.loads(line)
        # Singles only. A joined clip already has a pause inside it, and
        # cutting one would ask two questions of the same example.
        if len(row["segment_ids"]) == 1 and row["segment_ids"][0] in spans:
            rows.append(row)
    random.Random(11).shuffle(rows)
    print(f"{len(rows):,} single clips to choose from, want {WANTED:,}",
          flush=True)

    cached = next((q for q in (data / "phoneme_index.json",
                               Path("out/phoneme_index.json")) if q.exists()),
                  None)
    if cached is None:
        print("no phoneme_index.json beside the labels or in out/",
              file=sys.stderr)
        return 1
    index = PhonemeIndex.load(cached)

    model, vocab, extractor = load_model("Haitam03/warsh-ctc-v1")
    model.to(DEVICE)
    print(f"model on {DEVICE}, batches of {BATCH}", flush=True)

    skipped: dict = collections.Counter()
    made, looked = [], 0
    started = time.time()
    pending: list = []

    def flush(batch):
        """Align a batch and write whatever it yields."""
        if not batch:
            return
        got = O.token_spans_batch(model, vocab, extractor,
                                  [b["wave"] for b in batch],
                                  [b["row"]["phonemes"] for b in batch], DEVICE)
        for item, spans_t in zip(batch, got):
            if not spans_t:
                skipped["no alignment"] += 1
                continue
            safe = [i for i in item["ends"] if i not in item["fused"]]
            picks = [i for i in O.candidates(spans_t, ends=safe)
                     if i in set(safe)]
            if not picks:
                skipped["nowhere to cut"] += 1
                continue

            longest = item["wave"].size / 16000 - 0.2
            options = []
            for at in sorted(picks):
                seam = (spans_t[at + 1][1] if at + 1 < len(spans_t)
                        else spans_t[at][2]) + O.MARGIN
                if 1.2 <= seam <= longest:
                    options.append([round(seam, 3), at + 1])
            if not options:
                skipped["too short"] += 1
                continue

            out = dict(item["row"])
            out["example_id"] = f"{item['row']['example_id']}__cut"
            out["seconds"] = round(max(o[0] for o in options) + TAIL[1], 3)
            out["phonemes"] = " ".join(t for t, _, _ in spans_t)
            out["cut_options"] = options
            out["inner_pauses"] = []
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            made.append(out)

    with OUT.open("w", encoding="utf-8") as fh:
        for row in rows:
            if len(made) >= WANTED:
                break
            looked += 1
            sid = row["segment_ids"][0]
            # From the label row itself. It carries source_id, surah_number
            # and the word range, and the machine that trains has no
            # singles.jsonl -- reading one was a crash waiting for the first
            # cloud run.
            info = row
            slug, name = info["source_id"].split("/")[-2:]
            source = SOURCES / slug / f"{name}.flac"
            if not source.exists():
                skipped["no recording"] += 1
                continue
            smap = index.maps.get(info["surah_number"])
            span = smap.span(info["ref_start"], info["ref_end"]) if smap else None
            if not span:
                skipped["no span query"] += 1
                continue
            try:
                ends, fused = O.word_boundaries(span)
            except Exception:
                skipped["phonemiser"] += 1
                continue

            start_ms, end_ms = spans[sid]
            try:
                wave, _ = sf.read(
                    source, dtype="float32",
                    start=int(start_ms / 1000 * 16000),
                    frames=int((end_ms - start_ms) / 1000 * 16000))
            except Exception:
                skipped["unreadable"] += 1
                continue
            wave = np.asarray(wave, dtype=np.float32).reshape(-1)
            if wave.size < 16000:
                skipped["too short"] += 1
                continue

            pending.append({"row": row, "wave": wave, "ends": ends,
                            "fused": fused})
            if len(pending) >= BATCH:
                # Grouped by length, so a batch is not padded to a clip twice
                # the size of the rest of it.
                pending.sort(key=lambda b: b["wave"].size)
                flush(pending)
                pending = []
                if len(made) and len(made) % 500 < BATCH:
                    rate = (time.time() - started) / max(len(made), 1)
                    print(f"  {len(made):,} clips from {looked:,} looked at "
                          f"({rate*1000:.0f} ms each, "
                          f"~{rate*(WANTED-len(made))/60:.0f} min left)",
                          flush=True)
        flush(pending)

    points = sum(len(m["cut_options"]) for m in made)
    print(f"\n{len(made):,} clips -> {OUT}")
    print(f"  {points:,} cut points between them, "
          f"{points/max(len(made),1):.1f} a clip -- the loader draws one per "
          f"epoch, with silence after it half the time")
    print(f"  from {looked:,} clips looked at; skipped: {dict(skipped)}")
    print(f"  in {(time.time()-started)/60:.0f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
