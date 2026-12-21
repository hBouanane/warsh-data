"""Training clips that stop in the middle of a phrase.

Every clip in the corpus ends at a waqf, because that is where the segmenter
cut, so the model has never heard audio that stops anywhere else -- and that
is what every streaming window is. Measured on the trained model: PER 0.033
on whole clips against 0.063 on cut ones, from nothing but where the audio
ends.

Half of these are given silence after the cut and half are not, and the two
are different events rather than the same clip twice.

  With silence: sound, then nothing, is a person stopping -- and stopping
  with the word's ending still pronounced, which is waqf on a sounded vowel
  and incorrect reading. The label says so: the words up to the cut, with
  their vowels, then the stop token. These are the only examples in the whole
  corpus of a *wrong* stop; every other stop in 371 hours is a professional's,
  taken correctly in the pausal form, so the model has had no way to
  recognise the mistake a learner actually makes.

  Without silence: the clip is a window that ran out. Nothing followed, no
  stop was made, and the retained audio proves it -- the final vowel is
  articulated into a word that is no longer there. No stop token.

The cut point is chosen by forced alignment of the known label, never by
asking the model what it heard, and only at a word end the rule allows: not
where ikhfa, iqlab or an idgham reaches into the word being removed, because
there the audio keeps the articulation of a word the label no longer has.

Only the position is stored. The audio is cut at load time by ClipStore, so
nothing is written twice and the fraction can change without rebuilding.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, "train")

import openend as O
from predict import load_model
from warshdata.phonemes import PhonemeIndex

OUT = Path("out/dataset5/cuts.jsonl")
SOURCES = Path(os.environ.get("WARSH_FLAC", "D:/projects/warsh-flac"))
WANTED = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
TAIL = (0.25, 0.9)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    spans = {}
    for line in open("out/spans.jsonl", encoding="utf-8"):
        row = json.loads(line)
        spans[row["segment_id"]] = (row["start_ms"], row["end_ms"])

    rows = []
    for line in open("out/dataset5/train.jsonl", encoding="utf-8"):
        row = json.loads(line)
        # Singles only. A joined clip already has a pause inside it, and
        # cutting one would ask two questions of the same example.
        if len(row["segment_ids"]) == 1 and row["segment_ids"][0] in spans:
            rows.append(row)
    random.Random(11).shuffle(rows)
    print(f"{len(rows):,} single clips to choose from, want {WANTED:,}", flush=True)

    index = PhonemeIndex.load("out/phoneme_index.json")
    starts = {}
    for line in open("out/singles.jsonl", encoding="utf-8"):
        row = json.loads(line)
        starts[row["segment_id"]] = row

    model, vocab, extractor = load_model("Haitam03/warsh-ctc-v1")
    model.to(DEVICE)
    print(f"model on {DEVICE}", flush=True)

    import soundfile as sf
    rng = random.Random(13)
    made, looked, skipped = [], 0, {}
    started = time.time()

    with OUT.open("w", encoding="utf-8") as fh:
        for row in rows:
            if len(made) >= WANTED:
                break
            looked += 1
            sid = row["segment_ids"][0]
            meta = starts.get(sid)
            if not meta:
                skipped["no metadata"] = skipped.get("no metadata", 0) + 1
                continue
            slug, name = meta["source_id"].split("/")[-2:]
            source = SOURCES / slug / f"{name}.flac"
            if not source.exists():
                skipped["no recording"] = skipped.get("no recording", 0) + 1
                continue
            smap = index.maps.get(meta["surah_number"])
            span = smap.span(meta["ref_start"], meta["ref_end"]) if smap else None
            if not span:
                skipped["no span query"] = skipped.get("no span query", 0) + 1
                continue
            try:
                ends, fused = O.word_boundaries(span)
            except Exception:
                skipped["phonemiser"] = skipped.get("phonemiser", 0) + 1
                continue

            start_ms, end_ms = spans[sid]
            try:
                wave, _ = sf.read(
                    source, dtype="float32",
                    start=int(start_ms / 1000 * 16000),
                    frames=int((end_ms - start_ms) / 1000 * 16000))
            except Exception:
                skipped["unreadable"] = skipped.get("unreadable", 0) + 1
                continue

            spans_t = O.token_spans(model, vocab, extractor, wave, row["phonemes"],
                                    DEVICE)
            if not spans_t:
                skipped["no alignment"] = skipped.get("no alignment", 0) + 1
                continue
            safe = [i for i in ends if i not in fused]
            picks = [i for i in O.candidates(spans_t, ends=safe) if i in set(safe)]
            if not picks:
                skipped["nowhere to cut"] = skipped.get("nowhere to cut", 0) + 1
                continue

            # Every safe word end, not the best one. The alignment that finds
            # one finds them all, so the loader can stop this clip at a
            # different word each epoch -- the same GPU hour, several times
            # the variety, and the cut no longer repeats identically.
            options = []
            longest = wave.size / 16000 - 0.2
            for at in sorted(picks):
                seam = (spans_t[at + 1][1] if at + 1 < len(spans_t)
                        else spans_t[at][2]) + O.MARGIN
                if 1.2 <= seam <= longest:
                    options.append([round(seam, 3), at + 1])
            if not options:
                skipped["too short"] = skipped.get("too short", 0) + 1
                continue

            out = dict(row)
            out["example_id"] = f"{row['example_id']}__cut"
            out["seconds"] = round(max(o[0] for o in options) + TAIL[1], 3)
            out["phonemes"] = " ".join(t for t, _, _ in spans_t)
            out["cut_options"] = options
            out["inner_pauses"] = []
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            made.append(out)

            if len(made) % 500 == 0:
                rate = (time.time() - started) / len(made)
                print(f"  {len(made):,} clips from {looked:,} looked at "
                      f"({rate*1000:.0f} ms each, "
                      f"~{rate*(WANTED-len(made))/60:.0f} min left)", flush=True)

    points = sum(len(m["cut_options"]) for m in made)
    print(f"\n{len(made):,} clips -> {OUT}")
    print(f"  {points:,} cut points between them, "
          f"{points/max(len(made),1):.1f} a clip -- the loader draws one per "
          f"epoch, with silence after it half the time")
    print(f"  from {looked:,} clips looked at; skipped: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
