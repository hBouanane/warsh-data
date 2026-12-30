"""Ordinary people on their phones, as lessons for the small model.

    python train/ordinary.py --groups 500 --teacher out/teacher-model \
        --vocab out/student/vocab.json --flac flac --quran out/hafs.json \
        --out out/ordinary

Each comes with the ayah it is meant to be, and most of those looked at were
of another: recited well, and cut anywhere, but not what the label says. So
the label is not used. The large model listens, what it heard is looked for in
the whole Qur'an, and every word is held against the text at that place, as
Hafs says it:

    label    every word is there, or the model only hesitated over it: the
             text is what was said, and is the lesson; alone, where the
             model wrote something else
    teacher  a word is there with one thing in it clearly another: a mistake,
             or misheard. Of 21 such words a person listened to, 10 were
             mistakes. So neither the text nor the model is believed there:
             those words are passed over, and what the model heard of the
             others is the lesson
    dropped  it is nowhere in the Qur'an, or a word is some other word, or
             too many of them are passed over

They recite Hafs, so they are for the simple sounds (simple.py) and not for
Warsh's rules. The recordings lie in the order of the text, a hundred to a
group, so groups are taken from everywhere and not files whole: those would be
many people reciting the same few ayat. Some ayat are held out, to score on.
Stopped and started again, it carries on.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REPO = "tarteel-ai/tlog"
CLEARLY = 3.0
"""Nats by which what it wrote must fit better than the word itself before it
is taken to be what was said. Under that the large model is only unsure."""

MOST = 0.34
"""The share of its words that may be passed over."""

GRAM = 5
"""Sounds in a row that are looked up together."""


def nearest(heard: Sequence[str], text: Sequence[str]) -> tuple:
    """``(cost, first, last)``: the part of ``text`` most like ``heard``."""
    cost = np.zeros(len(text) + 1, int)          # free to begin anywhere
    came = np.arange(len(text) + 1)
    for n, t in enumerate(heard, 1):
        was, whence = cost.copy(), came.copy()
        cost[0], came[0] = n, 0
        for i, u in enumerate(text, 1):
            cost[i], came[i] = min((was[i - 1] + (t != u), whence[i - 1]),
                                   (was[i] + 1, whence[i]),
                                   (cost[i - 1] + 1, came[i - 1]))
    end = int(np.argmin(cost))
    return int(cost[end]), int(came[end]), end - 1


class Quran:
    """All of it in Hafs's simple sounds, to find what was recited in.

    Asking the phonemiser for every word takes minutes, so it is kept in the
    file ``at``: a list for each surah of its words with their forms."""

    def __init__(self, at: Optional[Path] = None, surahs=None) -> None:
        from simple import simple_words

        if surahs is None and at.exists():
            surahs = json.loads(at.read_text(encoding="utf-8"))
        elif surahs is None:
            import quranic_phonemizer as qp

            from forms import word_forms

            hafs = qp.Phonemizer(riwayah="hafs")
            surahs = [[{**w, "forms": {" ".join(k): v
                                       for k, v in w["forms"].items()}}
                       for w in word_forms(hafs, str(n))]
                      for n in range(1, 115)]
            at.write_text(json.dumps(surahs, ensure_ascii=False),
                          encoding="utf-8")
        self.words = [w for words in surahs for w in simple_words(
            [{**x, "forms": {tuple(k.split()): v
                             for k, v in x["forms"].items()}}
             for x in words])]
        self.text, self.word, self.start = [], [], []
        for n, w in enumerate(self.words):
            self.start.append(len(self.text))
            sounds = w["forms"]["join", "join"].split()
            self.text += sounds
            self.word += [n] * len(sounds)
        self.grams = collections.defaultdict(list)
        for i in range(len(self.text) - GRAM + 1):
            self.grams[tuple(self.text[i:i + GRAM])].append(i)

    def find(self, heard: Sequence[str]) -> Optional[List[dict]]:
        """The words recited, the first and last only as far as they are in
        the recording; or None if it is not recitation, or too little."""
        said = [t for t in heard if t != "|"]
        votes: collections.Counter = collections.Counter()
        for i in range(len(said) - GRAM + 1):
            places = self.grams.get(tuple(said[i:i + GRAM]), ())
            for at in places:
                # A little more for what is said in few places.
                votes[(at - i) // 8] += 1 + 1 / len(places)
        both = {k: v + votes.get(k + 1, 0) for k, v in votes.items()}
        best = None
        for k in sorted(both, key=both.get, reverse=True)[:3]:
            lo = max(0, 8 * k - 12)
            got = nearest(said, self.text[lo:8 * k + len(said) + 28])
            if best is None or got[0] < best[0]:
                best = (got[0], got[1] + lo, got[2] + lo)
        if best is None or best[0] > 0.4 * len(said) or best[2] < best[1]:
            return None
        _, first, last = best
        a, b = self.word[first], self.word[last]
        out = [{**w, "forms": dict(w["forms"]), "rule": dict(w["rule"])}
               for w in self.words[a:b + 1]]
        begun, ended = first - self.start[a], last - self.start[b] + 1
        whole = len(out[-1]["forms"]["join", "join"].split())
        # Cut short, unless what is not there is only what stopping drops.
        if heard[-1] != "|" and ended < whole:
            cut = out[-1]["forms"]["join", "join"].split()[:ended]
            out[-1]["forms"] = dict.fromkeys(out[-1]["forms"], " ".join(cut))
            out[-1]["rule"].update(last="", lips=[], on={})
        forms = out[0]["forms"]
        if begun:
            for k, v in forms.items():
                forms[k] = " ".join(v.split()[begun:])
            out[0]["rule"]["first"] = set()
            out[0]["rule"]["on"] = {
                " ".join(a.split()[begun:]): " ".join(b.split()[begun:])
                for a, b in out[0]["rule"]["on"].items()}
        else:
            fresh = forms["start", "join"].split()[:2]
            if list(said[:2]) == fresh:
                for end in ("join", "stop"):
                    forms["join", end] = forms["start", end]
        return out if all(w["forms"]["join", "join"] for w in out) else None


def wrote(probs: np.ndarray, tokens: Sequence[str]) -> List[str]:
    top = probs.argmax(-1).tolist()
    return [tokens[t - 1] for i, t in enumerate(top)
            if t and (not i or t != top[i - 1])]


def settle(probs: np.ndarray, words: Sequence[dict], tokens: Sequence[str]
           ) -> dict:
    """What a recording can teach: ``by`` is ``label``, ``teacher`` or
    ``dropped``; ``label`` the ayah in the way it was said, with its stops.

    ``probs``: probabilities of the simple sounds, a row a frame."""
    from live import ctc_score
    from simple import ways
    from whole import FAR, judge

    logs = np.log(probs + 1e-9)
    judged, heard = judge(logs, words, tokens)
    ids = {t: i + 1 for i, t in enumerate(tokens)}
    top = probs.argmax(-1)
    at = [i for i, t in enumerate(top) if t and (not i or t != top[i - 1])]
    out, label = [], []
    for w in judged:
        said, want = w["heard"].split(), w["expected"].split()
        stop = [t for t in said if t == "|"][-1:]
        kind = ""
        best = [t for t in want if t != "|"]
        off = (w["far"] or 0.0) * max(1, len(best))
        # What is still unlike it once the likeliest one mistake is allowed.
        rest = off - max(w["near"] or 0.0, 0.0)
        if (not w["sounds"] or "|" in said[:-1]
                or rest / max(1, len(best)) > FAR):
            kind = "another"
        elif off > CLEARLY:
            kind = "one thing"
        if not kind and [t for t in said if t != "|"] != best:
            # Of the ways a beginner may say it, the likeliest.
            first, after = w["sounds"][0], w["sounds"][-1] + 1
            part = logs[at[first - 1] + 1 if first else 0:
                        at[after] if after < len(at) else len(logs)]
            best = max((x for x in ways(best, w.get("rule") or {
                "first": (), "last": "", "lips": []})
                if all(t in ids for t in x)),       # some are not of the 72
                       key=lambda ts: ctc_score(part, [ids[t] for t in
                                                       ts + stop]))
        label += best + stop
        out.append({"text": w["text"], "ref": w["ref"], "heard": w["heard"],
                    "expected": " ".join(best), "near": w["near"],
                    "far": w["far"], "instead": w["instead"], "kind": kind,
                    "from": at[w["sounds"][0]] if w["sounds"] else 0,
                    "to": at[w["sounds"][-1]] if w["sounds"] else 0})
    kinds = {w["kind"] for w in out}
    many = sum(w["kind"] == "one thing" for w in out) > MOST * len(out)
    by = ("dropped" if "another" in kinds or many else
          "teacher" if "one thing" in kinds else "label")
    return {"by": by, "words": out, "heard": heard, "label": label}


def sound(data: bytes) -> Optional[np.ndarray]:
    """16 kHz, one channel, whatever it was."""
    import subprocess

    import soundfile as sf

    try:
        wave, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        wave = wave.mean(1)
        if rate != 16000:
            import soxr

            wave = soxr.resample(wave, rate, 16000)
        return wave.astype(np.float32)
    except Exception:
        got = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000",
             "-ac", "1", "-f", "f32le", "pipe:1"], input=data,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return np.frombuffer(got.stdout, "<f4") if got.stdout else None


def gather(shares: Path, out: Path) -> int:
    """Put together what several ``--share`` made; how many clips there are."""
    import shutil

    if out.exists():
        shutil.rmtree(out)
    (out / "teacher").mkdir(parents=True)
    parts = sorted(shares.glob("*/teacher/part-*.npz"))
    for n, part in enumerate(parts):
        shutil.copy(part, out / "teacher" / f"part-{n:05d}.npz")
    for name in ("clips.jsonl", "held.jsonl", "spans.jsonl", "report.jsonl",
                 "groups.txt"):
        (out / name).write_bytes(b"".join(
            f.read_bytes() for f in sorted(shares.glob(f"*/{name}"))))
    ids = [json.loads(line)["example_id"] for name in ("clips", "held")
           for line in (out / f"{name}.jsonl").open(encoding="utf-8")]
    assert len(ids) == len(set(ids)), "a recording is in it twice"
    return len(ids)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, required=True,
                        help="of a hundred recordings, spread over all the "
                             "files of the repository")
    parser.add_argument("--local", metavar="FILE",
                        help="take them from this file of it instead")
    parser.add_argument("--half", action="store_true",
                        help="hold the teacher in half precision, on a small "
                             "graphics card")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--flac", required=True)
    parser.add_argument("--quran", required=True,
                        help="where it is kept in Hafs's sounds; made if it "
                             "is not there")
    parser.add_argument("--out", required=True)
    parser.add_argument("--all", action="store_true",
                        help="keep the sound of what is dropped, to listen to")
    parser.add_argument("--held", type=float, default=0.02)
    parser.add_argument("--share", default="0/1", metavar="I/N",
                        help="do only every Nth group, beside the others: each "
                             "with a folder of its own in one folder, which "
                             "gather() then puts together")
    args = parser.parse_args(argv)

    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi, HfFileSystem
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    from simple import hafs_merger, vocabulary
    from teach import GUESSES, write_part
    from train_ctc import Vocab
    from verdict_distance import edits

    out, flac = Path(args.out), Path(args.flac) / "tlog"
    out.mkdir(parents=True, exist_ok=True)
    flac.mkdir(parents=True, exist_ok=True)
    vocab = Vocab(json.loads(Path(args.vocab).read_text(encoding="utf-8")))
    plain = vocabulary(vocab.tokens)
    merge = hafs_merger(vocab.tokens, plain)
    quran = Quran(Path(args.quran))
    if args.local:
        names = [args.local]
    else:
        names = sorted(f for f in HfApi().list_repo_files(
            REPO, repo_type="dataset") if f.startswith("data/clean-"))
        random.Random(0).shuffle(names)
    did = out / "groups.txt"
    mine, shares = map(int, args.share.split("/"))
    done = [k for f in (out.parent.glob("*/groups.txt") if shares > 1
                        else [did] if did.exists() else [])
            for k in f.read_text().split()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ears = AutoFeatureExtractor.from_pretrained(args.teacher)
    model = AutoModelForCTC.from_pretrained(args.teacher)
    model = model.half() if args.half else model.float()
    model = model.to(device).eval()
    if device == "cuda" and shares > 1:
        torch.cuda.set_per_process_memory_fraction(0.94 / shares)
    for n in range(mine, args.groups, shares):
        name, turn = names[n % len(names)], n // len(names)
        key = f"{Path(name).stem}#{turn}"
        if key in done:
            continue
        with (open(name, "rb") if args.local else
              HfFileSystem().open(f"datasets/{REPO}/{name}")) as fh:
            file = pq.ParquetFile(fh)
            order = list(range(file.num_row_groups))
            random.Random(name).shuffle(order)
            if turn >= len(order):
                continue
            table = file.read_row_group(order[turn]).to_pylist()
        why: collections.Counter = collections.Counter()
        rows, clips, asked = [], [], []
        for seen, row in enumerate(table):
            wave = sound(row["audio"]["bytes"])
            if wave is None or not 16000 <= wave.size <= 28 * 16000:
                why["too short or long"] += 1
                continue
            features = {k: v.to(device, model.dtype if v.is_floating_point()
                                else None) for k, v in ears(
                [wave], sampling_rate=16000, return_tensors="pt").items()}
            with torch.no_grad(), (torch.autocast(device, torch.bfloat16,
                                                   enabled=not args.half)
                                   if device == "cuda" else nullcontext()):
                p = model(**features).logits[0].float().softmax(-1).cpu()
            if p.isnan().any():
                why["no answer"] += 1
                continue
            some = p.numpy() @ merge
            words = quran.find(wrote(some, plain))
            if words is None:
                why["nowhere in the Qur'an"] += 1
                continue
            got = settle(some, words, plain)
            why[got["by"]] += 1
            clip = f"tlog__{Path(name).stem[6:11]}{order[turn]:02d}{seen:03d}"
            if got["by"] != "dropped" or args.all:
                sf.write(str(flac / f"{clip[6:]}.flac"), wave, 16000)
            asked.append({"id": clip, "given": row["label"], **got})
            if got["by"] == "dropped":
                continue
            best, guess = p.topk(GUESSES, -1)
            rows.append({"name": clip,
                         "ids": guess.numpy().astype(np.uint8),
                         "probs": best.numpy().astype(np.float16),
                         "at": np.zeros(0, np.int16),
                         "over": edits(got["label"], got["heard"])
                         if got["by"] == "label" else 0})
            each = wave.size / 16000 / len(some)
            clips.append({
                "example_id": clip, "segment_ids": [clip],
                "source_id": f"tlog/{clip[6:]}", "reciter_slug": "tlog",
                "surah_number": 0, "seconds": wave.size / 16000,
                # In seconds, with a little either side.
                # By the clip's own length: how often a model answers differs.
                "pass": [[round(max(0, w["from"] - 3) * each, 2),
                          round((w["to"] + 4) * each, 2)]
                         for w in got["words"] if w["kind"]],
                "by": got["by"], "ayat": sorted({
                    w["ref"].rsplit(":", 1)[0] for w in got["words"]}),
                "phonemes": " ".join(
                    got["label"] if got["by"] == "label"
                    else got["heard"])})
        if rows:
            write_part(out / "teacher", rows)
        for c in clips:
            held = any(random.Random(ref).random() < args.held
                       for ref in c["ayat"])
            if held and c["by"] != "label":
                continue                     # nothing sure to score it by
            for file, line in (
                    ("held" if held else "clips", c),
                    ("spans", {"segment_id": c["example_id"], "start_ms": 0,
                               "end_ms": round(c["seconds"] * 1000)})):
                with (out / f"{file}.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        with (out / "report.jsonl").open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n"
                          for x in asked)
        with did.open("a") as fh:
            fh.write(key + "\n")
        print(f"{key}: {dict(why)}; "
              f"{sum(c['seconds'] for c in clips) / 3600:.2f} h kept",
              flush=True)


if __name__ == "__main__":
    main()
