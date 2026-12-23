"""Hafs recitation, for the words Warsh says another way.

In Warsh's text ``ɛ:`` is always where ``ɛ:`` is expected, so a model can
write it without hearing it, and the large one does: of Hafs reciters saying a
plain ``a:`` there, it wrote ``ɛ:`` for nearly all. Their recitation is that
same text with the other sound truly in it, by reciters we also have in Warsh,
so that not even the voice tells which to expect.

    pick    how each word of a surah goes both ways
    choose  which ayat to use, and by whom
    make    fetch them, let the teacher listen, and correct it

The teacher hears the clip as any other. Where what it wrote for a word is
Warsh's way of it, it is put back to Hafs's, in the guesses as in the label;
a clip where it differs from the text in any other way is left out.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RECITERS = {"hafs-husary": ("Husary_64kbps", "mahmoud-khalil-al-hussary"),
            "hafs-abdulbasit": ("Abdul_Basit_Murattal_64kbps",
                                "abdulbasit-abdulsamad"),
            "hafs-minshawy": ("Minshawy_Murattal_128kbps", "hafs-minshawy"),
            "hafs-basfar": ("Abdullah_Basfar_192kbps", "hafs-basfar"),
            "hafs-hudhaify": ("Hudhaify_128kbps", "hafs-hudhaify"),
            "hafs-ayyoub": ("Muhammad_Ayyoub_128kbps", "hafs-ayyoub")}
"""Where each is on everyayah.com, and who that is in our own corpus."""


# ---------------------------------------------------------------- the words

def bones(text: str) -> str:
    """The letters both spellings share, to match the two texts by."""
    letters = re.sub(r"[^\u0621-\u064a]", "", text)
    return re.sub("[اأإآٱىءئؤ]", "", letters)


def _read(phonemizer, surah: int, stops: Sequence[str] = ()):
    from forms import _analyse

    return [(ref, text, [t for t in sounds.split() if t != "|"])
            for ref, text, sounds in _analyse(phonemizer, str(surah), stops)]


def surah_words(hafs, warsh, surah: int) -> List[dict]:
    """Each ayah as Hafs counts them, its words both ways, stopped at its end."""
    ayah = lambda w: int(w[0].split(":")[1])
    h, w = _read(hafs, surah), _read(warsh, surah)
    same: Dict[int, int] = {}
    for op, a, b, c, d in difflib.SequenceMatcher(
            None, [bones(x[1]) for x in h], [bones(x[1]) for x in w],
            autojunk=False).get_opcodes():
        if b - a == d - c:
            same.update((a + i, c + i) for i in range(b - a))
    ends = [i for i in range(len(h)) if i in same
            and (i + 1 == len(h) or ayah(h[i + 1]) != ayah(h[i]))]
    h = _read(hafs, surah, [h[i][0] for i in ends])
    w = _read(warsh, surah, [w[same[i]][0] for i in ends])
    rows = collections.defaultdict(list)
    for i, x in enumerate(h):
        rows[ayah(x)].append(i)
    return [{"surah": surah, "ayah": a,
             "hafs": [h[i][2] for i in ix],
             "warsh": [w[same[i]][2] for i in ix]}
            for a, ix in rows.items() if all(i in same for i in ix)]


def tilted(row: dict) -> int:
    """Words that have ``ɛ:`` in Warsh and not in Hafs."""
    return sum("ɛ:" in w and "ɛ:" not in h
               for h, w in zip(row["hafs"], row["warsh"]))


def choose(rows: List[dict], keep_out: set, each: int, vocab: set,
           seed: int = 0, names: Sequence[str] = (), longest: int = 110,
           share: float = 1.0) -> List[dict]:
    """``each`` ayat for every one of ``names``, up to ``share`` of them with
    a tilted word. Those are read by all, if there are too few to share out;
    the others are shared out."""
    names = names or list(RECITERS)
    rng = random.Random(seed)
    fit = [r for r in rows if (r["surah"], r["ayah"]) not in keep_out
           and 8 <= sum(map(len, r["hafs"])) <= longest
           and all(t in vocab for word in r["hafs"] + r["warsh"]
                   for t in word)]
    rng.shuffle(fit)
    tilt = [r for r in fit if tilted(r)]
    rest = [r for r in fit if not tilted(r)]
    some = min(round(each * share), len(tilt))
    apart = len(tilt) >= some * len(names)
    more = each - some
    took = []
    for n, name in enumerate(names):
        mine = tilt[n * some:(n + 1) * some] if apart else tilt[:some]
        took += [{**r, "reciter": name}
                 for r in mine + rest[n * more:(n + 1) * more]]
    rng.shuffle(took)
    return took


# -------------------------------------------------------------- the teacher

def written_as(hafs: List[List[str]], warsh: List[List[str]],
               heard: Sequence[str]) -> Tuple[List[bool], int]:
    """Which words the teacher wrote Warsh's way, and the sounds by which it
    still differs once that is allowed for."""
    from verdict_distance import edits

    took = [False] * len(hafs)
    flat = lambda: [t for n, w in enumerate(hafs)
                    for t in (warsh[n] if took[n] else w)]
    best = edits(flat(), list(heard))
    for n, (h, w) in enumerate(zip(hafs, warsh)):
        if h == w:
            continue
        took[n] = True
        now = edits(flat(), list(heard))
        if now < best:
            best = now
        else:
            took[n] = False
    return took, best


def put_back(ids: np.ndarray, probs: np.ndarray, at: Sequence[int],
             hafs: List[List[str]], warsh: List[List[str]],
             took: Sequence[bool], code: Dict[str, int]):
    """The guesses with Warsh's words said Hafs's way, and when each sound of
    the Hafs label is said. ``at`` is of the label as the teacher wrote it.

    Where each has a sound, what the teacher gave the one goes to the other.
    Where Hafs has one more, there is nothing to exchange and it is written.
    """
    from swaps import exchange

    ids, probs = ids.copy(), probs.copy()
    out: List[int] = []
    k = 0
    for n, h in enumerate(hafs):
        was = warsh[n] if took[n] else h
        when = list(at[k:k + len(was)])
        k += len(was)
        if not took[n]:
            out += when
            continue
        if len(h) == len(was):
            for a, b, f in zip(was, h, when):
                if a != b:
                    near = np.arange(max(0, f - 2), min(len(ids), f + 3))
                    ids = exchange(ids, near, code[a], code[b])
            out += when
            continue
        first, last = when[0], when[-1]
        # Up to the sounds either side, which are left as they are.
        lo = max(out[-1] + 1 if out else 0, first - 2)
        hi = min(at[k] if k < len(at) else len(ids), last + 3)
        ids[lo:hi], probs[lo:hi] = 0, 0
        probs[lo:hi, 0] = 1
        spots = np.linspace(first, last, len(h)).round().astype(int).tolist()
        if len(set(spots)) < len(spots):
            return None                      # more sounds than there is room
        for t, f in zip(h, spots):
            ids[f, :2], probs[f, :2] = (code[t], 0), (0.95, 0.05)
        out += spots
    return ids, probs, out + list(at[k:])


# ----------------------------------------------------------------- commands

def pick(args) -> None:
    import quranic_phonemizer as qp

    hafs, warsh = (qp.Phonemizer(riwayah=r) for r in ("hafs", "warsh"))
    rows = []
    for surah in args.surahs:
        rows += surah_words(hafs, warsh, surah)
    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False),
                              encoding="utf-8")
    print(f"{len(rows)} ayat, {sum(map(tilted, rows))} words tilted in Warsh")


def choose_ayat(args) -> None:
    rows = [r for p in args.picked
            for r in json.loads(Path(p).read_text(encoding="utf-8"))]
    vocab = set(json.loads(Path(args.vocab).read_text(encoding="utf-8")))
    keep_out = {tuple(map(int, ref.split(":"))) for ref in
                Path(args.keep_out).read_text(encoding="utf-8").split()}
    took = choose(rows, keep_out, args.each, vocab, names=args.names,
                  longest=args.longest, share=args.share)
    if args.add_to:
        took = json.loads(Path(args.add_to).read_text(encoding="utf-8")) + took
    Path(args.out).write_text(
        "[" + ",\n".join(json.dumps(r, ensure_ascii=False,
                                    separators=(",", ":"))
                         for r in took) + "]\n", encoding="utf-8")
    print(f"{len(took)} of {len(rows)} ayat, {len(keep_out)} kept out; "
          f"{sum(map(tilted, took))} words tilted in Warsh")


def _place(row: dict, flac: Path) -> Path:
    return (flac / row["reciter"]
            / f"{row['surah']:03d}{row['ayah']:03d}.flac")


def download(rows: List[dict], flac: Path, each: int = 50, tries: int = 4,
             rest: float = 20.0) -> None:
    """Fetch what is not there yet, one file after another.

    Over one connection: the site stops answering who opens many at once.
    """
    left = [r for r in rows if not _place(r, flac).exists()]
    for attempt in range(tries):
        if attempt and left:
            time.sleep(rest)
        missed = []
        for k in range(0, len(left), each):
            some, asks = left[k:k + each], []
            for row in some:
                to = _place(row, flac)
                to.parent.mkdir(parents=True, exist_ok=True)
                asks.append(
                    f'url = "https://everyayah.com/data/'
                    f'{RECITERS[row["reciter"]][0]}/{to.stem}.mp3"\n'
                    f'output = "{to.with_suffix(".mp3").as_posix()}"\n')
            got = subprocess.run(
                ["curl", "-sS", "-f", "--connect-timeout", "10", "-m", "60",
                 "-w", "%{exitcode} %{filename_effective}\\n", "-K", "-"],
                input="".join(asks), text=True, stdout=subprocess.PIPE)
            whole = {line.split(" ", 1)[1] for line in got.stdout.splitlines()
                     if line.startswith("0 ")}
            came = [r for r in some if
                    _place(r, flac).with_suffix(".mp3").as_posix() in whole]
            with ThreadPoolExecutor(6) as pool:
                fine = list(pool.map(lambda r: _convert(r, flac), came))
            there = {id(r) for r, ok in zip(came, fine) if ok}
            missed += [r for r in some if id(r) not in there]
            print(f"downloaded {k + len(some) - len(missed)} of {len(left)}",
                  flush=True)
            if not came:          # not answering: leave it alone for a while
                missed += left[k + each:]
                break
        left = missed
    if left:
        print(f"{len(left)} could not be downloaded", flush=True)


def _convert(row: dict, flac: Path) -> bool:
    to = _place(row, flac)
    fresh, part = to.with_suffix(".mp3"), to.with_suffix(".part")
    done = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-i", str(fresh),
         "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", "-f", "flac",
         str(part)])
    fresh.unlink()
    if done.returncode:
        return False
    part.replace(to)
    return True


def _length(row: dict, flac: Path) -> Optional[int]:
    """How many milliseconds, or None if it is not there."""
    import soundfile as sf

    to = _place(row, flac)
    return round(sf.info(str(to)).frames / 16) if to.exists() else None


def make(args) -> None:
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    from ctc_align import align
    from teach import GUESSES, write_part
    from train_ctc import Vocab

    out, flac = Path(args.out), Path(args.flac)
    if (out / "clips.jsonl").exists():
        print("made already")
        return
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(args.picked).read_text(encoding="utf-8"))
    vocab = Vocab(json.loads(Path(args.vocab).read_text(encoding="utf-8")))
    code = {t: i + 1 for i, t in enumerate(vocab.tokens)}
    download(rows, flac)
    lasts = [_length(r, flac) for r in rows]
    source = {k: v for k, v in (("revision", args.revision),
                                ("subfolder", args.subfolder)) if v}
    ears = AutoFeatureExtractor.from_pretrained(args.teacher, **source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCTC.from_pretrained(args.teacher, **source)
    model = model.to(device).eval()
    why: collections.Counter = collections.Counter()
    clips, spans, heard = [], [], []
    for row, last in zip(rows, lasts):
        if last is None:
            why["not fetched"] += 1
            continue
        name = f"{row['surah']:03d}{row['ayah']:03d}"
        wave, _ = sf.read(str(flac / row["reciter"] / f"{name}.flac"),
                          dtype="float32")
        if not 1.0 <= wave.size / 16000 <= 28.0:
            why["too short or long"] += 1
            continue
        features = {k: v.to(device) for k, v in ears(
            [wave], sampling_rate=16000, return_tensors="pt").items()}
        with torch.no_grad(), (torch.autocast(device, torch.bfloat16)
                               if device == "cuda" else nullcontext()):
            p = model(**features).logits[0].float().softmax(-1).cpu()
        top = p.argmax(-1).tolist()
        wrote = [vocab.tokens[t - 1] for i, t in enumerate(top)
                 if t and (not i or t != top[i - 1])]
        while wrote and wrote[-1] == "|":
            wrote.pop()
        if "|" in wrote:
            why["stopped inside"] += 1       # and words change at a stop
            continue
        took, over = written_as(row["hafs"], row["warsh"], wrote)
        if over > args.over:
            why["differs from the text"] += 1
            continue
        label = [t for n, w in enumerate(row["hafs"])
                 for t in (row["warsh"][n] if took[n] else w)] + ["|"]
        at = align(p.clamp_min(1e-9).log().numpy().astype("f8"),
                   [code[t] for t in label])
        if at is None:
            why["no room for the label"] += 1
            continue
        best, ids = p.topk(GUESSES, -1)
        fixed = put_back(ids.numpy(), best.numpy(), at, row["hafs"],
                         row["warsh"], took, code)
        if fixed is None:
            why["no room for the label"] += 1
            continue
        ids, best, at = fixed
        clip = f"{row['reciter']}__{name}"
        clips.append({
            "example_id": clip, "segment_ids": [clip],
            "source_id": f"{row['reciter']}/{name}",
            "reciter_slug": RECITERS[row["reciter"]][1],
            "surah_number": row["surah"], "seconds": last / 1000,
            "phonemes": " ".join([t for w in row["hafs"] for t in w] + ["|"])})
        spans.append({"segment_id": clip, "start_ms": 0, "end_ms": last})
        heard.append({"name": clip, "ids": ids.astype(np.uint8),
                      "probs": best.astype(np.float16),
                      "at": np.array(at, np.int16), "over": over})
        why["kept"] += 1
        why["words put back"] += sum(took)
        why["clips with a word put back"] += any(took)
    if why["kept"] < 0.5 * len(rows):
        raise SystemExit(f"too few kept: {dict(why)}")
    write_part(out / "teacher", heard)
    for name, lines in (("spans", spans), ("clips", clips)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n"
                          for x in lines)
    print(f"{dict(why)}; {sum(c['seconds'] for c in clips) / 3600:.1f} h")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    one = sub.add_parser("pick")
    one.add_argument("--surahs", nargs="+", type=int, required=True)
    one.add_argument("--out", required=True)
    one.set_defaults(run=pick)
    mid = sub.add_parser("choose")
    mid.add_argument("--picked", nargs="+", required=True)
    mid.add_argument("--vocab", required=True)
    mid.add_argument("--keep-out", required=True,
                     help="a file of surah:ayah not to use, as Hafs "
                          "numbers them")
    mid.add_argument("--each", type=int, required=True,
                     help="ayat of each reciter")
    mid.add_argument("--out", required=True)
    mid.add_argument("--names", nargs="+", choices=list(RECITERS), default=())
    mid.add_argument("--longest", type=int, default=110, help="in sounds")
    mid.add_argument("--share", type=float, default=1.0,
                     help="the most of them that may have a tilted word")
    mid.add_argument("--add-to", help="an earlier choice, to add this to")
    mid.set_defaults(run=choose_ayat)
    two = sub.add_parser("make")
    two.add_argument("--picked", required=True)
    two.add_argument("--vocab", required=True)
    two.add_argument("--flac", required=True)
    two.add_argument("--out", required=True)
    two.add_argument("--teacher", required=True)
    two.add_argument("--revision")
    two.add_argument("--subfolder", default="")
    two.add_argument("--over", type=int, default=1,
                     help="sounds the teacher may still differ by")
    two.set_defaults(run=make)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
