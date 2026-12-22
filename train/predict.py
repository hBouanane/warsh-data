"""Run a checkpoint on audio and show what it heard against what was expected.

This is the first half of the error detector, and the quickest way to find out
whether a training run produced anything useful. The model transcribes
phonemes; the reference says which phonemes the text calls for; the difference
between them is the mistake.

Three ways in:

    # your own recording, against a span of the Qur'an you name
    python train/predict.py --model out/model/best --audio me.wav --ref 112:1-112:4

    # a segment from the corpus, reference looked up automatically
    python train/predict.py --model out/model/best --segment abdelaziz-sheim__112__0001

    # a sample of the held-out split, to see how a run is really doing
    python train/predict.py --model Haitam03/warsh-ctc-v1 --split val -n 10

With no reference the transcript is printed on its own, which is all you can
say about audio whose text you have not named.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_ctc import SAMPLE_RATE, Vocab, per  # noqa: E402


def load_model(source: str):
    """A local checkpoint directory or a Hub repo id, with its vocabulary.

    The vocabulary travels with the weights because the two are meaningless
    apart: a phoneme is an index into whatever list was used at training
    time, and reading a checkpoint against a different list would decode to
    plausible nonsense rather than fail.
    """
    from transformers import AutoFeatureExtractor, AutoModelForCTC

    path = Path(source)
    if path.is_dir():
        vocab_file = path / "vocab.json"
    else:
        from huggingface_hub import hf_hub_download

        vocab_file = Path(hf_hub_download(source, "vocab.json"))

    vocab = Vocab(json.loads(Path(vocab_file).read_text(encoding="utf-8")))
    model = AutoModelForCTC.from_pretrained(source)
    model.eval()

    # Newer checkpoints carry their own extractor. Older ones do not, and
    # config._name_or_path then points at the checkpoint itself rather than
    # at the base model -- so the base is read from metrics.json, which the
    # trainer records for exactly this.
    try:
        extractor = AutoFeatureExtractor.from_pretrained(source)
    except Exception:
        base = ""
        if path.is_dir() and (path / "metrics.json").exists():
            base = json.loads(
                (path / "metrics.json").read_text(encoding="utf-8")
            ).get("base_model", "")
        base = base or "facebook/w2v-bert-2.0"
        print(f"  (no extractor in the checkpoint; using {base})")
        extractor = AutoFeatureExtractor.from_pretrained(base)
    return model, vocab, extractor


def read_audio(path: Path) -> np.ndarray:
    """Mono 16 kHz float32, whatever came in.

    soundfile covers WAV, FLAC and OGG and stops there. A browser's
    MediaRecorder hands back WebM, a phone hands back m4a, and neither
    opens -- so anything soundfile refuses goes through ffmpeg, which also
    does the resampling and the downmix in the same pass.
    """
    import soundfile as sf

    try:
        wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
    except Exception:
        return _decode_with_ffmpeg(path)

    if rate != SAMPLE_RATE:
        target = int(wave.size / rate * SAMPLE_RATE)
        wave = np.interp(np.linspace(0, wave.size - 1, target),
                         np.arange(wave.size), wave).astype(np.float32)
    return wave.astype(np.float32)


def _decode_with_ffmpeg(path: Path) -> np.ndarray:
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            f"cannot read {path.name}: soundfile does not know the format and "
            f"ffmpeg is not installed. Install ffmpeg, or record as WAV.")
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(path),
         "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "pipe:1"],
        capture_output=True, timeout=120)
    if out.returncode != 0 or not out.stdout:
        detail = (out.stderr or b"").decode("utf-8", "replace")[:200]
        raise RuntimeError(f"ffmpeg could not decode {path.name}: {detail}")
    return np.frombuffer(out.stdout, dtype="<i2").astype(np.float32) / 32767.0


def transcribe(model, vocab: Vocab, extractor, wave: np.ndarray,
               device: str = "cpu") -> str:
    return transcribe_timed(model, vocab, extractor, wave, device)[0]


def _logits(model, features, device: str):
    """The winning token per frame, on one device."""
    import torch

    # The model may be held at half precision to leave room for others.
    dtype = next((p.dtype for p in model.parameters()), torch.float32) \
        if hasattr(model, "parameters") else torch.float32
    moved = {k: v.to(device, dtype) if v.is_floating_point() else v.to(device)
             for k, v in features.items()}
    with torch.no_grad():
        logits = model(**moved).logits
    ids = logits.argmax(-1)[0].cpu().tolist()
    if device != "cpu":
        # Torch keeps the peak reserved after a long clip, so a server left
        # running accumulates its worst case and then refuses the next one:
        # measured on the 4 GB card, the checker was holding 3.9 GB of it
        # while idle. Releasing costs a reallocation on the next clip and
        # saves the out-of-memory that follows.
        del logits, moved
        torch.cuda.empty_cache()
    return ids


def transcribe_timed(model, vocab: Vocab, extractor, wave: np.ndarray,
                     device: str = "cpu"):
    """``(text, times)`` where times[i] is when phoneme i was heard, in seconds.

    CTC gives an alignment for free. Each output frame votes for a phoneme or
    for the blank, so the frame on which a phoneme first wins is the moment it
    was heard -- no forced alignment pass needed.

    The frame rate is measured from the output rather than assumed: this model
    stacks features and then strides, and the product of those is easy to get
    wrong by a factor of two. Dividing the clip's own length by the number of
    frames cannot be wrong.

    Falls back to the processor when the card has no room. The encoder is
    bidirectional, so attention over a clip costs its length squared: measured
    on a 4 GB Quadro T2000 the peak is 4.16 GB for twenty seconds, which does
    not fit on that card at all, and anything else holding video memory brings
    the limit lower. A checker that returns nothing is worse than one that
    takes a few seconds longer, so an out-of-memory error moves the clip to
    the processor rather than failing.
    """
    import torch

    features = extractor([wave], sampling_rate=SAMPLE_RATE,
                         return_tensors="pt")
    try:
        ids = _logits(model, features, device)
    except torch.cuda.OutOfMemoryError:
        seconds = wave.size / SAMPLE_RATE
        print(f"  (no room on the {device} for {seconds:.0f}s; using the cpu)")
        torch.cuda.empty_cache()
        dtype = next(model.parameters()).dtype
        model.to("cpu", torch.float32)
        try:
            ids = _logits(model, features, "cpu")
        finally:
            try:
                model.to(device, dtype)
            except Exception:
                pass

    seconds_per_frame = (wave.size / SAMPLE_RATE) / max(len(ids), 1)
    tokens, times, previous = [], [], 0
    for frame, token_id in enumerate(ids):
        if token_id != previous and token_id != 0:
            name = vocab.tokens[token_id - 1] if token_id - 1 < len(
                vocab.tokens) else None
            if name is not None:
                tokens.append(name)
                times.append(round(frame * seconds_per_frame, 3))
        previous = token_id
    return " ".join(tokens), times


# --------------------------------------------------------------------------
# Comparing


def differences(expected: str, heard: str) -> List[str]:
    """Phoneme-level edits, described in the terms an error would be reported.

    Compared as sequences of phonemes rather than characters: a substitution
    of ``rˤrˤ`` for ``r`` is one sound wrong, not four, and scoring it as four
    would make every geminate look like a disaster.
    """
    want, got = expected.split(), heard.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=want, b=got, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            out.append(f"at {i1}: said {' '.join(got[j1:j2])!r}, "
                       f"expected {' '.join(want[i1:i2])!r}")
        elif tag == "delete":
            out.append(f"at {i1}: dropped {' '.join(want[i1:i2])!r}")
        elif tag == "insert":
            out.append(f"at {i1}: added {' '.join(got[j1:j2])!r}")
    return out


def show(title: str, heard: str, expected: Optional[str] = None,
         arabic: Optional[str] = None, seconds: Optional[float] = None,
         max_diffs: int = 8) -> Optional[Tuple[float, float]]:
    """Print both readings: every rule, and letters only.

    Two numbers rather than one, because they answer different questions. A
    gap between them is the interesting case: the letters were right and the
    tajweed differed, which is a note rather than a mistake. Flags that
    survive the tolerant view are the ones worth interrupting someone for.
    """
    print(f"\n{title}" + (f"   {seconds:.1f}s" if seconds else ""))
    if arabic:
        print(f"  text      {arabic}")
    print(f"  heard     {heard or '(nothing)'}")
    if not expected:
        return None

    print(f"  expected  {expected}")
    results = []
    for label, want, got in (("strict  ", expected, heard),
                             ("tolerant", soften(expected), soften(heard))):
        score = 1.0 - per(want, got)
        edits = differences(want, got)
        results.append(score)
        mark = "clean" if not edits else f"{len(edits)} flag(s)"
        print(f"  {label}  match {score:.3f}   {mark}")
        for edit in edits[:max_diffs]:
            print(f"      - {edit}")
        if len(edits) > max_diffs:
            print(f"      ... {len(edits) - max_diffs} more")

    if results[1] > results[0]:
        print("  -> the letters are right; the difference is tajweed")
    return tuple(results)



# --------------------------------------------------------------------------
# Tolerance


#: Sounds a tajweed rule produces from a plainer one. Folding them together
#: answers a different question from the strict comparison: not "was this
#: recited to the standard of the reciters in the corpus" but "were the
#: letters right".
#:
#: A reciter who does not apply ikhfa says ``n`` where the reference has
#: ``ŋ``. That is a real difference and the strict view should show it -- but
#: for someone revising from memory it is not the error they are looking for,
#: and flagging it on every other word is what makes a checker unusable.
TOLERANT = {
    "ŋ": "n", "ñ": "n",            # ikhfa, idgham with ghunna
    "m̃": "m", "w̃": "w", "j̃": "j",  # ikhfa shafawi, iqlab, ghunna
    "rˤ": "r", "rˤrˤ": "rr",        # tafkheem of raa
    "lˤ": "l", "lˤlˤ": "ll",        # the heavy lam of the divine name
    "aˤ:": "a:",                    # a fatha coloured by an emphatic
    "ɛ:": "a:",                     # taqlil
    "ʔ̞": "ʔ",                       # tashil
    "Q": None,                      # qalqalah: a release, not a letter
}

#: Never folded. These look like the entries above and are not: ص ض ط ظ are
#: letters in their own right, and collapsing them would tell a learner that
#: ص and س are the same sound -- the opposite of what a checker is for.
KEEP_DISTINCT = ("sˤ", "dˤ", "tˤ", "ðˤ", "sˤsˤ", "dˤdˤ", "tˤtˤ", "ðˤðˤ")
"""Never softened away, in either mode.

The emphatics are letters, not rules: sˤ and s are different letters of the
alphabet, and folding them together would let a reciter read sin for saad
and be told they were right.

The stop used to be in this list, on the argument that running two verses
together changes no letter and no vowel, so a checker without the token
would pass it. That argument assumed running them together is an error. It
is not: joining across a verse end is permitted reading, and pausing for
breath mid-ayah is permitted too. Neither is a wrong word, a wrong ayah or a
wrong diacritic, so neither is reported.

What the token is for is the label, where it explains why a word read at a
stop has lost its final vowel -- without it the model learns that vowel is
optional everywhere and can no longer report a vowel genuinely dropped. It
earns its place by making *vowels* judgeable, and is not itself judged. See
verdict.PAUSE; `evaluate` still scores it, because measuring the model is a
different job from telling a reciter what they got wrong.
"""


def soften(phonemes: str) -> str:
    """Rewrite a phoneme string in its tolerant form."""
    out = []
    for token in phonemes.split():
        if token in KEEP_DISTINCT:
            out.append(token)
            continue
        mapped = TOLERANT.get(token, token)
        if mapped is not None:
            out.append(mapped)
    return " ".join(out)


# --------------------------------------------------------------------------
# Sources of audio


def from_split(data_dir: Path, split: str, n: int, seed: int):
    import random

    rows = []
    with (Path(data_dir) / f"{split}.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def arabic_for(row: dict) -> Optional[str]:
    """The reference text for a row's word span, for reading alongside.

    Looked up rather than stored: the splits carry phonemes, which is what
    training uses, and the Arabic is only ever for a human to read.
    """
    try:
        from warshdata import quran
    except ImportError:
        return None
    if row.get("surah_number") is None or row.get("ref_start") is None:
        return None
    try:
        text = _quran_text()
        return text[row["surah_number"]].label(row["ref_start"], row["ref_end"])
    except Exception:
        return None


_TEXT = None


def _quran_text():
    global _TEXT
    if _TEXT is None:
        from warshdata import quran

        _TEXT = quran.load()
    return _TEXT


def _printable_output() -> None:
    """Let the console take IPA.

    Every phoneme this prints is IPA, and a Windows console still defaults to
    cp1252, which has no glottal stop. The transcript reached the screen and
    died on the way out -- a run that worked, reported as a crash. Replacing
    the unencodable character would be worse than fixing the encoding: the
    phoneme you cannot see is usually the one you were looking for.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _printable_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="checkpoint directory or Hugging Face repo id")
    parser.add_argument("--audio", help="a local audio file to transcribe")
    parser.add_argument("--ref", help="the span it should be, e.g. 112:1-112:4")
    parser.add_argument("--segment", help="a segment id from the corpus")
    parser.add_argument("--split", choices=("train", "val", "test"),
                        help="sample from a built split")
    parser.add_argument("--data", default="out/dataset")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--local", help="pulled shards, to avoid the network")
    parser.add_argument("-n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, extractor = load_model(args.model)
    model.to(device)
    print(f"model: {args.model}   {len(vocab)} symbols   device: {device}")

    # --- a file on disk ---------------------------------------------------
    if args.audio:
        wave = read_audio(Path(args.audio))
        heard = transcribe(model, vocab, extractor, wave, device)
        expected = arabic = None
        if args.ref:
            from warshdata.phonemes import PhonemeIndex

            import quranic_phonemizer as qp
            import collections

            phonemizer = qp.Phonemizer(riwayah="warsh")
            result = phonemizer.analyse(args.ref)
            by_word = collections.defaultdict(list)
            for sound in result.sounds:
                by_word[sound.word_id.value].append(sound.token)
            expected = " ".join(t for w in result.words
                                for t in by_word[w.id.value])
            arabic = " ".join(w.text for w in result.words)
        show(Path(args.audio).name, heard, expected, arabic,
             wave.size / SAMPLE_RATE)
        return 0

    # --- clips from the corpus -------------------------------------------
    from train_ctc import Clip, ClipStore

    store = ClipStore(args.repo, Path(args.local) if args.local else None)

    if args.segment:
        reciter, surah, _ordinal = args.segment.split("__")
        rows = [{"example_id": args.segment, "segment_ids": [args.segment],
                 "source_id": f"{reciter}/{surah}", "reciter_slug": reciter,
                 "seconds": 0.0, "phonemes": None}]
        for split in ("train", "val", "test"):
            path = Path(args.data) / f"{split}.jsonl"
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    if row["example_id"] == args.segment:
                        rows = [row]
                        break
    elif args.split:
        rows = from_split(Path(args.data), args.split, args.n, args.seed)
    else:
        parser.error("give one of --audio, --segment or --split")
        return 2

    scores = []
    for row in rows:
        clip = Clip(row["example_id"], row["segment_ids"], row["source_id"],
                    row.get("reciter_slug", "?"), row.get("seconds", 0.0),
                    row.get("phonemes") or "")
        wave = store.waveform(clip)
        if wave is None:
            print(f"\n{clip.example_id}: no audio")
            continue
        heard = transcribe(model, vocab, extractor, wave, device)
        result = show(clip.example_id, heard, row.get("phonemes"),
                      arabic_for(row), wave.size / SAMPLE_RATE)
        if result is not None:
            scores.append(result)

    if len(scores) > 1:
        strict = np.mean([a for a, _b in scores])
        tolerant = np.mean([b for _a, b in scores])
        print(f"\nover {len(scores)} clips:  strict {strict:.3f}   "
              f"tolerant {tolerant:.3f}")
        print("Note this is transcription of correct recitation. It says "
              "nothing\nabout whether a mistake would be detected -- for that "
              "the audio has to\ncontain one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
