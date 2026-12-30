"""Train the phone's model on the labels and the teacher.

    python train/train_student.py --data out/student --teacher out/teacher \
        --sources flac --out out/student-run --push Haitam03/warsh-student-v1

Every clip is learned from its label by CTC and from the teacher's guesses,
which are moved to where the augmentation put the sounds. The score is PER on
clean clips of reciters it does not learn from.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from places import Places  # noqa: E402
from reorder import Index, go_on, meet  # noqa: E402
from simple import (TAGS, hafs_merger, hafs_tagger, letters as bare,  # noqa: E402
                    merger, simple, tagger, vocabulary)  # noqa: E402
from swaps import Swaps  # noqa: E402
from teach import Heard  # noqa: E402
from tracking import Tracker  # noqa: E402
from train_ctc import (MAX_GAP, Clip, ClipStore, LengthBucketSampler,  # noqa: E402
                       Vocab, read_examples, worker_init)
from verdict_distance import edits  # noqa: E402

RATE, FRAME = 16000, 640


def read_spans(path) -> Dict[str, tuple]:
    if not path or not Path(path).exists():
        return {}
    with Path(path).open(encoding="utf-8") as fh:
        return {r["segment_id"]: (r["start_ms"], r["end_ms"])
                for r in map(json.loads, fh)}


def first_clips(alone: Sequence[Clip], n: int) -> set:
    """The clips a trial with ``--first n`` learns from."""
    return {c.example_id for c in random.Random(0).sample(
        list(alone), min(n, len(alone)))}


class Lessons:
    """Clips with their labels and the teacher's guesses."""

    def __init__(self, clips: Sequence[Clip], store: ClipStore, vocab: Vocab,
                 heard: Heard, augment: bool = True, seed: int = 0,
                 reorder: float = 0.0, voices: bool = False,
                 places=None, swaps=None, donors=None, swap: float = 0.0,
                 ordinary=(), checked=(), passed=None) -> None:
        """``reorder`` is the share of clips that go on into another passage
        (reorder.py); ``voices`` makes some deeper and changes their tone;
        ``places`` has real rooms and noises (places.py); ``swap`` is the
        share of all clips to change a letter of, as far as ``swaps``
        (swaps.py) has enough that can be, and ``donors`` the clips the
        letters come from, by name; ``ordinary`` the names of clips by
        ordinary people, who teach the simple sounds only; ``checked`` those
        of them that said their label, the others teaching by the teacher's
        guesses alone, but for the seconds in ``passed`` (ordinary.py)."""
        self.clips, self.store = list(clips), store
        self.vocab, self.heard = vocab, heard
        self.augment, self.seed = augment, seed
        self.epoch, self.ordinary = 0, frozenset(ordinary)
        self.checked = frozenset(checked)
        self.passed = passed or {}
        self.reorder, self.voices = reorder, voices
        self.places = places
        self.swaps, self.donors = swaps, donors or {}
        can = sum(c.example_id in swaps.at for c in self.clips) if swaps else 0
        # And each is still heard as it was, now and then.
        self.swap = min(0.8, swap * len(self.clips) / can) if can else 0.0
        self.lenders = [c for c in self.clips if len(c.segment_ids) == 1
                        and c.example_id not in self.ordinary
                        and c.example_id in heard] if reorder else []
        self.index = Index([(c.reciter_slug, c.phonemes.split())
                            for c in self.lenders]) if reorder else None

    def __len__(self) -> int:
        return len(self.clips)

    def starts(self, clip: Clip) -> Optional[List[float]]:
        """Seconds into the clip that each of its parts begins."""
        if len(clip.segment_ids) == 1:
            return [0.0]
        spans = self.store.spans
        if any(s not in spans for s in clip.segment_ids):
            return None
        first = spans[clip.segment_ids[0]][0]
        return [(spans[s][0] - first) / 1000 for s in clip.segment_ids]

    def _length(self, part: str, whole: float, alone: bool) -> float:
        if alone:
            return whole
        a, b = self.store.spans[part]
        return (b - a) / 1000

    def times(self, clip: Clip, seconds: float) -> Optional[List[float]]:
        """When each token of the label is said."""
        starts, out = self.starts(clip), []
        if starts is None or any(s not in self.heard for s in clip.segment_ids):
            return None
        alone = len(starts) == 1
        for part, at in zip(clip.segment_ids, starts):
            size = self._length(part, seconds, alone)
            out.extend(at + float(t) * size for t in self.heard.times(part))
        return out if len(out) == len(clip.phonemes.split()) else None

    def said(self, clip: Clip, seconds: float):
        """``(when, ids, probabilities)`` of the teacher's guesses."""
        starts = self.starts(clip)
        if starts is None or any(s not in self.heard for s in clip.segment_ids):
            return None
        alone, when, ids, probs = len(starts) == 1, [], [], []
        for part, at in zip(clip.segment_ids, starts):
            i, p = self.heard.guesses(part)
            size = self._length(part, seconds, alone)
            when.append(at + (np.arange(len(i)) + 0.5) / len(i) * size)
            ids.append(i)
            probs.append(p)
        return tuple(map(np.concatenate, (when, ids, probs)))

    def teacher(self, clip: Clip, seconds: float, lead: float, stretch: float,
                frames: int) -> Optional[np.ndarray]:
        return self._lay(self.said(clip, seconds), lead, stretch, frames)

    def _lay(self, said, lead: float, stretch: float, frames: int
             ) -> Optional[np.ndarray]:
        """The teacher's guesses, laid on the student's frames.

        The teacher answers twice as often. Of the frames that fall in one of
        the student's, the one with the most to say is kept: a sound lasts a
        single frame there, and an average would half bury it.
        """
        if said is None:
            return None
        when, ids, probs = said
        out = np.zeros((frames, len(self.vocab.tokens) + 1), np.float32)
        out[:, 0] = 1.0
        most = np.zeros(frames, np.float32)
        to = ((lead + when * stretch) * RATE / FRAME).astype(int)
        blank = np.where(ids == 0, probs, 0).sum(-1)
        for f, (k, sound) in enumerate(zip(to, 1.0 - blank)):
            if 0 <= k < frames and sound > most[k]:
                most[k] = sound
                out[k] = 0.0
                out[k, ids[f]] = probs[f]
        return out / out.sum(-1, keepdims=True)

    def _go_on(self, clip: Clip, wave: np.ndarray, rng: random.Random):
        """``(wave, tokens, guesses)`` going on elsewhere, or None."""
        tokens, seconds = clip.phonemes.split(), wave.size / RATE
        options = [(i, p) for i, p in
                   self.index.options(clip.reciter_slug, tokens, -1)
                   if self.lenders[p.clip].example_id != clip.example_id]
        times = self.times(clip, seconds) if options else None
        if times is None:
            return None
        for i, place in rng.sample(options, min(4, len(options))):
            other = self.lenders[place.clip]
            # Its batch was made for a clip of this length.
            if times[i] + other.seconds * (1 - place.i / len(
                    other.phonemes.split())) > clip.seconds + 1.5:
                continue
            tail = self.store.waveform(other)
            if tail is None:
                continue
            its = self.times(other, tail.size / RATE)
            cuts = its and meet(wave, times, i, tail, its, place.i)
            if not cuts:
                continue
            made, moved = go_on(wave, cuts[0], tail, cuts[1])
            if made.size > (clip.seconds + 1.5) * RATE:
                continue
            w, k, p = self.said(clip, seconds)
            w2, k2, p2 = self.said(other, tail.size / RATE)
            a, b = w < cuts[0] / RATE, w2 >= cuts[1] / RATE
            return (made, tokens[:i] + other.phonemes.split()[place.i:],
                    (np.concatenate([w[a], w2[b] + moved]),
                     np.concatenate([k[a], k2[b]]),
                     np.concatenate([p[a], p2[b]])))
        return None

    def _swap(self, clip: Clip, wave: np.ndarray, said, rng: random.Random):
        """``(wave, tokens, guesses)`` with one letter exchanged, or None."""
        from swaps import follow, splice

        tokens = clip.phonemes.split()
        change = self.swaps.choose(clip.example_id, tokens, rng)
        donor = change and self.donors.get(change["donor"])
        tail = self.store.waveform(donor) if donor and said else None
        if tail is None:
            return None
        made = splice(wave, tail, change)
        if made is None:
            return None
        code = lambda t: self.vocab.encode(t)[0]
        i, to = change["i"], change["to"]
        said = follow(said, made, code(tokens[i]), code(to))
        if said is None:
            return None
        return made.wave, tokens[:i] + [to] + tokens[i + 1:], said

    def __getitem__(self, n: int):
        clip = self.clips[n]
        rng = random.Random(f"{self.seed}/{self.epoch}/{n}")
        if len(clip.segment_ids) > 1 and self.store.from_source(clip) is None:
            return None              # a join with no recording has no timings
        wave = self.store.waveform(clip)
        if wave is None or wave.size < RATE // 4:
            return None
        tokens = clip.phonemes.split()
        said, made = self.said(clip, wave.size / RATE), None
        ordinary = clip.example_id in self.ordinary
        if ordinary:
            pass
        elif self.index and rng.random() < self.reorder:
            made = self._go_on(clip, wave, rng)
        elif self.swaps and rng.random() < self.swap:
            made = self._swap(clip, wave, said, rng)
        if made:
            wave, tokens, said = made
        stretch, lead = 1.0, 0.0
        if self.augment:
            wave, stretch, lead = self._spoil(wave, rng)
        # Every label ends in a stop, and a stop is silence. A model that may
        # not look ahead has to be given some to hear.
        from warshdata.augment import SILENCE_FLOOR

        noise = np.random.default_rng(rng.randrange(1 << 30))
        tail = int(rng.uniform(0.5, 1.1) * RATE)
        wave = np.concatenate([wave, noise.standard_normal(tail).astype(
            np.float32) * SILENCE_FLOOR])
        frames = int(math.ceil(wave.size / FRAME))
        if (clip.example_id in self.checked
                and self.heard.over(clip.example_id)):
            said = None              # the teacher misheard what the text says
        laid = self._lay(said, lead, stretch, frames)
        for a, b in self.passed.get(clip.example_id, ()) if said else ():
            a, b = ((lead + t * stretch) * RATE / FRAME for t in (a, b))
            laid[int(a):int(b) + 1] = 0
        return {"wave": wave, "labels": self.vocab.encode(" ".join(tokens)),
                "tokens": tokens, "id": clip.example_id,
                "moved": bool(made), "ordinary": ordinary,
                "known": not ordinary or clip.example_id in self.checked,
                "teacher": laid}

    def _spoil(self, wave, rng):
        """The usual augmentation, keeping track of where things went."""
        import dataclasses

        from warshdata.augment import (AugmentConfig, augment, change_tempo,
                                       change_tone, change_voice, _gentle)

        config, stretch = AugmentConfig(), 1.0
        if rng.random() < config.speed_prob:
            before = wave.size
            wave = change_tempo(wave, rng, None, config.target_rate,
                                config.max_factor)
            stretch = wave.size / before
            if abs(stretch - 1) > 0.02:
                config = _gentle(config)
        lead = rng.uniform(*config.lead_seconds) if rng.random() < 0.5 else 0.0
        quiet = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(
            int(lead * RATE)).astype(np.float32) * 1e-4
        wave = np.concatenate([quiet, wave])
        config = dataclasses.replace(config, speed_prob=0.0, silence_prob=0.0)
        size = wave.size
        if self.voices and config.voice_prob:
            # Children and women from augment(); here deeper men, and the
            # tone of another chest, room or microphone.
            if rng.random() < 0.25:
                config = dataclasses.replace(config, voice_prob=0.0)
                wave = change_voice(wave, rng, (0.88, 1.08))
            if rng.random() < 0.4:
                wave = change_tone(wave, rng)
        noises = clap = None
        if self.places:
            # Mostly real, and sometimes still made up, which is never the
            # same twice.
            if rng.random() < 0.75:
                noise = self.places.noise(rng, wave.size)
                noises = None if noise is None else [noise]
            if rng.random() < 0.75:
                clap = self.places.room(rng)
        wave = augment(wave, config, seed=rng.randrange(1 << 30),
                       noises=noises, clap=clap)
        # A codec may add or lose a few milliseconds at the ends.
        wave = (wave[:size] if wave.size >= size
                else np.pad(wave, (0, size - wave.size)))
        return wave, stretch, lead


def together(batch):
    import torch

    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    sizes = [b["wave"].size for b in batch]
    width = math.ceil(max(sizes) / FRAME) * FRAME
    waves = torch.zeros(len(batch), width)
    labels = torch.zeros(len(batch), max(len(b["labels"]) for b in batch),
                         dtype=torch.long)
    target = torch.zeros(len(batch), width // FRAME, 1)
    vocab = next((b["teacher"].shape[1] for b in batch
                  if b["teacher"] is not None), 1)
    target = torch.zeros(len(batch), width // FRAME, vocab)
    target[..., 0] = 1.0
    for i, b in enumerate(batch):
        waves[i, :sizes[i]] = torch.from_numpy(b["wave"])
        labels[i, :len(b["labels"])] = torch.tensor(b["labels"])
        if b["teacher"] is not None:
            target[i, :len(b["teacher"])] = torch.from_numpy(b["teacher"])
    return {"waves": waves, "samples": torch.tensor(sizes), "labels": labels,
            "sizes": torch.tensor([len(b["labels"]) for b in batch]),
            "target": target,
            "has": torch.tensor([b["teacher"] is not None for b in batch]),
            "ordinary": torch.tensor([b["ordinary"] for b in batch]),
            "known": torch.tensor([b["known"] for b in batch]),
            "tokens": [b["tokens"] for b in batch]}


def labels_in(tokens: Sequence[Sequence[str]], codes: Dict[str, int], to):
    """``(labels, sizes)`` of the batch, by ``simple`` or ``letters``."""
    import torch

    rows = [torch.tensor([codes[t] for t in to(ts)]) for ts in tokens]
    return (torch.nn.utils.rnn.pad_sequence(rows, batch_first=True),
            torch.tensor([len(r) for r in rows]))


# ------------------------------------------------------------------ scoring

def heard_at(want: Sequence[str], got: Sequence[str], i: int) -> Optional[str]:
    """What was written for the ``i``-th sound of ``want``."""
    rows, cols = len(want), len(got)
    cost = np.zeros((rows + 1, cols + 1), int)
    cost[:, 0], cost[0] = np.arange(rows + 1), np.arange(cols + 1)
    for a in range(1, rows + 1):
        for b in range(1, cols + 1):
            cost[a, b] = min(cost[a - 1, b] + 1, cost[a, b - 1] + 1,
                             cost[a - 1, b - 1] + (want[a - 1] != got[b - 1]))
    a, b = rows, cols
    while a:
        if b and cost[a, b] == cost[a - 1, b - 1] + (want[a - 1] != got[b - 1]):
            a, b = a - 1, b - 1
            if a == i:
                return got[b]
        elif cost[a, b] == cost[a - 1, b] + 1:
            a -= 1
            if a == i:
                return None
        else:
            b -= 1
    return None


def write_down(logits, frames, vocab: Vocab) -> List[List[str]]:
    out = []
    for ids, n in zip(logits.argmax(-1).tolist(), frames.tolist()):
        ids = ids[:n]
        out.append([vocab.tokens[t - 1] for k, t in enumerate(ids)
                    if t and (not k or t != ids[k - 1])])
    return out


def evaluate(model, loader, vocab, device, dtype=None, plain=None,
             to=simple, full=True) -> Dict[str, float]:
    """``plain``: the sounds of the second last layer, when there is one, and
    ``to`` what makes them of a label; ``full``: the first writes sounds."""
    import torch

    model.eval()
    wrong = total = off = of = 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            samples = batch["samples"].to(device)
            with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
                logits = model(batch["waves"].to(device), samples,
                               **({"both": True} if plain else {}))
            if plain:
                logits, letters = logits
                for want, got in zip(batch["tokens"], write_down(
                        letters.cpu(), model.frames(batch["samples"]),
                        plain)):
                    off += edits(to(want), got)
                    of += len(to(want))
            if not full:
                continue
            said = write_down(logits.cpu(), model.frames(batch["samples"]),
                              vocab)
            for want, got in zip(batch["tokens"], said):
                wrong += edits(want, got)
                total += len(want)
    model.train()
    return {**({"per": wrong / max(total, 1)} if full else {}),
            **({"letters": off / max(of, 1)} if plain else {})}


# ----------------------------------------------------------------- training

def rate_at(step: int, steps: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    done = min(1.0, (step - warmup) / max(1, steps - warmup))
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done))


def save(folder: Path, model, vocab, step, scores, optimizer=None,
         raw=None) -> None:
    """``raw``: the weights being trained, when ``model`` is their average."""
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    state = {"step": step, "scores": scores}
    if optimizer is not None:
        torch.save({**state, "optimizer": optimizer.state_dict(),
                    "model": raw.state_dict() if raw else None},
                   folder / "trainer.tmp")
        (folder / "trainer.tmp").replace(folder / "trainer.pt")
    torch.save(model.state_dict(), folder / "model.tmp")
    (folder / "model.tmp").replace(folder / "model.pt")
    (folder / "config.json").write_text(json.dumps(model.config.to_dict()))
    (folder / "metrics.json").write_text(json.dumps(state))
    (folder / "vocab.json").write_text(json.dumps(list(vocab.tokens),
                                                  ensure_ascii=False),
                                       encoding="utf-8")


def push(folder: Path, repo: str, into: str) -> None:
    """A failed upload costs a copy, not the run."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, folder_path=str(folder),
                          path_in_repo=into, ignore_patterns=["trainer.*"])
    except Exception as exc:
        print(f"  (could not push: {exc})", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="out/student")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--teacher", default="out/teacher")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--local")
    parser.add_argument("--sources")
    parser.add_argument("--spans", default="out/spans.jsonl")
    parser.add_argument("--out", default="out/student-run")
    parser.add_argument("--model", choices=("zipformer", "conformer"),
                        default="zipformer")
    parser.add_argument("--width", type=int, default=256,
                        help="this, --layers and --left: the conformer's")
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--left", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--kl", type=float, default=1.0,
                        help="weight of the teacher against the labels")
    parser.add_argument("--late", type=int, default=5,
                        help="frames of 40 ms the student may answer late")
    parser.add_argument("--drop-over", type=int, default=4,
                        help="drop clips the teacher hears this differently")
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--lr", type=float,
                        help="3e-4 for the conformer, which at 1e-3 settles on "
                             "writing the commonest sounds and stays there; "
                             "0.045 for the zipformer, whose optimiser is "
                             "another kind")
    parser.add_argument("--lr-epochs", type=float, default=3.5,
                        help="zipformer: passes after which the rate falls")
    parser.add_argument("--average", type=float, default=0.999,
                        help="zipformer: what is scored and saved is a running "
                             "average of the weights, this much of it kept at "
                             "every step")
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--max-batch-seconds", type=float, default=480.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-clips", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--places", metavar="FOLDER",
                        help="real rooms and noises (openslr.org/28)")
    parser.add_argument("--swaps", metavar="FILE",
                        help="letters that can be exchanged, from swaps.py")
    parser.add_argument("--swap", type=float, default=0.3,
                        help="the share of all clips to change, if so many "
                             "can be; half of them to the same letter")
    parser.add_argument("--also-times", type=int, default=1,
                        help="how often each of --also is heard in a pass")
    parser.add_argument("--also", metavar="FOLDER",
                        help="more clips to learn from, made by hafs.py")
    parser.add_argument("--heads", choices=("small-full", "letters-rules"),
                        help="zipformer: two last layers, and what they write "
                             "(simple.py)")
    parser.add_argument("--ordinary", metavar="FOLDER",
                        help="clips by ordinary people, laid out as --also; "
                             "they teach the simple sounds only")
    parser.add_argument("--ordinary-times", type=int, default=1)
    parser.add_argument("--first", type=int, default=0,
                        help="learn only from the clips teach.py --limit takes")
    parser.add_argument("--reorder", type=float, default=0.0,
                        help="share of clips that go on into another passage")
    parser.add_argument("--voices", action="store_true",
                        help="deeper voices and other tones as well")
    parser.add_argument("--start", metavar="MODEL.PT",
                        help="zipformer: begin with the ears of this icefall "
                             "model; --lr is then theirs, and the new last "
                             "layer learns at the usual rate")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb")
    parser.add_argument("--run-name")
    parser.add_argument("--push", metavar="REPO")
    parser.add_argument("--push-into", default="",
                        help="folder of that repo, such as trial/")
    args = parser.parse_args(argv)
    if args.heads and args.model != "zipformer":
        parser.error("--heads is for the zipformer")
    if args.ordinary and not args.heads:
        parser.error("--ordinary needs --heads")

    import torch

    from student import Config, Student, ctc, teach, teach_together

    zipformer = args.model == "zipformer"
    # PyTorch's own convolutions, for either model. cuDNN prepares itself anew
    # for every length of batch, and nearly all of ours are new: measured on
    # an L4, 720 ms for the backward of the Zipformer's first convolution
    # against 20 without it, and slower without exception for the others.
    torch.backends.cudnn.enabled = False
    args.lr = args.lr or (0.045 if zipformer else 3e-4)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if device == "cuda"
             and torch.cuda.is_bf16_supported(including_emulation=False)
             else None)
    data, out = Path(args.data), Path(args.out)
    vocab = Vocab(json.loads((data / "vocab.json").read_text(encoding="utf-8")))
    also = Path(args.also) if args.also else None
    folk = Path(args.ordinary) if args.ordinary else None
    extra = [f for f in (also, folk) if f]
    heard = Heard(Path(args.teacher), *(f / "teacher" for f in extra))
    print(f"the teacher heard {len(heard.where):,} clips", flush=True)

    def usable(split):
        clips = [c for c in read_examples(data / f"{split}.jsonl")
                 if all(s in heard and heard.over(s) < args.drop_over
                        for s in c.segment_ids)]
        return clips

    clips = usable(args.train_split)
    if args.first:
        alone = [c for c in read_examples(data / f"{args.train_split}.jsonl")
                 if len(c.segment_ids) == 1]
        taken = first_clips(alone, args.first)
        clips = [c for c in clips if taken.issuperset(c.segment_ids)]
    if args.limit:                 # of every reciter, not the first of them
        clips = random.Random(1).sample(clips, min(args.limit, len(clips)))
    if also:                       # whole, whatever is taken of the rest
        more = [c for c in read_examples(also / "clips.jsonl")
                if c.example_id in heard]
        print(f"and {len(more):,} clips of {also}", flush=True)
        clips += more * args.also_times
    ordinary, checked, passed = set(), set(), {}
    if folk:
        more = [c for c in read_examples(folk / "clips.jsonl")
                if c.example_id in heard]
        ordinary = {c.example_id for c in more}
        with (folk / "clips.jsonl").open(encoding="utf-8") as fh:
            for x in map(json.loads, fh):
                if x["by"] == "label":
                    checked.add(x["example_id"])
                else:
                    passed[x["example_id"]] = x["pass"]
        print(f"and {len(more):,} clips of ordinary people "
              f"({sum(c.seconds for c in more) / 3600:.0f} h)", flush=True)
        clips += more * args.ordinary_times
    val = [c for c in usable("val") if len(c.segment_ids) == 1]
    random.Random(0).shuffle(val)
    spans = read_spans(args.spans)
    for f in extra:
        spans.update(read_spans(f / "spans.jsonl"))
    store = lambda: ClipStore(args.repo, args.local, sources=args.sources,
                              spans=spans)
    swaps, donors = None, {}
    if args.swaps:
        swaps = Swaps(args.swaps)
        names = swaps.donors()
        donors = {c.example_id: c for c in
                  read_examples(data / f"{args.train_split}.jsonl")
                  if c.example_id in names}
        print(f"{len(swaps):,} letters to exchange in {len(swaps.at):,} "
              "clips", flush=True)
    lessons = Lessons(clips, store(), vocab, heard,
                      swaps=swaps, donors=donors, swap=args.swap,
                      augment=not args.no_augment, reorder=args.reorder,
                      voices=args.voices, ordinary=ordinary,
                      checked=checked, passed=passed,
                      places=Places(args.places) if args.places else None)
    if swaps:
        can = sum(c.example_id in swaps.at for c in clips)
        print(f"{can:,} of the clips can be changed, {lessons.swap:.0%} of "
              f"them each pass: {can * lessons.swap / len(clips):.1%} of all, "
              "half with a wrong letter", flush=True)
    plain = Lessons(val[:args.eval_clips], store(), vocab, heard,
                    augment=False)
    folks = [c for c in read_examples(folk / "held.jsonl")
             if c.example_id in heard] if folk else []
    folks = Lessons(folks[:args.eval_clips], store(), vocab, heard,
                    augment=False) if folks else None
    print(f"{len(clips):,} clips ({sum(c.seconds for c in clips) / 3600:.0f} h)"
          f"; {len(val):,} to score on",
          flush=True)

    def loader(set_, train):
        sampler = LengthBucketSampler([c.seconds for c in set_.clips],
                                      args.batch_size, shuffle=train,
                                      max_batch_seconds=args.max_batch_seconds)
        return sampler, torch.utils.data.DataLoader(
            set_, batch_sampler=sampler, collate_fn=together,
            num_workers=args.workers, worker_init_fn=worker_init,
            pin_memory=device == "cuda")

    average = eden = plain_vocab = None
    if args.heads:
        apart = args.heads == "letters-rules"
        to = bare if apart else simple
        plain_vocab = Vocab(vocabulary(vocab.tokens, to))
        codes = {t: i + 1 for i, t in enumerate(plain_vocab.tokens)}
        put_in = lambda m: torch.from_numpy(m).to(device)
        # What the teacher thinks, in the sounds of the second layer, and in
        # the rules; for ordinary people, who recite Hafs, without its habits.
        merge = put_in(merger(vocab.tokens, plain_vocab.tokens, to))
        of_hafs = merge if apart else put_in(hafs_merger(
            vocab.tokens, plain_vocab.tokens))
        tags, hafs_tags = (put_in(m(vocab.tokens))
                           for m in (tagger, hafs_tagger))
    if zipformer:
        import copy

        import zipformer_student as zs

        model = zs.ZipStudent(zs.Config(vocab=(
            len(TAGS) if args.heads and apart else len(vocab.tokens)) + 1,
                                        writes=args.heads or "",
                                        chunk=args.chunk,
                                        simple=len(plain_vocab.tokens) + 1
                                        if plain_vocab else 0,
                                        sound="kaldi" if args.start else "own"))
        if args.start:
            zs.begin_from(model, args.start)
            print(f"beginning with the ears of {args.start}", flush=True)
        model = model.to(device)
        optimizer, eden = zs.optimiser(model, args.lr, epochs=args.lr_epochs,
                                       head=0.045 if args.start else None)
        average = copy.deepcopy(model)
    else:
        model = Student(Config(vocab=len(vocab.tokens) + 1, width=args.width,
                               layers=args.layers, left=args.left,
                               chunk=args.chunk)).to(device)
        decay = [p for p in model.parameters() if p.ndim > 1]
        rest = [p for p in model.parameters() if p.ndim <= 1]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.02},
             {"params": rest, "weight_decay": 0.0}], lr=args.lr,
            betas=(0.9, 0.98))
    step, best, epoch = 0, -1.0, 0
    if args.resume and (out / "last" / "trainer.pt").exists():
        saved = torch.load(out / "last" / "model.pt", map_location=device)
        state = torch.load(out / "last" / "trainer.pt", map_location=device,
                           weights_only=False)
        if average is None:
            model.load_state_dict(saved)
        else:
            average.load_state_dict(saved)
            model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        best = state["scores"].get("best", -1.0)
        epoch = 1000 + step            # other batches than the ones it had
        print(f"carrying on from step {step}", flush=True)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
          f"parameters on {device}", flush=True)

    tracker = Tracker(args.wandb, args.run_name, vars(args)).start()
    sampler, train = loader(lessons, True)
    a_pass = len(sampler._plan())
    print(f"{a_pass:,} steps to a pass; {args.steps / a_pass:.1f} passes",
          flush=True)
    _, score_plain = loader(plain, False)
    score_folks = loader(folks, False)[1] if folks else None
    pick = random.Random(step)
    began, first, totals = time.time(), step, collections.Counter()
    while step < args.steps:
        lessons.epoch = sampler.epoch = epoch
        epoch += 1
        for batch in train:
            if batch is None:
                continue
            if zipformer:
                # The authors' schedules count batches of 600 seconds.
                # One already trained is past the easing in.
                model.progress(step * args.max_batch_seconds / 600
                               + (100000 if args.start else 0))
                eden.step_batch(step)
                eden.step_epoch(step / a_pass)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * rate_at(step, args.steps,
                                                    args.warmup)
            put = {k: v.to(device, non_blocking=True)
                   for k, v in batch.items() if hasattr(v, "to")}
            frames = model.frames(put["samples"])
            # Different chunks, so that the phone may choose.
            chunk = pick.choice([args.chunk // 2, args.chunk, args.chunk * 2])
            with torch.autocast(device, dtype=dtype, enabled=dtype is not None):
                logits = model(put["waves"], put["samples"], chunk=chunk,
                               **({"both": True} if args.heads else {}))
            logits, letters = logits if args.heads else (logits, None)
            # Ordinary people recite Hafs: not for all of Warsh's sounds.
            warsh = ~put["ordinary"]
            by_label = by_teacher = logits.sum() * 0.0
            if letters is None or not apart:
                if bool(warsh.any()):
                    by_label = ctc(logits[warsh], put["labels"][warsh],
                                   frames[warsh], put["sizes"][warsh])
                    by_teacher = teach(logits, put["target"], frames,
                                       put["has"] & warsh, late=args.late)
            if letters is not None:
                of = lambda one, other: torch.where(
                    warsh[:, None, None], put["target"] @ one,
                    put["target"] @ other)
                if apart:
                    also_kl, by_teacher = teach_together(
                        [(letters, of(merge, of_hafs)),
                         (logits, of(tags, hafs_tags))],
                        frames, put["has"], late=args.late)
                else:
                    also_kl = teach(letters, of(merge, of_hafs), frames,
                                    put["has"], late=args.late)
                known = put["known"]
                ids, sizes = (x.to(device) for x in
                              labels_in(batch["tokens"], codes, to))
                also_ctc = letters.sum() * 0.0
                if bool(known.any()):
                    also_ctc = ctc(letters[known], ids[known],
                                   frames[known], sizes[known])
                theirs = put["ordinary"] & known
                if not apart and bool(theirs.any()):
                    # Whether heavy or light is not asked of them.
                    said = (logits[theirs].float().softmax(-1) @ merge
                            ).clamp_min(1e-8).log()
                    by_label = by_label + theirs.float().mean() * ctc(
                        said, ids[theirs], frames[theirs], sizes[theirs])
            loss = by_label + args.kl * by_teacher
            if letters is not None:
                loss = loss + also_ctc + args.kl * also_kl
                totals.update(lctc=also_ctc.item(), lkl=also_kl.item())
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                print(f"  step {step}: loss {float(loss)}; skipped", flush=True)
                continue
            if zipformer:
                # Its optimiser clips for itself, and works on sums.
                (loss * put["sizes"].sum()).backward()
                optimizer.step()
                keep = min(args.average, (1 + step) / (10 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(list(average.parameters()),
                                         list(model.parameters()), 1 - keep)
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            step += 1
            totals.update(ctc=by_label.item(), kl=by_teacher.item(), n=1,
                          heard=float(put["samples"].sum()) / RATE)
            if step % args.log_every == 0:
                took, n = time.time() - began, totals["n"]
                values = {"train/ctc": totals["ctc"] / n,
                          "train/kl": totals["kl"] / n,
                          **({"letters/ctc": totals["lctc"] / n,
                              "letters/kl": totals["lkl"] / n}
                             if args.heads else {}),
                          "train/lr": optimizer.param_groups[0]["lr"],
                          "speed/steps_a_second": (step - first) / took,
                          "speed/times_real": totals["heard"] / took}
                print(f"step {step}: " + "  ".join(
                    f"{k.replace('train/', '').replace('speed/', '')} {v:.4g}"
                    for k, v in values.items()),
                    flush=True)
                tracker.log(values, step=step)
                began, first = time.time(), step
                totals.clear()
            if step % args.eval_every == 0 or step == args.steps:
                kept = model if average is None else average
                how = dict(plain=plain_vocab, to=to, full=not apart
                           ) if args.heads else {}
                scores = evaluate(kept, score_plain, vocab, device, dtype,
                                  **how)
                right = [scores["letters"] if args.heads else scores["per"]]
                if score_folks:
                    # Ayat none of the others recite.
                    scores["ordinary"] = evaluate(
                        kept, score_folks, vocab, device, dtype,
                        **how)["letters"]
                    right.append(scores["ordinary"])
                worth = 1 - min(1.0, sum(right) / len(right))
                print(f"== step {step}: " + "  ".join(
                    f"{k} {v:.4f}" for k, v in scores.items()), flush=True)
                tracker.log({f"eval/{k}": v for k, v in scores.items()},
                            step=step)
                new = worth > best
                best = max(best, worth)
                scores["best"] = best
                save(out / "last", kept, vocab, step, scores, optimizer,
                     None if average is None else model)
                if new:
                    save(out / "best", kept, vocab, step, scores)
                if args.push:
                    push(out / "last", args.push,
                         f"{args.push_into}step-{step}")
                    if new:
                        push(out / "best", args.push,
                             f"{args.push_into}best")
                began, first = time.time(), step
                totals.clear()
            if step >= args.steps:
                break
    tracker.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
