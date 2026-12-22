"""Fine-tune a CTC phoneme recogniser on the Warsh corpus.

Why CTC and not a transducer or an encoder-decoder: this model's job is to
write down what was *said*, not what should have been said.  A decoder is a
language model, and one trained on 350 hours of correct Qur'an memorises it --
so when a reciter says the wrong word it emits the right one and the mistake
disappears.  CTC classifies each frame on its own, so it stays faithful to the
acoustics, which is the whole basis for detecting an error the model was never
trained on.

The same reasoning applies *within* the encoder, which is why there is a
second CTC head partway up.  Deep layers begin to know the text and quietly
correct what they hear; an early layer has not yet learned enough to do that,
so it is the more literal of the two.  Where the two heads disagree is where a
checker should look.

The target is IPA from ``quranic-phonemizer``, not Arabic script. A third of
the marks in the mushaf are not sounds, and madd length is deliberately not in
the inventory: ``a:`` is ``a:`` whether held two counts or six.  That is a
duration, and encoding it by repeating symbols is what taught a published
model to drop them, since CTC cannot emit two identical tokens in a row
without a blank between.  It belongs in a timing head, later.

Run:
    python train/train_ctc.py --data out/dataset --repo Haitam03/warsh-v3
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import random
import shutil
import sys
import time
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import os

# Before numpy, which reads it once when it loads OpenBLAS. Every data-loader
# worker is a copy of this process, and numpy's BLAS otherwise starts a thread
# per core in each: six workers on eight cores ran 50 threads, spent their
# time waiting on each other, and left the GPU idle. The main process does no
# numpy work worth threading; torch's own threads are unaffected.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracking import Tracker  # noqa: E402

SAMPLE_RATE = 16000
MAX_GAP = 3.0
"""Longest real gap a joined clip may contain, in seconds.

Measured over 127,314 adjacent pairs: the median gap is 0.74 s and 99.8% are
under three seconds, but the tail runs to 96 -- holes in Al-Hussary's radio
tapes, where the segmenter found no speech because there was none. Cutting a
span across one of those would hand the model a minute of audio no label
accounts for.

At three seconds, 118,668 of 118,964 joins are cut from the recording whole
and 296 fall back, 235 of them Hussary's. Two seconds would cost 3,394 joins
for nothing -- a two-second pause is a long breath -- and five would admit the
holes.
"""

PAUSE = "|"
"""The stop token, as the labels write it."""

GAP_SPLICE = 0.005
"""Fade at each side of a spliced-in pause, in seconds.

Concatenating speech to silence leaves a step in the waveform, and two of them
per gap. A step is a click, and a click at the one place in the clip where the
label says "stop" is the cheapest cue in the data -- the model would find the
stops by listening for the edit rather than for the reciter. Five
milliseconds, below the scale of any phoneme, and the clips carry 40 ms of
padding at each end for it to land in.
"""

GAPS_FILE = "gaps.json"
"""Real pause lengths, per reciter, measured from the corpus.

A stitched pause used to be drawn from a flat 0.35-1.60 s, which I described
as "the shortest waqf in the corpus" to "near the median gap". Both were
wrong, and badly: measured across 127,314 adjacent pairs the median gap is
0.74 s, the shortest is 0.12 s, and the spread between reciters is ninefold --

    ahmad-deban                median 0.20 s
    hicham-lharraz                    0.30 s
    abdelmoujib-benkirane             0.58 s
    al-qaria-yassen                   0.74 s
    abdulbasit-abdulsamad             1.32 s
    mahmoud-khalil-al-hussary         1.76 s

So the old range was longer than every pause Deban takes and shorter than
most of Hussary's: a model given those clips would learn a pause length no
reciter in the corpus produces.

The file holds 300 real gap lengths per reciter rather than a range, so a
drawn pause has the shape of that reciter's breathing and not just its
extent. It is only needed for the joins that cannot be cut from the source
recording.
"""
#: w2v-BERT 2.0 is the encoder a comparable system used as its teacher before
#: distilling to something phone-sized.  Starting from it rather than from
#: scratch is worth several points: their ablation puts Arabic pre-training at
#: 2.80% against 3.02% with an English start, and 3.82% against 4.52% when
#: trained from nothing at all.
DEFAULT_MODEL = "facebook/w2v-bert-2.0"


# --------------------------------------------------------------------------
# Vocabulary


@dataclass
class Vocab:
    """Phoneme to id.  Index 0 is the CTC blank, which is not a phoneme."""

    tokens: List[str]

    def __post_init__(self) -> None:
        self.ids = {t: i + 1 for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens) + 1

    def encode(self, phonemes: str) -> List[int]:
        return [self.ids[t] for t in phonemes.split() if t in self.ids]

    def decode(self, ids: Sequence[int]) -> str:
        """Collapse repeats, then drop blanks -- the CTC rule, in that order.

        Order matters: a label that legitimately holds the same phoneme twice
        in a row is separated by a blank in the alignment, so dropping blanks
        first would merge the pair into one.  This inventory avoids the case
        by giving a geminate its own token (``ll``, not ``l l``), but the
        decoder must not depend on that.
        """
        out, previous = [], None
        for i in ids:
            if i != previous and i != 0:
                out.append(self.tokens[i - 1])
            previous = i
        return " ".join(out)

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# Data


@dataclass
class Clip:
    example_id: str
    segment_ids: List[str]
    source_id: str
    reciter_slug: str
    seconds: float
    phonemes: str
    #: Set on an example cut off mid-phrase: how much of it to keep, and how
    #: much silence to leave after. See Example.cut_seconds.
    cut_seconds: Optional[float] = None
    tail_seconds: float = 0.0
    #: Every word end this clip may be cut at, as ``(seconds, tokens)``. The
    #: forced alignment that finds one finds them all -- 6.2 a clip -- so the
    #: loader draws a different one each epoch rather than repeating a single
    #: cut three times. Same GPU hour, six times the variety.
    cut_options: List[tuple] = field(default_factory=list)
    #: Which stored cut point this copy takes. None draws at random;
    #: set, it pins the copy to one, so k copies of a clip cut at k
    #: different words instead of colliding by chance.
    cut_pick: int = None


def read_examples(path: Path, max_seconds: float = 30.0) -> List[Clip]:
    out = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("phonemes") or row.get("seconds", 0) > max_seconds:
                continue
            out.append(Clip(
                example_id=row["example_id"],
                segment_ids=row["segment_ids"],
                source_id=row["source_id"],
                reciter_slug=row.get("reciter_slug", "?"),
                seconds=row.get("seconds", 0.0),
                cut_seconds=row.get("cut_seconds"),
                tail_seconds=row.get("tail_seconds", 0.0),
                cut_options=[tuple(o) for o in row.get("cut_options", [])],
                phonemes=row["phonemes"],
            ))
    return out


class ClipStore:
    """Audio for an example: a span of the source recording where one exists,
    and the stored segment clips otherwise.

    Cutting from the source is the better of the two and not only on storage.
    A joined example used to be assembled from the stored pieces with an
    invented pause between them -- three splices and a silence nobody
    recited. The span holds the pause the reciter actually took, breath and
    all, and has no splice in it at all. Verified sample-identical to the
    stored clip for the same segment, correlation 1.0000.

    ``sources`` is a directory of 16 kHz flac, one per recording, laid out as
    ``<reciter>/<name>.flac``. Flac rather than the published mp3 because a
    span has to be seeked to: twelve seconds out of an mp3 costs 190 ms and
    rises with the position in the file, where flac costs 5 ms whatever the
    position. A GPU spends 60-250 ms on a clip, so one is free and the other
    is not.

    Shards are still cached for the fallback, because clips of one recording
    arrive together once the sampler is length-sorted.
    """

    def __init__(self, repo_id: str, local_root: Optional[Path] = None,
                 max_cached: int = 6, sources: Optional[Path] = None,
                 spans: Optional[Dict[str, tuple]] = None,
                 gaps: Optional[Dict[str, Sequence[float]]] = None,
                 max_gap: float = MAX_GAP) -> None:
        self.repo_id = repo_id
        self.local_root = Path(local_root) if local_root else None
        self.max_cached = max_cached
        self.sources = Path(sources) if sources else None
        self.spans = spans or {}
        self.gaps = gaps or {}
        self.max_gap = max_gap
        self._cache: Dict[str, Dict[str, bytes]] = {}
        self._order: List[str] = []
        self._complained: set = set()
        self._fs = None

    @property
    def rng(self):
        if getattr(self, "_rng", None) is None:
            self._rng = np.random.default_rng(0)
        return self._rng

    def _shard(self, source_id: str) -> Dict[str, bytes]:
        if source_id in self._cache:
            return self._cache[source_id]
        import pyarrow.parquet as pq

        local = (self.local_root / "data" / f"{source_id}.parquet"
                 if self.local_root else None)
        if local is not None and local.exists():
            table = pq.ParquetFile(local).read(columns=["segment_id", "audio"])
        else:
            from huggingface_hub import HfFileSystem

            from warshdata.hub import _open_projected

            if self._fs is None:
                self._fs = HfFileSystem()
            table = _open_projected(
                self._fs, f"datasets/{self.repo_id}/data/{source_id}.parquet"
            ).read(columns=["segment_id", "audio"])

        clips = {sid: blob["bytes"]
                 for sid, blob in zip(table.column("segment_id").to_pylist(),
                                      table.column("audio").to_pylist())
                 if isinstance(blob, dict) and blob.get("bytes")}
        self._cache[source_id] = clips
        self._order.append(source_id)
        while len(self._order) > self.max_cached:
            self._cache.pop(self._order.pop(0), None)
        return clips

    def _source(self, source_id: str) -> Optional[Path]:
        if not self.sources:
            return None
        slug, name = source_id.split("/")[-2:]
        path = self.sources / slug / f"{name}.flac"
        return path if path.exists() else None

    def _span(self, path: Path, start_ms: int, end_ms: int) -> np.ndarray:
        import soundfile as sf

        wave, _ = sf.read(path, dtype="float32",
                          start=int(start_ms / 1000 * SAMPLE_RATE),
                          frames=int((end_ms - start_ms) / 1000 * SAMPLE_RATE))
        return np.asarray(wave).reshape(-1)

    def from_source(self, clip: Clip) -> Optional[np.ndarray]:
        """The clip as one span of its recording, or None if that cannot be.

        Returns None rather than guessing when the recording is not here, a
        segment has no recorded position, or the gap between two parts is too
        long to be a pause -- over three seconds, which is a hole in the tape
        rather than a breath, the worst of them 96 seconds. Those fall back to
        the stored clips, where only the silence is invented.
        """
        path = self._source(clip.source_id)
        if path is None:
            return None
        try:
            parts = [self.spans[sid] for sid in clip.segment_ids]
        except KeyError:
            return None
        holes = [(parts[i + 1][0] - parts[i][1]) / 1000
                 for i in range(len(parts) - 1)]
        if holes and max(holes) > self.max_gap:
            return None
        try:
            return self._span(path, parts[0][0], parts[-1][1])
        except Exception as exc:                       # a truncated file, say
            if source_id not in self._complained:
                print(f"  ({path.name}: {exc}; using the stored clips)")
                self._complained.add(source_id)
            return None

    def waveform(self, clip: Clip) -> Optional[np.ndarray]:
        """One array for the clip: a span of the recording where possible."""
        import io

        import soundfile as sf

        whole = self.from_source(clip)
        if whole is not None and whole.size:
            return self._cut(clip, whole)

        shard = self._shard(clip.source_id)
        parts = []
        for segment_id in clip.segment_ids:
            data = shard.get(segment_id)
            if not data:
                return None
            wave, _ = sf.read(io.BytesIO(data), dtype="float32")
            parts.append(np.asarray(wave).reshape(-1))
        if len(parts) == 1:
            return self._cut(clip, parts[0])
        return self._cut(clip, _stitch(parts, clip, self.rng, self.gaps))

    def _cut(self, clip: Clip, wave: np.ndarray) -> np.ndarray:
        """Stop the clip mid-phrase, where the example says to.

        The cut point was chosen at build time by forced alignment and lands
        at the end of a word, never where ikhfa, iqlab or idgham reaches into
        the word being removed. Here it is only applied.

        Faded over 5 ms: a cut leaves the waveform mid-cycle at a tenth of
        full scale, and a click at the end of every such clip is the cheapest
        cue in the data -- the model would learn the edit rather than the
        speech.
        """
        if clip.cut_seconds is None:
            return wave
        keep = min(wave.size, int(clip.cut_seconds * SAMPLE_RATE))
        if keep <= 0:
            return wave
        out = wave[:keep].copy()
        taper = min(int(GAP_SPLICE * SAMPLE_RATE), out.size)
        if taper > 1:
            ramp = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper)))
            out[-taper:] = (out[-taper:] * ramp).astype(out.dtype)
        if clip.tail_seconds > 0:
            from warshdata.augment import SILENCE_FLOOR

            width = int(clip.tail_seconds * SAMPLE_RATE)
            hush = self.rng.standard_normal(width).astype(np.float32)
            out = np.concatenate([out, hush * SILENCE_FLOOR])
        return out


def _stitch(parts: Sequence[np.ndarray], clip: Clip, rng,
            gaps: Optional[Dict[str, Sequence[float]]] = None) -> np.ndarray:
    """Concatenate the parts with a silence between them.

    The fallback, for a join whose real audio cannot be used -- see
    ClipStore.waveform. Where the source recording is available the span is
    cut from it whole, which needs no invented pause at all.

    The segmenter cuts the pause out: between two consecutive segments the
    median gap in the original recording is 1.54 seconds, and not one pair
    is contiguous. So concatenating glues speech directly to speech and
    produces a clip in which the reciter never stops -- while the label says
    they stopped, because the boundary is a waqf. The model would be trained
    to read a stop token off a transition with no silence in it.

    The length is drawn per clip rather than fixed. A constant silence is a
    cue the model can learn instead of the acoustics -- "0.7 seconds exactly
    means a stop" -- and it does not survive contact with a real reciter,
    whose pauses are as long as their breath requires.

    The gap is filled at the same floor as every other silence this pipeline
    makes -- see SILENCE_FLOOR. It used to be filled at this clip's own
    measured noise floor, which sounds more faithful and is worse: that floor
    can be ten times the lead-in's, so the one silence in the middle of the
    clip was the loud one, and a model could find the stop by looking for it.
    Where the clip should sound like a real room, augmentation does that over
    the whole clip, gap included.
    """
    choices = (gaps or {}).get(getattr(clip, "reciter_slug", ""), ())
    gap = (float(rng.choice(np.asarray(choices))) if len(choices)
           else float(rng.uniform(0.2, 1.2)))
    width = int(gap * SAMPLE_RATE)
    from warshdata.augment import SILENCE_FLOOR

    level = SILENCE_FLOOR
    taper = int(GAP_SPLICE * SAMPLE_RATE)
    out = [_taper(parts[0], taper, "out")]
    for part in parts[1:]:
        hush = rng.standard_normal(width).astype(np.float32) * level
        out += [hush, _taper(part, taper, "in")]
    return np.concatenate(out)


def _taper(wave: np.ndarray, width: int, which: str) -> np.ndarray:
    """Ease one end of a part to nothing, so a splice is not a step."""
    if width < 2 or wave.size < width * 2:
        return wave
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, width)))
    out = wave.copy()
    if which == "in":
        out[:width] = (out[:width] * ramp).astype(out.dtype)
    else:
        out[-width:] = (out[-width:] * ramp[::-1]).astype(out.dtype)
    return out


def _choose_cut(clip: Clip, rng: random.Random) -> Clip:
    """Pick one of a cut clip's word ends, and whether a stop follows it.

    Drawn per epoch, not fixed at build time: the alignment that found one
    safe cut point found every safe cut point, so the same clip can stop at a
    different word each time it comes round.

    The silence is the difference between two events. With it, sound then
    nothing is a person stopping -- and stopping with the word's ending still
    pronounced, which is incorrect reading, so the label carries the stop
    token. Without it the clip is a window that ran out, nothing followed, and
    no stop was made.
    """
    if not clip.cut_options:
        return clip

    if clip.cut_pick is None:
        pick = rng.randrange(len(clip.cut_options))
    else:
        pick = clip.cut_pick % len(clip.cut_options)
    seconds, tokens = clip.cut_options[pick]
    words = clip.phonemes.split()
    kept = [t for t in words if t != PAUSE][:tokens]
    stopped = rng.random() < 0.5
    tail = round(rng.uniform(0.25, 0.9), 3) if stopped else 0.0
    return dataclasses.replace(
        clip,
        phonemes=" ".join(kept + ([PAUSE] if stopped else [])),
        cut_seconds=seconds, tail_seconds=tail, cut_options=[],
        cut_pick=None)


class CorpusDataset:
    """Clips, augmented on the fly.

    Augmentation is per epoch rather than baked in, so the model sees a
    different corruption of the same recitation each time and cannot memorise
    one noisy rendering of it.
    """

    def __init__(self, clips: Sequence[Clip], store: ClipStore, vocab: Vocab,
                 augment: bool = True, seed: int = 0,
                 scramble_prob: float = 0.0) -> None:
        self.clips = list(clips)
        self.store = store
        self.vocab = vocab
        self.augment = augment
        self.seed = seed
        self.scramble_prob = scramble_prob
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int):
        from warshdata.augment import AugmentConfig, augment as corrupt

        clip = self.clips[i]
        rng = random.Random((self.seed, self.epoch, i).__hash__())
        clip = _choose_cut(clip, rng)

        wave = self.store.waveform(clip)
        if wave is None or wave.size < SAMPLE_RATE // 8:
            return None

        phonemes = clip.phonemes

        if self.scramble_prob and rng.random() < self.scramble_prob:
            # The model must not be able to recite ahead of the speaker. Left
            # alone it memorises the text and predicts the next word from the
            # previous one, which is precisely the behaviour that hides a
            # memorisation slip. Scrambling breaks the sequence prior without
            # touching the acoustics, because audio and label are permuted
            # together.
            wave, phonemes = _scramble(wave, phonemes, rng)

        if self.augment:
            wave = corrupt(wave, AugmentConfig(),
                           seed=rng.randrange(1 << 30))

        return {
            "input": wave,
            "labels": self.vocab.encode(phonemes),
            "id": clip.example_id,
            "phonemes": phonemes,
        }


def _scramble(wave: np.ndarray, phonemes: str, rng: random.Random):
    """Cut the clip into a few pieces and reorder audio and label together.

    Cut at silences so the pieces are plausible units, and permute both sides
    identically so the label still describes the audio.  The result is not
    Qur'an, which is the point: it is the same sounds in an order no language
    model can predict.
    """
    tokens = phonemes.split()
    if len(tokens) < 8 or wave.size < SAMPLE_RATE:
        return wave, phonemes
    pieces = rng.randint(2, 3)
    cuts = sorted(rng.sample(range(1, len(tokens)), pieces - 1))
    token_parts, previous = [], 0
    for c in cuts + [len(tokens)]:
        token_parts.append(tokens[previous:c])
        previous = c

    # Audio cut proportionally to the label, which is crude but adequate: the
    # point is to destroy the sequence prior, not to align precisely.
    fractions = np.cumsum([len(p) for p in token_parts]) / len(tokens)
    bounds = [0] + [int(f * wave.size) for f in fractions]
    wave_parts = [wave[bounds[i]:bounds[i + 1]] for i in range(len(token_parts))]

    order = list(range(len(token_parts)))
    rng.shuffle(order)
    return (np.concatenate([wave_parts[i] for i in order]),
            " ".join(" ".join(token_parts[i]) for i in order))


class LengthBucketSampler:
    """Batches of similar-length clips, in a shuffled order.

    Padding a 2-second clip out to a 30-second one in the same batch wastes
    most of the computation on silence, and sets peak memory by the longest
    clip rather than the average -- attention cost grows with the square of
    the sequence, so one long clip in a batch can take a card down that would
    otherwise hold ten times the audio.

    Clips are sorted within a large shuffled pool rather than globally, so the
    batches differ between epochs instead of being the same groups every time.

    ``max_batch_seconds`` caps a batch by its *padded* audio -- clips times
    the longest of them, since padding costs memory like speech does -- as
    well as by count. A fixed count sizes every batch for the worst one: four
    2-second clips and four 30-second clips are both "four", and only one of
    them is the batch that takes the card down. With a cap, short clips still
    come ``batch_size`` at a time and long ones come fewer.
    """

    def __init__(self, lengths: Sequence[float], batch_size: int,
                 pool_batches: int = 50, shuffle: bool = True,
                 seed: int = 0, max_batch_seconds: float = 0.0) -> None:
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.pool = batch_size * pool_batches
        self.shuffle = shuffle
        self.seed = seed
        self.max_batch_seconds = max_batch_seconds
        self.epoch = 0
        #: Batches to drop from the front of the next epoch, for resuming
        #: mid-epoch. Applied here rather than by skipping inside the loop,
        #: because a skipped batch in the loop still fetches its audio -- on
        #: a corpus streamed from the Hub that is most of the cost of running
        #: it for real.
        self.skip = 0

    def __len__(self) -> int:
        if self.max_batch_seconds:
            # The count depends on how the pools fall, so ask the plan.
            return max(1, len(self._plan()))
        return max(1, len(self.lengths) // self.batch_size)

    def __iter__(self):
        batches = self._plan()
        if self.skip:
            batches = batches[self.skip:]
            self.skip = 0          # one epoch only
        return iter(batches)

    def _plan(self) -> List[List[int]]:
        """This epoch's batches, in order. Pure in (seed, epoch), which is
        what lets a resumed run drop a prefix and land where it stopped."""
        order = list(range(len(self.lengths)))
        rng = random.Random(self.seed * 10_000 + self.epoch)
        if self.shuffle:
            rng.shuffle(order)

        batches = []
        for start in range(0, len(order), self.pool):
            pool = sorted(order[start:start + self.pool],
                          key=lambda i: self.lengths[i])
            batches.extend(self._cut(pool))
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def _cut(self, pool: List[int]) -> List[List[int]]:
        if not self.max_batch_seconds:
            return [pool[b:b + self.batch_size]
                    for b in range(0, len(pool), self.batch_size)
                    if len(pool[b:b + self.batch_size]) == self.batch_size
                    or not self.shuffle]
        # Ascending, so the clip being added is always the longest so far
        # and sets the padded width. A clip longer than the cap on its own
        # still gets a batch of one: dropping it would be a silent filter on
        # exactly the long recitations, and --max-seconds is the flag for
        # that.
        out, current = [], []
        for i in pool:
            if current and (len(current) >= self.batch_size or
                            (len(current) + 1) * self.lengths[i]
                            > self.max_batch_seconds):
                out.append(current)
                current = []
            current.append(i)
        if current:
            out.append(current)
        return out


def worker_init(_worker_id: int) -> None:
    """One thread per data-loader worker, for every library that would start
    more. The workers are the parallelism; threads inside each only contend
    for the same cores. The environment variable set at import covers
    OpenBLAS; this covers an MKL numpy, and torch, should either be in use.
    """
    import torch

    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def collate(batch, processor):
    """Pad a batch, masking the padding in both the input and the labels."""
    import torch

    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    features = processor(
        [b["input"] for b in batch], sampling_rate=SAMPLE_RATE,
        return_tensors="pt", padding=True,
    )
    lengths = [len(b["labels"]) for b in batch]
    width = max(lengths)
    # -100 so the CTC loss ignores the padding rather than scoring it as a
    # phoneme the model failed to emit.
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        labels[i, : len(b["labels"])] = torch.tensor(b["labels"], dtype=torch.long)

    features["labels"] = labels
    return features, [b["phonemes"] for b in batch], [b["id"] for b in batch]


# --------------------------------------------------------------------------
# Metrics


def per(reference: str, hypothesis: str) -> float:
    """Phoneme error rate: edit distance over phonemes, not characters.

    Character distance would count ``rˤrˤ`` as four errors where it is one
    phoneme wrong, and would make a geminate look worse than a plain letter
    for no reason.
    """
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


# --------------------------------------------------------------------------
# Checkpoints


class Checkpoints:
    """Keep the best few by score, and enough state to resume.

    Three things that a single ``save_pretrained`` at the end does not give:

    *The best is not the last.* Validation PER rises again once a run starts
    overfitting, so the final weights are routinely worse than something from
    the middle of training. Keeping the top few by score means the good one
    survives, and keeping more than one means a rollback is possible when the
    best turns out to be a fluke of a small validation slice.

    *A run that dies is not a run lost.* A Colab session ends on its own
    schedule, and a trainer that saves only weights cannot resume: the
    optimiser's moments and the schedule's position are state, and dropping
    them restarts the learning rate and the momentum from nothing.

    *An artefact nobody can fetch is not finished.* Pushing the best to the
    Hub as it improves means the result outlives the machine.
    """

    def __init__(self, out_dir: Path, keep: int = 3,
                 repo_id: Optional[str] = None, private: bool = False) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.repo_id = repo_id
        self.private = private
        #: (score, step, directory), lowest score first -- PER, so less is
        #: better. Rebuilt from disk so a resumed run does not forget what it
        #: already beat and start deleting good checkpoints.
        self.best: List[tuple] = self._existing()

    def _existing(self) -> List[tuple]:
        found = []
        for path in sorted(self.out_dir.glob("checkpoint-*")):
            meta = path / "metrics.json"
            if meta.exists():
                try:
                    data = json.loads(meta.read_text(encoding="utf-8"))
                    found.append((data["per"], data["step"], path))
                except Exception:
                    continue
        return sorted(found)[: self.keep]

    @property
    def best_score(self) -> float:
        return self.best[0][0] if self.best else math.inf

    def save(self, model, vocab: Vocab, step: int, score: float,
             optimizer=None, schedule=None, scaler=None,
             epoch: int = 0, batch: int = 0,
             extra: Optional[dict] = None, extractor=None,
             base_model: str = "") -> Optional[Path]:
        """Write a checkpoint if it earns a place; prune the rest."""
        if len(self.best) >= self.keep and score >= self.best[-1][0]:
            return None

        path = self.out_dir / f"checkpoint-{step:07d}"
        self._write(path, model, vocab, step, score, optimizer, schedule,
                    scaler, epoch, batch, extra, extractor, base_model)

        # Keyed by directory, because the end-of-epoch evaluation can land on
        # the same step the periodic one just used. Appending blindly put the
        # same checkpoint in the list twice and cost a slot out of three.
        kept = [entry for entry in self.best if entry[2] != path]
        self.best = sorted(kept + [(score, step, path)])
        for _score, _step, stale in self.best[self.keep:]:
            shutil.rmtree(stale, ignore_errors=True)
        self.best = self.best[: self.keep]

        if path in [b[2] for b in self.best]:
            self._link_best()
        return path

    def save_last(self, model, vocab: Vocab, step: int, score: float,
                  optimizer=None, schedule=None, scaler=None,
                  epoch: int = 0, batch: int = 0,
                  extra: Optional[dict] = None, extractor=None,
                  base_model: str = "") -> Path:
        """Overwrite ``last/`` with where the run actually is, always.

        ``save`` keeps the best three by validation PER and drops everything
        else, which is wrong on its own for a run whose PER is measuring
        something other than the goal. Here the cut clips end abruptly with no
        stop token while every validation clip ends with one, so PER can drift
        upward while the model is getting better at the task; once three
        checkpoints sit below the current score, nothing is ever written
        again and a nineteen-hour run ends holding hour two. The last weights
        are the one checkpoint you cannot reconstruct afterwards, so they are
        kept unconditionally and separately from the ranking.
        """
        path = self.out_dir / "last"
        self._write(path, model, vocab, step, score, optimizer, schedule,
                    scaler, epoch, batch, extra, extractor, base_model)
        return path

    def _write(self, path: Path, model, vocab: Vocab, step: int, score: float,
               optimizer=None, schedule=None, scaler=None,
               epoch: int = 0, batch: int = 0,
               extra: Optional[dict] = None, extractor=None,
               base_model: str = "") -> None:
        """The bytes of one checkpoint, wherever it is going."""
        import torch

        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path, safe_serialization=True)
        (path / "vocab.json").write_text(
            json.dumps(vocab.tokens, ensure_ascii=False), encoding="utf-8")
        (path / "metrics.json").write_text(
            json.dumps({"per": score, "step": step, "epoch": epoch,
                        "base_model": base_model}, indent=1),
            encoding="utf-8")

        # The feature extractor goes in with the weights. It is not part of
        # the model, but a checkpoint without it cannot be run: the encoder
        # was trained on features computed one particular way, and the
        # checkpoint's own config points at itself rather than at the base
        # model, so there is nothing left to recover it from afterwards.
        # Anyone downloading the pushed model hits the same wall.
        if extractor is not None:
            try:
                extractor.save_pretrained(path)
            except Exception as exc:
                print(f"  (could not save the feature extractor: {exc})")

        # Separate from the weights: resuming needs it, inference does not,
        # and it is several times the size of the model.
        if optimizer is not None:
            torch.save({
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict() if schedule else None,
                "scaler": scaler.state_dict() if scaler else None,
                "step": step, "epoch": epoch, "batch": batch, "per": score,
                "early_head": getattr(model, "early_head", None) and
                              model.early_head.state_dict(),
                **(extra or {}),
            }, path / "trainer_state.pt")

    def _link_best(self) -> None:
        """A stable path to the best, since the directory name moves."""
        marker = self.out_dir / "best.json"
        score, step, path = self.best[0]
        marker.write_text(json.dumps(
            {"per": score, "step": step, "path": path.name}, indent=1),
            encoding="utf-8")

    def latest(self) -> Optional[Path]:
        """The furthest-along checkpoint, for resuming.

        ``last/`` wins when it is ahead, which it almost always is: it is
        written at every evaluation while ``checkpoint-*`` only appears when
        the score improves. Resuming from the best rather than the last would
        silently throw away every step since, which is the whole thing
        ``save_last`` exists to prevent.
        """
        candidates = [(self._step_of(p), p)
                      for p in sorted(self.out_dir.glob("checkpoint-*"))]
        tail = self.out_dir / "last"
        if (tail / "model.safetensors").exists():
            candidates.append((self._step_of(tail), tail))
        if not candidates:
            return None
        # Ties go to the ranked checkpoint: both hold the same step, and that
        # one carries the score the ranking was built from.
        return max(candidates, key=lambda pair: (pair[0], pair[1].name != "last"))[1]

    def _step_of(self, path: Path) -> int:
        """The step a checkpoint directory stopped at, from its own record.

        ``metrics.json`` before ``trainer_state.pt`` because it is always
        written and costs nothing to read, where the state file is optional
        and several gigabytes. The directory name is the last resort, and
        ``last`` has no number in it at all.
        """
        metrics = path / "metrics.json"
        if metrics.exists():
            try:
                return int(json.loads(metrics.read_text(encoding="utf-8"))
                           .get("step", 0))
            except Exception:
                pass
        state = path / "trainer_state.pt"
        if state.exists():
            try:
                import torch

                return int(torch.load(state, map_location="cpu",
                                      weights_only=False).get("step", 0))
            except Exception:
                pass
        digits = "".join(c for c in path.name if c.isdigit())
        return int(digits) if digits else 0

    def push(self, vocab: Vocab, notes: str = "",
             all_kept: bool = True) -> Optional[str]:
        """Publish the kept checkpoints: the best at the root, the rest beside it.

        All of them, not only the best, because the best by validation PER is
        not reliably the best to use -- PER on held-out reciters said 0.0083
        while the join labels were wrong and a leading basmala was being
        deleted. Having the runners-up means a later judgement can be made on
        something other than the one number this run optimised.

        Called after every improvement rather than at the end. A run on a
        machine that can vanish -- a spot VM, a stockout on restart, a crash
        at hour forty -- otherwise ends with nothing published at all, and the
        docstring at the top of cloud/startup.sh claimed the opposite.
        """
        if not self.repo_id or not self.best:
            return None
        from huggingface_hub import HfApi

        score, step, path = self.best[0]
        api = HfApi()
        api.create_repo(self.repo_id, private=self.private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=_model_card(self.repo_id, score, step, vocab,
                                        notes).encode("utf-8"),
            path_in_repo="README.md", repo_id=self.repo_id,
            commit_message=f"Model card (PER {score:.4f})")
        api.upload_folder(
            folder_path=str(path), repo_id=self.repo_id,
            # The optimiser state is for resuming on the machine that made
            # it, not for anyone downloading the model.
            ignore_patterns=["trainer_state.pt"],
            commit_message=f"step {step}, val PER {score:.4f}")
        for other_score, other_step, other_path in (self.best[1:] if all_kept else []):
            api.upload_folder(
                folder_path=str(other_path), repo_id=self.repo_id,
                path_in_repo=f"runner-up/step-{other_step}",
                ignore_patterns=["trainer_state.pt"],
                commit_message=f"runner-up: step {other_step}, "
                               f"val PER {other_score:.4f}")
        # The last weights go up too, under their own path. They are not a
        # runner-up -- they are not ranked at all -- and on a run whose PER
        # drifts for reasons that have nothing to do with the goal they are
        # the ones worth trying first.
        tail = self.out_dir / "last"
        if (tail / "model.safetensors").exists():
            api.upload_folder(
                folder_path=str(tail), repo_id=self.repo_id,
                path_in_repo="last",
                ignore_patterns=["trainer_state.pt"],
                commit_message=f"last: step {self._step_of(tail)}")
        return f"https://huggingface.co/{self.repo_id}"


def _model_card(repo_id: str, score: float, step: int, vocab: Vocab,
                notes: str) -> str:
    return f"""---
license: cc-by-nc-4.0
language:
  - ar
tags:
  - automatic-speech-recognition
  - ctc
  - quran
  - warsh
  - phoneme-recognition
---

# {repo_id}

A CTC phoneme recogniser for Warsh recitation. It writes down what was *said*;
comparing that with the expected text is what detects a mistake.

| | |
|---|---|
| validation PER | **{score:.4f}** |
| step | {step} |
| phonemes | {len(vocab.tokens)} (+ CTC blank) |

Trained on [Haitam03/warsh-v3](https://huggingface.co/datasets/Haitam03/warsh-v3),
labelled with [quranic-phonemizer](https://github.com/QUD-Technologies/quranic-phonemizer)
(MIT). Validation holds out **whole reciters**, so the score is on voices the
model never heard.

## What it does not do

Madd length is not in the inventory: `a:` is `a:` whether held two counts or
six. That is a duration, and it needs a separate head.

It is CTC on purpose. A decoder would memorise the text and emit the correct
word when a reciter says the wrong one, which destroys the thing this is for.

**PER measures transcription of correct recitation.** It does not say whether
errors are detected; that needs recordings containing deliberate mistakes.

{notes}

Built with [warsh-data](https://github.com/hBouanane/warsh-data).
"""


# --------------------------------------------------------------------------
# Training


#: The output layers, which a warm start reinitialises. Everything else --
#: encoder, adapter, feature extractor -- comes from the checkpoint already
#: trained.
HEAD_PREFIXES = ("lm_head", "early_head")


def head_and_encoder(model):
    """Split the parameters into the new output layers and the rest."""
    head, encoder = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        target = head if name.startswith(HEAD_PREFIXES) else encoder
        target.append(param)
    return head, encoder


def freeze_encoder(model, frozen: bool) -> int:
    """Hold everything but the output layers still, or let it move again.

    A reinitialised head begins as noise, and its opening gradients are
    nearly random. Applied to a trained encoder at a rate that suits the
    head, they warp the features the encoder already has -- the failure
    Kumar et al. name, where fine-tuning beats linear probing in
    distribution and loses to it badly outside one. Our validation is two
    reciters the model never hears in training, so it is the out-of-
    distribution case exactly.

    So the encoder is held still until the head is worth fine-tuning
    against, which is what fairseq's freeze_finetune_updates does too. The
    parameters stay in the optimiser throughout: a parameter with no
    gradient is skipped, so freezing costs nothing and releasing needs no
    surgery on the optimiser's groups.
    """
    moved = 0
    for name, param in model.named_parameters():
        wanted = not frozen or name.startswith(HEAD_PREFIXES)
        if param.requires_grad != wanted:
            param.requires_grad = wanted
            moved += 1
    return moved


def build_optimizer(model, lr: float, adam8bit: bool):
    """AdamW, in 8 bits where asked for and available.

    AdamW keeps two fp32 moments per parameter, so a 580M-parameter encoder
    costs about 4.6 GB of optimiser state on top of 2.3 GB of weights and
    2.3 GB of gradients -- 9.2 GB before a single activation, against the
    ~15 GB a Colab T4 actually offers. Quantising the moments to 8 bits takes
    that 4.6 GB to about 1.2 and changes the result very little.

    One group, one rate. An earlier version gave the encoder its own slower
    rate and closed the gap over a long ramp; that is not what the papers
    do, and it did not work. Linear probing then fine-tuning is two phases
    at one rate each -- the head alone while the encoder is frozen, then
    everything together at a rate small enough not to spoil it -- and the
    schedule, not the parameter groups, is where that lives.
    """
    import torch

    groups = model.parameters()
    if adam8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(groups, lr=lr, weight_decay=0.01)
        except ImportError:
            print("  (bitsandbytes not installed; using the 32-bit optimiser)")
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)


def build_schedule(optimizer, warmup: int, steps: int,
                   probe_steps: int = 0, finetune_scale: float = 1.0,
                   release_warmup: int = 200, hold: float = 0.4,
                   final_scale: float = 0.05):
    """Probe the head, then fine-tune everything slower.

    Two phases, because they are two different jobs. While the encoder is
    frozen only the head trains, and a fresh head wants a large rate; once
    the encoder is released, every weight moves together at a rate small
    enough to leave the pretrained features intact. ``finetune_scale`` is
    the second rate as a fraction of the first.

    The release has its own short warmup. A frozen parameter accumulates no
    Adam moments, so the first step after unfreezing divides by a zero
    second moment and lands at nearly the full rate whatever the gradient
    is -- a jolt into exactly the features the probe phase existed to
    protect.

    After that it holds before decaying, which is what fairseq's tri_stage
    does and ours did not: warmup straight into decay spends most of a run
    at a rate chosen for its end. The floor is ``final_scale`` of the peak
    rather than zero, for the same reason.
    """
    import torch

    # With no probe phase there is no handover to ease, so the ordinary
    # warmup is the only ramp there is. Leaving release_warmup in charge
    # here made --warmup silently do nothing.
    if not probe_steps:
        release_warmup = warmup

    def scale(step: int) -> float:
        if step < probe_steps:
            # The head alone, warming up and then held.
            return min(1.0, step / max(1, warmup))

        after = step - probe_steps
        left = max(1, steps - probe_steps)
        if after < release_warmup:
            return finetune_scale * (after / max(1, release_warmup))

        held = release_warmup + hold * left
        if after < held:
            return finetune_scale
        decaying = (after - held) / max(1.0, left - held)
        return finetune_scale * max(final_scale,
                                    1.0 - (1.0 - final_scale) * decaying)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def build_model(vocab: Vocab, model_id: str, early_head_layer: int,
                gradient_checkpointing: bool = False,
                freeze_feature_encoder: bool = False,
                add_adapter: bool = False):
    """Any CTC checkpoint, not one architecture.

    ``AutoModelForCTC`` rather than a named class so the same script can run
    the 580M-parameter encoder this is meant for and a small one for a smoke
    test -- the large model needs about 7 GB for weights and optimiser state
    alone, so a machine that cannot hold it would otherwise be unable to
    exercise any of this code.
    """
    from transformers import AutoConfig, AutoModelForCTC

    config = AutoConfig.from_pretrained(model_id)
    config.vocab_size = len(vocab)
    config.ctc_loss_reduction = "mean"
    # A clip can be too short to hold its label once the encoder has
    # downsampled it; without this one such clip returns an infinite loss and
    # takes the whole run with it.
    config.ctc_zero_infinity = True
    # Off by default. An adapter halves the frame rate, which saves memory,
    # but neither checkpoint ships one -- so turning it on bolts randomly
    # initialised convolutions onto a trained encoder, and in fp16 those
    # produced a non-finite loss on most batches. At 50 Hz against roughly
    # five phonemes a second there are ten frames per phoneme already, which
    # is ample for CTC.
    if add_adapter and hasattr(config, "add_adapter"):
        config.add_adapter = True
    model = AutoModelForCTC.from_pretrained(
        model_id, config=config, ignore_mismatched_sizes=True)
    model.config.mask_time_prob = 0.0  # SpecAugment off, like Muaalem

    if gradient_checkpointing:
        # Non-reentrant, not the default of transformers 4. There the layer's
        # hooks run inside a reentrant checkpoint, which runs the forward
        # with autograd off, so the early head's hook captured a tensor with
        # no history: its loss trained the head's own weights and nothing
        # beneath it. transformers 5 keeps hooks outside the checkpoint;
        # non-reentrant is right under both.
        if hasattr(model, "activation_checkpointing_enable"):
            # transformers 5 renamed it and deprecated the old name.
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:      # transformers < 4.35
                model.gradient_checkpointing_enable()
    if freeze_feature_encoder:
        # The convolutional front end learns low-level acoustics that transfer
        # unchanged; fine-tuning it is the standard thing to skip, and it
        # removes its gradients and optimiser state from the budget.
        for attr in ("freeze_feature_encoder", "freeze_feature_extractor"):
            if hasattr(model, attr):
                getattr(model, attr)()
                print(f"froze the feature encoder ({attr})")
                break
    if early_head_layer:
        _attach_early_head(model, vocab, early_head_layer)
    return model


def _encoder_layers(model):
    """The transformer layer list, whatever the checkpoint calls its trunk."""
    base = getattr(model, model.base_model_prefix, None) or model.base_model
    encoder = getattr(base, "encoder", None)
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    if layers is None:
        raise AttributeError(
            f"cannot find encoder layers on {type(model).__name__}; "
            f"pass --early-head-layer 0 to disable the early head")
    return layers


def _attach_early_head(model, vocab: Vocab, layer: int) -> None:
    """A second CTC head reading an intermediate layer.

    Trained with the same loss, it gives a more literal reading than the final
    head: the deep layers learn the text well enough to repair what they hear,
    and a reader that cannot do that is the one to trust when a mistake is
    suspected. Disagreement between the two is itself the signal.
    """
    import torch

    layers = _encoder_layers(model)
    if layer >= len(layers):
        # Proportional rather than an error: the flag's default suits a deep
        # encoder, and a smaller one should still get an early head somewhere
        # sensible instead of refusing to start.
        layer = max(0, len(layers) // 3)

    model.early_head = torch.nn.Linear(model.config.hidden_size, len(vocab))
    model.early_head_layer = layer
    captured = {}

    def hook(_module, _inputs, output):
        captured["hidden"] = output[0] if isinstance(output, tuple) else output

    layers[layer].register_forward_hook(hook)
    model._captured = captured


#: Cards below this get gradient checkpointing unless told otherwise. The
#: 580M encoder without it keeps every layer's attention for the backward
#: pass, which at 30-second clips is more than an L4's 23 GB holds at any
#: batch size worth training with; an 80 GB card holds it and runs faster
#: without the recomputation.
CHECKPOINT_BELOW_GB = 40.0


def wants_checkpointing(choice: Optional[bool], device: str,
                        total_gb: Optional[float] = None) -> bool:
    """The flag if one was given, otherwise on for a card under 40 GB."""
    if choice is not None:
        return choice
    if device != "cuda":
        return False
    if total_gb is None:
        import torch

        # CUDA_VISIBLE_DEVICES="" leaves is_available() true with no device
        # behind it, so asking for device 0 raises rather than returning
        # nothing -- which is how a cpu smoke test died here.
        if not torch.cuda.device_count():
            return False
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return total_gb < CHECKPOINT_BELOW_GB


def split_rows(features: Dict, lo: int, hi: int) -> Dict:
    """Rows ``lo:hi`` of a padded batch, trimmed to their own longest.

    Batches are length-sorted, so the shorter half of a split is padded out
    to the longer half's width; trimming gives that memory back, which is the
    whole reason for the split. Only along a mask, since without one there is
    no telling padding from silence.
    """
    part = {k: v[lo:hi] for k, v in features.items()}
    mask = part.get("attention_mask")
    if mask is not None and mask.dim() == 2:
        width = int(mask.sum(-1).max())
        if 0 < width < mask.shape[1]:
            for key in ("attention_mask", "input_features", "input_values"):
                if key in part:
                    part[key] = part[key][:, :width]
    labels = part.get("labels")
    if labels is not None and labels.dim() == 2:
        width = max(1, int((labels >= 0).sum(-1).max()))
        part["labels"] = labels[:, :width]
    return part


@dataclass
class BatchOutcome:
    """What became of one batch from the loader."""

    loss: Optional[float] = None   # mean over the clips that trained
    clips: int = 0                 # clips that trained
    skipped: int = 0               # clips that did not fit even alone
    splits: int = 0                # times a batch or part was halved
    resets: int = 0                # out of memory mid-backward: window lost
    nan: bool = False


def fit_batch(features: Dict, compute_loss, backward, zero_grad,
              clip_weight: float, release=None) -> BatchOutcome:
    """Forward and backward one batch, halving it until it fits.

    Skipping a batch that runs out of memory loses its clips for the epoch,
    and since batches are length-sorted the batches that do not fit are the
    long recitations -- so skipping is a silent filter on exactly the data
    that is hardest to get right. Halving keeps them: the two halves cost
    two smaller passes and hold no more memory than either alone. Only a
    clip that will not fit by itself is dropped.

    The loss of each part is weighted by its share of clips,
    ``clip_weight * n``, with ``clip_weight = 1 / (batch_size * accum)``.
    For a full batch that is the familiar ``loss / accum``; for halves it sums
    to the same gradient the whole batch would have given, so splitting
    changes the arithmetic and not the training.

    Out of memory in the *forward* pass costs nothing: no gradient has been
    touched. In the *backward* pass some parameters already hold part of this
    batch's gradient and there is no telling which, so the accumulated
    gradient is cleared rather than double-counted. That loses the earlier
    batches of the accumulation window, which is why it is counted
    separately; a card set up with checkpointing should rarely see one.
    """
    import torch

    outcome = BatchOutcome()
    total = 0.0

    def attempt(part: Dict) -> None:
        nonlocal total
        n = int(part["labels"].shape[0])
        loss, in_backward, failed = None, False, False
        try:
            loss = compute_loss(part)
            in_backward = True
            backward(loss * (clip_weight * n))
            value = float(loss.detach().float())
        except torch.cuda.OutOfMemoryError:
            failed = True
        # Cleaned up outside the handler: inside it the traceback still holds
        # every frame of the failed forward, activations included, and
        # emptying the cache there frees nothing.
        loss = None
        if not failed:
            if value != value:
                outcome.nan = True
            else:
                total += value * n
                outcome.clips += n
            return
        if release is not None:
            release()
        if in_backward:
            zero_grad()
            outcome.resets += 1
        if n == 1:
            outcome.skipped += 1
            return
        outcome.splits += 1
        half = n // 2
        attempt(split_rows(part, 0, half))
        attempt(split_rows(part, half, n))

    attempt(features)
    if outcome.clips:
        outcome.loss = total / outcome.clips
    return outcome


def has_gradient(model) -> bool:
    return any(p.grad is not None for p in model.parameters())


def _forget_capture(model) -> None:
    """Drop the early head's captured activation.

    Left in place it outlives its batch, and from a forward that failed it
    still holds the graph of every layer beneath it -- which the next batch
    then has to fit around, so one out-of-memory batch made the next more
    likely to fail too.
    """
    captured = getattr(model, "_captured", None)
    if captured is not None:
        captured.clear()


def evaluate(model, loader, vocab, device, limit: int = 0,
             also: int = 0) -> Dict[str, float]:
    """PER over the loader, and optionally over its first ``also`` clips.

    Both from one pass. The periodic evaluation scores a fixed slice and the
    end of an epoch scores everything, and the two are not the same
    quantity -- different clips, different mean. Ranking an epoch's
    checkpoint by the whole set against a list built from the slice compares
    numbers that were never comparable, so the slice is carried alongside
    and the choosing is done on it.
    """
    import torch

    model.eval()
    scores, seen = [], 0
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            features, references, _ids = batch
            features = {k: v.to(device) for k, v in features.items()}
            labels = features.pop("labels")
            logits = model(**features).logits
            predicted = logits.argmax(-1).cpu().numpy()
            for row, reference in zip(predicted, references):
                scores.append(per(reference, vocab.decode(row.tolist())))
            seen += len(references)
            if limit and seen >= limit:
                break
    _forget_capture(model)
    model.train()
    out = {"per": float(np.mean(scores)) if scores else 1.0, "clips": seen}
    if also:
        head = scores[:also]
        out["per_slice"] = float(np.mean(head)) if head else 1.0
        out["clips_slice"] = len(head)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="out/dataset",
                        help="directory holding train/val/test.jsonl and vocab.json")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--local", help="pulled shards, to avoid the network")
    parser.add_argument("--sources", metavar="DIR",
                        help="source recordings as 16 kHz flac, laid out as "
                             "<reciter>/<name>.flac. A joined clip is then cut "
                             "from the recording as one span, with the pause "
                             "the reciter took, instead of being assembled "
                             "from the stored pieces")
    parser.add_argument("--spans", metavar="PATH", default="out/spans.jsonl",
                        help="where each segment sits in its recording "
                             "(default: out/spans.jsonl); needed with --sources")
    parser.add_argument("--gaps", metavar="PATH", default="out/gaps.json",
                        help="measured pause lengths per reciter, for the "
                             "joins that cannot be cut from the recording")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="out/model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cut-repeats", type=int, default=1,
                        help="copies of each cut clip per epoch, each pinned "
                             "to a different stored word end. Default 1, one "
                             "cut point a clip an epoch")
    parser.add_argument("--freeze-encoder-steps", type=int, default=0,
                        help="hold everything but the output layers still for "
                             "this many steps, so the reinitialised head is "
                             "fitted before the pretrained features are "
                             "allowed to move. 0 trains everything from the "
                             "first step")
    parser.add_argument("--finetune-lr", type=float, default=None,
                        help="the rate for every weight once the encoder is "
                             "released. Lower than --lr, which applies to the "
                             "head alone while it is frozen. Default: --lr")
    parser.add_argument("--detect-from", type=int, default=0,
                        help="step at which to start comparing what the model "
                             "hears against the label's length. 0 is off. "
                             "Early on a CTC emits almost nothing, so it "
                             "cannot hear more than the label holds and the "
                             "check is silent rather than wrong -- but there "
                             "is no sense paying for it")
    parser.add_argument("--detect-extra", type=int, default=4,
                        help="tokens heard beyond the label before a clip is "
                             "written to the suspect list")
    parser.add_argument("--detect-mask-extra", type=int, default=8,
                        help="tokens heard beyond the label before the clip "
                             "is also dropped from the loss. Wider than "
                             "--detect-extra: recording a clip wrongly costs "
                             "a line in a file, dropping one costs the data")
    parser.add_argument("--suspects", metavar="PATH",
                        help="where to write the clips whose label looks "
                             "shorter than their audio (default: alongside "
                             "--out)")
    parser.add_argument("--release-warmup", type=int, default=200,
                        help="warmup after the encoder is released. A frozen "
                             "parameter holds no Adam moments, so its first "
                             "step lands at nearly the full rate whatever the "
                             "gradient")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-seconds", type=float, default=30.0,
                        help="leave out clips longer than this")
    parser.add_argument("--max-batch-seconds", type=float, default=0.0,
                        help="cap a batch's padded audio (clips x longest) "
                             "as well as its count, so long clips come fewer "
                             "at a time; 0 for a fixed count")
    parser.add_argument("--scramble", type=float, default=0.20,
                        help="share of clips whose order is scrambled")
    parser.add_argument("--early-head-layer", type=int, default=8,
                        help="0 disables the early CTC head")
    parser.add_argument("--early-head-weight", type=float, default=0.3)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--grad-checkpointing",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="trade compute for memory; on by default for a "
                             "card under 40 GB")
    parser.add_argument("--precision", default="auto",
                        choices=("auto", "fp32", "fp16", "bf16"),
                        help="auto picks bf16 where native, else fp16; fp32 "
                             "is the fallback when the nan count is high")
    parser.add_argument("--add-adapter", action="store_true",
                        help="halve the frame rate with a fresh adapter; "
                             "costs stability in fp16")
    parser.add_argument("--adam8bit", action="store_true",
                        help="8-bit AdamW; ~3.4 GB less state on a 580M model")
    parser.add_argument("--freeze-feature-encoder", action="store_true",
                        help="do not fine-tune the convolutional front end")
    parser.add_argument("--wandb", metavar="PROJECT",
                        help="log to Weights & Biases under this project")
    parser.add_argument("--run-name", help="name for the wandb run")
    parser.add_argument("--sort-by-length", action="store_true", default=True,
                        help="batch similar lengths together, capping peak memory")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-clips", type=int, default=2000,
                        help="clips per validation pass (default: 2000). Was "
                             "400, which is too few to tell a real change from "
                             "noise: at a phone error around 1%%, 400 clips of "
                             "roughly 60 phonemes hold a few hundred errors, "
                             "and the run would chase their sampling noise")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only N training clips, for a smoke test")
    parser.add_argument("--keep", type=int, default=3,
                        help="how many best checkpoints to keep (default: 3)")
    parser.add_argument("--push", metavar="REPO",
                        help="publish the best checkpoint to this HF model repo")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--max-oom", type=int, default=50,
                        help="give up after this many clips too long to fit "
                             "even one at a time (default: 50)")
    parser.add_argument("--resume", nargs="?", const="auto", default=None,
                        help="resume from a checkpoint; bare --resume finds "
                             "the latest in --out")
    args = parser.parse_args(argv)

    import os

    # Before torch starts the allocator, which reads it once. Length-sorted
    # batches change shape constantly, and without expandable segments the
    # cache fragments until a batch that fits in total does not fit in any
    # one free block.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoFeatureExtractor, get_linear_schedule_with_warmup

    data = Path(args.data)
    vocab = Vocab.load(data / "vocab.json")
    print(f"vocabulary: {len(vocab)} symbols (including the CTC blank)")

    train_clips = read_examples(data / "train.jsonl", args.max_seconds)
    val_clips = read_examples(data / "val.jsonl", args.max_seconds)

    # Clips that stop mid-phrase, built separately because choosing where to
    # cut each one needs a forced alignment pass. Training only: they teach
    # the model that audio can end anywhere, and measuring on them would mean
    # scoring against a held-out set that has no such clips in it.
    cuts = data / "cuts.jsonl"
    if cuts.exists():
        extra = read_examples(cuts, args.max_seconds)
        # Each cut clip stores every safe word end the aligner found, around
        # five of them. One copy uses one of those per epoch, so a short run
        # leaves most of them unseen; a copy per cut point, each pinned to a
        # different one, spends them all within the epoch instead.
        if args.cut_repeats > 1:
            spread = []
            for clip in extra:
                have = max(1, len(clip.cut_options))
                picks = min(args.cut_repeats, have)
                # Spread across the clip rather than taking the first few. A
                # clip with twelve safe word ends and five copies should cut
                # early, middle and late, not five times in its opening -- the
                # options are ordered by position, so the first k cluster at
                # the start and the model would see the tail of such clips
                # only in the rare epoch that drew it.
                spread += [dataclasses.replace(clip, cut_pick=i * have // picks)
                           for i in range(picks)]
            extra = spread
        stopped = sum(1 for c in extra if c.tail_seconds > 0)
        train_clips += extra
        points = sum(len(c.cut_options) for c in extra)
        print(f"cuts : {len(extra)} clips that stop mid-phrase "
              f"({stopped} of them on a sounded ending, with the stop token)")
        if args.cut_repeats > 1:
            print(f"       {args.cut_repeats} copies a clip, each pinned to a "
                  f"different word end", flush=True)
        del points

    if args.limit:
        train_clips = train_clips[: args.limit]
        val_clips = val_clips[: max(32, args.limit // 10)]
    print(f"train: {len(train_clips)} clips "
          f"({sum(c.seconds for c in train_clips)/3600:.1f} h)")
    print(f"val  : {len(val_clips)} clips "
          f"({sum(c.seconds for c in val_clips)/3600:.1f} h)")

    spans, gaps = {}, {}
    if args.sources:
        for line in Path(args.spans).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                spans[row["segment_id"]] = (row["start_ms"], row["end_ms"])
        if Path(args.gaps).exists():
            gaps = json.loads(Path(args.gaps).read_text(encoding="utf-8"))
        print(f"{len(spans):,} segment positions, "
              f"pauses measured for {len(gaps)} reciters")
    store = ClipStore(args.repo, Path(args.local) if args.local else None,
                      sources=Path(args.sources) if args.sources else None,
                      spans=spans, gaps=gaps)
    # A checkpoint of our own may not carry one: the trainer saved weights and
    # a vocabulary and nothing else until recently, so warm-starting from
    # warsh-ctc-v1 died here with "Can't load feature extractor". The base
    # model's is the right one anyway -- the extractor is fixed by the
    # architecture, not learned.
    try:
        processor = AutoFeatureExtractor.from_pretrained(args.model)
    except Exception:
        print(f"  (no feature extractor in {args.model}; using {DEFAULT_MODEL})")
        processor = AutoFeatureExtractor.from_pretrained(DEFAULT_MODEL)

    train_set = CorpusDataset(train_clips, store, vocab,
                              augment=not args.no_augment,
                              scramble_prob=args.scramble)
    val_set = CorpusDataset(val_clips, store, vocab, augment=False,
                            scramble_prob=0.0)

    def loader(dataset, clips, shuffle):
        sampler = LengthBucketSampler([c.seconds for c in clips],
                                      args.batch_size, shuffle=shuffle,
                                      max_batch_seconds=args.max_batch_seconds)
        return DataLoader(
            dataset, batch_sampler=sampler, num_workers=args.workers,
            worker_init_fn=worker_init if args.workers else None,
            collate_fn=functools.partial(collate, processor=processor),
            pin_memory=torch.cuda.is_available()), sampler

    train_loader, train_sampler = loader(train_set, train_clips, True)
    val_loader, _ = loader(val_set, val_clips, False)

    device = ("cuda" if torch.cuda.is_available() and torch.cuda.device_count()
              else "cpu")
    checkpointing = wants_checkpointing(args.grad_checkpointing, device)
    model = build_model(vocab, args.model, args.early_head_layer,
                        checkpointing,
                        args.freeze_feature_encoder,
                        args.add_adapter).to(device)
    print(f"device: {device}")
    if device == "cuda":
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        how = ("asked for" if args.grad_checkpointing is not None
               else f"auto, {total_gb:.0f} GB card")
        print(f"gradient checkpointing: {'on' if checkpointing else 'off'} "
              f"({how})", flush=True)

    steps = max(1, len(train_loader) // args.accum) * args.epochs
    optimizer = build_optimizer(model, args.lr, args.adam8bit)
    finetune_lr = args.finetune_lr if args.finetune_lr else args.lr
    schedule = build_schedule(optimizer, args.warmup, steps,
                              probe_steps=args.freeze_encoder_steps,
                              finetune_scale=finetune_lr / args.lr,
                              release_warmup=args.release_warmup)
    if args.freeze_encoder_steps:
        freeze_encoder(model, True)
        head = [n for n, _ in model.named_parameters()
                if n.startswith(HEAD_PREFIXES)]
        print(f"encoder frozen for {args.freeze_encoder_steps} step(s): "
              f"{len(head)} head tensor(s) at {args.lr:g}, then everything "
              f"at {finetune_lr:g}", flush=True)
    else:
        print(f"learning rate: {args.lr:g} on every weight", flush=True)
    tracker = Tracker(
        project=args.wandb, name=args.run_name,
        config={k: v for k, v in vars(args).items() if k != "wandb"},
    ).start()

    amp_dtype = _autocast_dtype(device, args.precision)
    # The scaler exists for fp16's narrow range; bf16 has float32's exponent
    # and needs none, and enabling it there only costs skipped steps.
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is torch.float16)
    print(f"precision: {str(amp_dtype).split('.')[-1] if amp_dtype else 'fp32'}"
          + ("  (grad scaler on)" if scaler.is_enabled() else ""))

    #: What decides an epoch's batches. Resuming mid-epoch drops a prefix of
    #: them, which lands in the right place only if they are the same batches.
    batching = {"batch_size": args.batch_size,
                "max_batch_seconds": args.max_batch_seconds}
    out_dir = Path(args.out)
    checkpoints = Checkpoints(out_dir, keep=args.keep, repo_id=args.push,
                              private=args.private)
    step = 0
    first_epoch = 0
    skip_batches = 0

    if args.resume:
        resume_from = (checkpoints.latest() if args.resume == "auto"
                       else Path(args.resume))
        if resume_from and (resume_from / "trainer_state.pt").exists():
            step, first_epoch, skip_batches = _resume(
                model, optimizer, schedule, scaler, resume_from, device,
                batching=batching)
            # The sampler is seeded by (seed, epoch), so an epoch's batch
            # order is reproducible and a prefix can be dropped to land where
            # the run stopped. Without this a stop late in a long epoch
            # repeats nearly all of it.
            train_sampler.skip = skip_batches
            print(f"resumed from {resume_from} at step {step}, epoch "
                  f"{first_epoch}, skipping {skip_batches} batch(es) already "
                  f"seen this epoch", flush=True)
        else:
            print(f"nothing to resume from in {out_dir}; starting fresh",
                  flush=True)
    if checkpoints.best:
        print(f"{len(checkpoints.best)} checkpoint(s) already kept, "
              f"best PER {checkpoints.best_score:.4f}", flush=True)

    started = time.time()
    nan_losses = 0
    #: Out-of-memory bookkeeping: batches halved to fit, clips that would not
    #: fit even alone, and accumulation windows cleared by a failure mid-
    #: backward. Only the last two lose data.
    split_batches = skipped_clips = lost_windows = 0
    warned = []
    #: Clips the model heard more of than their label holds. Appended as the
    #: run goes and flushed at every evaluation, because the whole point is
    #: to still have the list if the machine disappears.
    suspects: List[dict] = []
    suspect_path = Path(args.suspects) if args.suspects else out_dir / "suspects.jsonl"

    def flush_suspects() -> int:
        if not suspects:
            return 0
        suspect_path.parent.mkdir(parents=True, exist_ok=True)
        with suspect_path.open("a", encoding="utf-8", newline="\n") as handle:
            for row in suspects:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        written = len(suspects)
        suspects.clear()
        return written

    clip_weight = 1.0 / (args.batch_size * args.accum)

    def compute_loss(part):
        ids = part.get("_ids")
        inputs = {k: v for k, v in part.items() if not k.startswith("_")}
        with torch.amp.autocast("cuda", dtype=amp_dtype,
                                enabled=amp_dtype is not None):
            # Labels are kept out of the model call and the loss computed
            # here instead, so it arrives one value per clip. Averaged over
            # every clip it is the same number the model would have
            # returned.
            labels = inputs.pop("labels")
            output = model(**inputs)
            mask = inputs.get("attention_mask")
            per_clip = ctc_per_clip(model, output.logits, labels, mask)

            keep = None
            if args.detect_from and step >= args.detect_from:
                frames = _frame_lengths(model, output.logits, mask)
                heard = heard_lengths(output.logits, frames)
                over = (heard - (labels >= 0).sum(-1)).tolist()
                for n, extra in enumerate(over):
                    if extra >= args.detect_extra and ids:
                        suspects.append({
                            "id": ids[n], "step": step, "over": int(extra)})
                drop = torch.tensor(
                    [e >= args.detect_mask_extra for e in over],
                    device=per_clip.device)
                # Never mask a whole batch: a window with nothing in it
                # steps on no gradient, and a batch where every clip looks
                # wrong is more likely the model than the data.
                if bool(drop.any()) and not bool(drop.all()):
                    keep = ~drop

            chosen = per_clip[keep] if keep is not None else per_clip
            loss = chosen.mean()

            if args.early_head_layer and getattr(model, "_captured", None):
                hidden = model._captured.pop("hidden", None)
                if hidden is not None:
                    early = model.early_head(hidden)
                    early_clip = ctc_per_clip(
                        model, early, labels, mask,
                        input_lengths=_ratio_lengths(early, mask))
                    early_loss = (early_clip[keep] if keep is not None
                                  else early_clip).mean()
                    loss = loss + args.early_head_weight * early_loss
        return loss

    def backward(scaled):
        scaler.scale(scaled).backward()
        # Checkpointing replays the layer during backward, and the hook
        # captures the replay; nothing reads it.
        _forget_capture(model)

    def release():
        _forget_capture(model)
        if device == "cuda":
            torch.cuda.empty_cache()

    # from_pretrained hands the model back in eval mode, and until the first
    # validation called model.train() it stayed there. That turned off
    # dropout and SpecAugment for the opening thousand steps, and with them
    # gradient checkpointing, which the library applies only in training
    # mode -- so --grad-checkpointing did nothing while the first batches
    # were running out of memory for want of it.
    model.train()

    for epoch in range(first_epoch, args.epochs):
        train_set.epoch = epoch
        train_sampler.epoch = epoch
        running = []
        for i, batch in enumerate(train_loader):
            if batch is None:
                continue
            features, _references, clip_ids = batch
            features = {k: v.to(device) for k, v in features.items()}
            # Carried in the batch so a clip can still be named after
            # fit_batch halves it; split_rows slices a list the same way it
            # slices a tensor. The underscore keeps it out of the model call.
            features["_ids"] = list(clip_ids)

            outcome = fit_batch(
                features, compute_loss, backward,
                lambda: optimizer.zero_grad(set_to_none=True),
                clip_weight, release)
            del features

            if outcome.splits:
                split_batches += 1
                if split_batches % 50 == 1:
                    print(f"  split {split_batches} batch(es) to fit memory",
                          flush=True)
            if outcome.resets:
                lost_windows += outcome.resets
                print(f"  out of memory during backward: cleared the "
                      f"gradient of {lost_windows} accumulation window(s) "
                      f"so far", flush=True)
            if outcome.skipped:
                skipped_clips += outcome.skipped
                print(f"  {skipped_clips} clip(s) too long to fit even "
                      f"alone; skipped", flush=True)
                if skipped_clips > args.max_oom:
                    raise RuntimeError(
                        f"{skipped_clips} clips would not fit on this card "
                        f"even one at a time (torch.cuda.OutOfMemoryError). "
                        f"Lower --max-seconds from {args.max_seconds}, or add "
                        f"--grad-checkpointing if it is off. --batch-size "
                        f"and --max-batch-seconds cannot help a clip alone.")

            if outcome.nan:
                # NaN. Under fp16 a clip too short for its label after
                # downsampling produces one, and the grad scaler correctly
                # skips that step -- but a single NaN in the running mean
                # makes every reported loss NaN thereafter, so the one number
                # anyone watches stops saying anything. Counted instead.
                nan_losses += 1
            if outcome.loss is not None:
                running.append(outcome.loss)

            if (i + 1) % args.accum == 0 and not has_gradient(model):
                # The whole window failed. Stepping on no gradient would
                # still move the schedule, and under fp16 the scaler refuses
                # a step it recorded nothing for.
                continue
            if (i + 1) % args.accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
                step += 1

                # Released on the step boundary, not inside the window, so
                # no accumulation window is half frozen and half not.
                if (args.freeze_encoder_steps
                        and step == args.freeze_encoder_steps):
                    moved = freeze_encoder(model, False)
                    print(f"  step {step}: encoder released, {moved} tensor(s) "
                          f"now training at {finetune_lr:g}", flush=True)

                if step % args.log_every == 0:
                    elapsed = time.time() - started
                    recent = running[-200:]
                    shown = f"{np.mean(recent):.3f}" if recent else "n/a"
                    note = f"  ({nan_losses} nan)" if nan_losses else ""
                    print(f"  epoch {epoch} step {step}/{steps}  "
                          f"loss {shown}{note}  {elapsed/60:.0f}m", flush=True)
                    _warn_if_unstable(step, nan_losses, amp_dtype, warned)
                    tracker.log({
                        "train/loss": float(np.mean(recent)) if recent else None,
                        "train/nan_share": nan_losses / max(1, i + 1),
                        "train/lr": schedule.get_last_lr()[0],
                        "train/nan_batches": nan_losses,
                        "train/oom_split_batches": split_batches,
                        "train/oom_skipped_clips": skipped_clips,
                        "train/oom_lost_windows": lost_windows,
                        "train/epoch": epoch,
                        "train/gpu_gb": (torch.cuda.max_memory_allocated() / 2**30
                                         if device == "cuda" else 0),
                    }, step=step)

                if args.eval_every and step % args.eval_every == 0:
                    scores = evaluate(model, val_loader, vocab, device,
                                      args.eval_clips)
                    saved = checkpoints.save(model, vocab, step, scores["per"],
                                             optimizer, schedule, scaler,
                                             epoch, batch=i + 1,
                                             extra={"batching": batching}, extractor=processor, base_model=args.model)
                    kept = flush_suspects()
                    if kept:
                        print(f"  {kept} clip(s) heard longer than their "
                              f"label; appended to {suspect_path.name}",
                              flush=True)
                    checkpoints.save_last(model, vocab, step, scores["per"],
                                          optimizer, schedule, scaler,
                                          epoch, batch=i + 1,
                                          extra={"batching": batching},
                                          extractor=processor,
                                          base_model=args.model)
                    print(f"  >> val PER {scores['per']:.4f} on "
                          f"{scores['clips']} clips"
                          + (f"  saved {saved.name}" if saved else "")
                          + "  last written",
                          flush=True)
                    tracker.log({"val/per": scores["per"],
                                 "val/best_per": checkpoints.best_score},
                                step=step)
                    # Published as the run goes, not at the end: a spot VM can
                    # vanish, a restart can hit a stockout, and a crash at hour
                    # forty would otherwise leave nothing on the Hub at all.
                    # Pushed whether or not the score improved: "last" moved
                    # even when nothing earned a ranked slot, and that is
                    # exactly the run where the ranked three are stale.
                    if args.push:
                        try:
                            checkpoints.push(
                                vocab, notes=f"Trained from `{args.model}`.")
                        except Exception as exc:
                            print(f"  (push failed: {exc})", flush=True)

        scores = evaluate(model, val_loader, vocab, device,
                          also=args.eval_clips)
        # Epoch finished, so the next one starts from its own beginning.
        # Ranked on the slice, which is what every other checkpoint in the
        # list was ranked on. The number over the whole set is the one worth
        # reading, and it is reported rather than compared.
        ranked_on = scores.get("per_slice", scores["per"])
        saved = checkpoints.save(model, vocab, step, ranked_on,
                                 optimizer, schedule, scaler, epoch + 1,
                                 batch=0, extra={"batching": batching}, extractor=processor, base_model=args.model)
        checkpoints.save_last(model, vocab, step, scores["per"],
                              optimizer, schedule, scaler, epoch + 1, batch=0,
                              extra={"batching": batching},
                              extractor=processor, base_model=args.model)
        print(f"epoch {epoch} done: val PER {scores['per']:.4f} on all "
              f"{scores['clips']} clips, {ranked_on:.4f} on the "
              f"{scores.get('clips_slice', 0)} it is ranked by"
              + (f"  saved {saved.name}" if saved else "")
              + "  last written", flush=True)
        tracker.log({"val/per_full": scores["per"], "val/epoch": epoch},
                    step=step)

    print("")
    if split_batches:
        print(f"split {split_batches} batch(es) to fit memory; their clips "
              f"all trained")
    if skipped_clips:
        print(f"skipped {skipped_clips} clip(s) too long to fit even alone")
    if lost_windows:
        print(f"cleared {lost_windows} accumulation window(s) after running "
              f"out of memory mid-backward")
    if nan_losses:
        print(f"{nan_losses} batch(es) gave a non-finite loss and were skipped "
              f"by the grad scaler")
    print(f"kept {len(checkpoints.best)} checkpoint(s) in {out_dir}:")
    for score, at, path in checkpoints.best:
        print(f"  {path.name}   val PER {score:.4f}")
    if (out_dir / "last" / "model.safetensors").exists():
        print(f"  last         step {checkpoints._step_of(out_dir / 'last')} "
              f"(unranked, where the run finished)")

    tracker.summary({"best_per": checkpoints.best_score,
                     "nan_batches": nan_losses,
                     "oom_split_batches": split_batches,
                     "oom_skipped_clips": skipped_clips,
                     "oom_lost_windows": lost_windows})

    if args.push:
        url = checkpoints.push(vocab, notes=f"Trained from `{args.model}`.")
        print(f"pushed best to {url}")
        tracker.summary({"model": url})
    tracker.finish()
    return 0


def _autocast_dtype(device: str, precision: str = "auto"):
    """bfloat16 where the card has it, float16 otherwise, None on CPU.

    fp16's exponent range is narrow enough that a transformer's attention can
    overflow to inf and then NaN; the grad scaler skips those steps, so the
    run survives but the work is thrown away. bf16 has float32's range and
    does not.

    ``torch.cuda.is_bf16_supported()`` alone will not do: on pre-Ampere cards
    it answers True on the strength of *emulated* bf16, which runs and is far
    slower than fp16. The compute capability is the honest test, and this
    repo already decides it the same way in the segmenter.
    """
    import torch

    if device != "cuda" or precision == "fp32":
        return None
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    try:
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.bfloat16
    except TypeError:
        major, _minor = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
    return torch.float16


def _warn_if_unstable(step: int, nan_losses: int, amp_dtype, warned: list,
                      threshold: float = 0.2) -> None:
    """Say it loudly when fp16 is discarding a large share of the work.

    A few non-finite losses are fp16 being fp16. A large fraction is a
    different thing, and it is worse than slow: the grad scaler skips those
    steps, so if the batches that overflow are systematically the longer or
    louder ones, the gradient is computed on a filtered subset of the data.
    The run still finishes and the loss curve still descends, which is why
    this needs saying rather than counting.

    Measured here on wav2vec2: fp16 discarded 44% of batches where fp32
    discarded none.
    """
    import torch

    if warned or amp_dtype is not torch.float16 or step < 100:
        return
    share = nan_losses / max(1, step)
    if share < threshold:
        return
    warned.append(True)
    print("", flush=True)
    print(f"  !! {share:.0%} of steps have given a non-finite loss and were "
          f"skipped.", flush=True)
    print(f"  !! fp16 is discarding much of this run, and if the batches that "
          f"overflow", flush=True)
    print(f"  !! are the longer ones the gradient is biased, not merely "
          f"slower.", flush=True)
    print(f"  !! Restart with --precision fp32 --resume (add --adam8bit "
          f"--grad-checkpointing", flush=True)
    print(f"  !! if memory is tight). This card has no native bf16 to fall "
          f"back on.", flush=True)
    print("", flush=True)


def _resume(model, optimizer, schedule, scaler, path: Path, device,
            batching: Optional[dict] = None):
    """Restore weights and the optimiser's state, not just the weights.

    Dropping the optimiser moments and the schedule position restarts the
    learning rate and the momentum from nothing, which makes a resumed run
    measurably worse than an uninterrupted one -- and silently so, since the
    loss recovers after a while and nothing says why it dipped.
    """
    import torch
    from safetensors.torch import load_file

    weights = path / "model.safetensors"
    if weights.exists():
        model.load_state_dict(load_file(str(weights)), strict=False)

    state = torch.load(path / "trainer_state.pt", map_location=device,
                       weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if state.get("schedule") and schedule is not None:
        schedule.load_state_dict(state["schedule"])
    if state.get("scaler") and scaler is not None:
        scaler.load_state_dict(state["scaler"])
    if state.get("early_head") and hasattr(model, "early_head"):
        model.early_head.load_state_dict(state["early_head"])
    batch = state.get("batch", 0)
    saved = state.get("batching")
    if batch and batching and saved and saved != batching:
        # The skip counts batches, and other settings cut the epoch into
        # other batches: skipping the same number would land somewhere else.
        print(f"  batching changed since the checkpoint ({saved} -> "
              f"{batching}); restarting epoch {state.get('epoch', 0)} from "
              f"its first batch rather than skipping to the wrong place",
              flush=True)
        batch = 0
    return (state.get("step", 0), state.get("epoch", 0), batch)


def _frame_lengths(model, logits, attention_mask):
    """How many of each row's frames are audio rather than padding."""
    import torch

    frames = logits.shape[1]
    if attention_mask is None:
        return torch.full((logits.shape[0],), frames, dtype=torch.long,
                          device=logits.device)
    lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1))
    return lengths.to(torch.long).clamp(min=1, max=frames)


def _ratio_lengths(logits, attention_mask):
    """Frame lengths for a head that reads an encoder layer directly.

    The early head sits below the adapter, so the model's own length
    function -- which accounts for the adapter's downsampling -- is the
    wrong answer for it. Scaling by the mask's filled share is the right
    one at whatever rate this layer runs.
    """
    import torch

    frames = logits.shape[1]
    if attention_mask is None:
        return torch.full((logits.shape[0],), frames, dtype=torch.long,
                          device=logits.device)
    ratio = attention_mask.sum(-1).float() / attention_mask.shape[-1]
    return (ratio * frames).long().clamp(min=1, max=frames)


def ctc_per_clip(model, logits, labels, attention_mask=None,
                 input_lengths=None):
    """One CTC loss per clip, divided by its label length.

    This is the quantity the "mean" reduction averages -- PyTorch divides
    each clip by its target length before taking the batch mean -- so the
    mean of what comes back here is the loss the model computes internally,
    and a batch with nothing masked trains exactly as it did before.

    Per clip rather than reduced because a clip whose label does not cover
    its audio should contribute no gradient, and it arrives in a batch with
    seven others that should.
    """
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
    if input_lengths is None:
        input_lengths = _frame_lengths(model, logits, attention_mask)
    mask = labels >= 0
    target_lengths = mask.sum(-1)
    targets = labels.masked_select(mask)
    with torch.backends.cudnn.flags(enabled=False):
        raw = F.ctc_loss(log_probs, targets, input_lengths.cpu(),
                         target_lengths.cpu(), blank=0, reduction="none",
                         zero_infinity=True)
    return raw / target_lengths.clamp(min=1).to(raw.dtype)


def heard_lengths(logits, input_lengths):
    """Tokens a greedy CTC decode would emit for each clip.

    Collapse the repeats, drop the blanks, count what is left -- the length
    of the transcript without building it. Padding frames are excluded: they
    decode to something, and whatever it is was not recited.
    """
    import torch

    ids = logits.argmax(-1)
    changed = torch.ones_like(ids, dtype=torch.bool)
    changed[:, 1:] = ids[:, 1:] != ids[:, :-1]
    live = (torch.arange(ids.shape[1], device=ids.device)[None, :]
            < input_lengths[:, None])
    return (changed & (ids != 0) & live).sum(-1)


def _ctc_loss(logits, labels, attention_mask=None):
    """CTC for the early head, matching the main head's conventions.

    ``attention_mask`` is not optional in practice.  Taking the padded width
    as every item's input length hands a short clip in a mixed-length batch a
    long stretch of padding to align into, which is alignment space the audio
    does not have; the loss then stops reflecting what the model heard.  The
    main head's loss, computed inside the model, derives its lengths from the
    mask, and this one has to agree with it.

    The length is scaled by the ratio rather than copied, because this head
    reads an encoder layer while the main head reads the adapter's output --
    the two run at different frame rates whenever an adapter downsamples.
    """
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    frames = logits.shape[1]
    if attention_mask is not None:
        ratio = attention_mask.sum(-1).float() / attention_mask.shape[-1]
        input_lengths = (ratio * frames).long().clamp(min=1, max=frames)
    else:
        input_lengths = torch.full((logits.shape[0],), frames,
                                   dtype=torch.long, device=logits.device)

    mask = labels >= 0
    target_lengths = mask.sum(-1)
    targets = labels.masked_select(mask)
    with torch.backends.cudnn.flags(enabled=False):
        return F.ctc_loss(log_probs, targets, input_lengths.cpu(),
                          target_lengths.cpu(), blank=0, reduction="mean",
                          zero_infinity=True)


if __name__ == "__main__":
    sys.exit(main())
