"""From clips to padded batches: cut, scrambled and augmented as they load."""

from __future__ import annotations

import dataclasses
import random
from typing import List, Sequence

import numpy as np

from .audio import ClipStore
from .clips import PAUSE, SAMPLE_RATE, Clip, Vocab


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
