"""The phone's model as a Zipformer, icefall's small one, made to stream.

The encoder and its optimiser are the authors' (``zipformer_icefall/``). What
is here is the sound going in, the sounds coming out, and hearing it chunk by
chunk. It answers the same calls as ``student.Student`` and at the same rate,
one output to 40 ms, so the trainer does not care which it has.

Every chunk size it is trained at looks back a fixed way and never at the
whole clip. icefall trains some batches on the whole clip as well; here that
would be lessons in guessing a word from its ayah.

It needs 60 ms beyond the end of a chunk before it can answer it.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "zipformer_icefall"))

from optim import Eden, ScaledAdam  # noqa: E402
from scaling import ScheduledFloat  # noqa: E402
from student import (FRAME, HOP, MELS, WINDOW, Features,  # noqa: E402
                     KaldiFeatures, Student)
from subsampling import Conv2dSubsampling  # noqa: E402
from zipformer import Zipformer2  # noqa: E402

BEFORE, AFTER = 8, 6
"""Mel frames of silence put before and after a clip. Eight before, so that a
frame is made of what came before it; six after, for the one layer that looks
ahead, so that a clip ends the same alone as padded in a batch."""


@dataclass
class Config:
    kind: str = "zipformer"
    vocab: int = 73
    layers: Tuple[int, ...] = (2, 2, 2, 2, 2, 2)
    width: Tuple[int, ...] = (192, 256, 256, 256, 256, 256)
    unmasked: Tuple[int, ...] = (192, 192, 192, 192, 192, 192)
    feed: Tuple[int, ...] = (512, 768, 768, 768, 768, 768)
    heads: Tuple[int, ...] = (4, 4, 4, 8, 4, 4)
    kernel: Tuple[int, ...] = (31, 31, 15, 15, 15, 31)
    down: Tuple[int, ...] = (1, 2, 4, 8, 4, 2)
    left: int = 32               # frames of 40 ms looked back: 1.28 s
    chunk: int = 8               # frames answered at a time: 0.32 s
    sound: str = "own"           # or "kaldi", when it began as icefall's
    simple: int = 0              # outputs of the second last layer, if any
    writes: str = ""             # which two, by name: see simple.py

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class ZipStudent(nn.Module):
    def __init__(self, config: Optional[Config] = None) -> None:
        super().__init__()
        c = self.config = config or Config()
        self.features = (KaldiFeatures() if c.sound == "kaldi"
                         else Features())
        self.embed = Conv2dSubsampling(
            MELS, c.width[0], dropout=ScheduledFloat((0.0, 0.3),
                                                     (20000.0, 0.1)))
        self.encoder = Zipformer2(
            output_downsampling_factor=2, downsampling_factor=tuple(c.down),
            num_encoder_layers=tuple(c.layers), encoder_dim=tuple(c.width),
            encoder_unmasked_dim=tuple(c.unmasked), query_head_dim=(32,),
            pos_head_dim=(4,), value_head_dim=(12,), pos_dim=48,
            num_heads=tuple(c.heads), feedforward_dim=tuple(c.feed),
            cnn_module_kernel=tuple(c.kernel),
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
            warmup_batches=4000.0, causal=True, chunk_size=(2 * c.chunk,),
            left_context_frames=(2 * c.left,))
        self.head = nn.Sequential(nn.Dropout(0.1),
                                  nn.Linear(max(c.width), c.vocab))
        # The sounds a beginner is held to (simple.py), from the same ears.
        self.letters = (nn.Sequential(nn.Dropout(0.1), nn.Linear(
            max(c.width), c.simple)) if c.simple else None)

    frames = staticmethod(Student.frames)

    def progress(self, batches: float) -> None:
        """How far training is: dropout and the rest ease off with it."""
        for module in self.modules():
            if hasattr(module, "batch_count"):
                module.batch_count = batches

    def forward(self, wave: torch.Tensor, samples: Optional[torch.Tensor] = None,
                chunk: Optional[int] = None, both: bool = False):
        """``[batch, samples] -> [batch, frames, vocab]`` before softmax.
        ``both``: that and the simple sounds, as a pair."""
        with torch.autocast(wave.device.type, enabled=False):
            x = self.features(wave.float())
        short = -x.size(1) % 4
        x = torch.cat([self._silence(x, BEFORE), x,
                       self._silence(x, short + AFTER)], 1)
        n = x.size(1)
        x, _ = self.embed(x, torch.full((len(x),), n, device=x.device))
        x = x[:, :(n - BEFORE - AFTER) // 2]
        if samples is None:
            real = torch.full((len(x),), x.size(1), device=x.device)
        else:
            real = 2 * self.frames(samples)
        pad = torch.arange(x.size(1), device=x.device)[None] >= real[:, None]
        self.encoder.chunk_size = (2 * (chunk or self.config.chunk),)
        out, _ = self.encoder(x.transpose(0, 1), real, pad)
        out = out.transpose(0, 1)
        return (self.head(out), self.letters(out)) if both else self.head(out)

    def _silence(self, like: torch.Tensor, frames: int) -> torch.Tensor:
        quiet = self.features(like.new_zeros(1, HOP))
        return quiet.expand(len(like), frames, MELS)

    def begin(self, simple: bool = False) -> "Listening":
        return Listening(self, simple)


class Listening:
    """One recitation being heard. Give it sound; it gives probabilities.

    An answer needs 60 ms more than its chunk, so ``hear`` gives what it can:
    nothing for the first call, and from then on a chunk a call. ``end`` gives
    the rest.
    """

    def __init__(self, model: ZipStudent, simple: bool = False) -> None:
        """``simple``: answer in the simple sounds."""
        self.model, c = model, model.config
        self.last = model.letters if simple else model.head
        self.vocab = c.simple if simple else c.vocab
        p = next(model.parameters())
        self.wave = p.new_zeros(1, WINDOW - HOP)
        self.mels = model._silence(p.new_zeros(1, 1, 1), BEFORE)
        self.made = None                 # half-rate frames not yet used
        self.embed = model.embed.get_init_states(1, p.device)
        model.encoder.chunk_size = (2 * c.chunk,)
        self.states = model.encoder.get_init_states(1, p.device)
        self.done = 0

    @property
    def needs(self) -> int:
        """Samples in one chunk."""
        return self.model.config.chunk * FRAME

    def _embedded(self, mels: torch.Tensor) -> None:
        m = self.model.embed
        mels = torch.cat([self.mels, mels], 1)
        # An output comes of nine frames and steps by two.
        count = (mels.size(1) - 7) // 2
        if count <= 0:
            self.mels = mels
            return
        self.mels = mels[:, 2 * count:]
        x = m.conv(mels[:, :2 * count + 7][:, None])
        self.made = x if self.made is None else torch.cat([self.made, x], 2)

    def _answer(self, frames: int) -> torch.Tensor:
        """The next ``frames`` half-rate frames, which must have been made."""
        m, c = self.model, self.model.config
        x, self.embed = m.embed.convnext.streaming_forward(
            self.made[:, :, :frames + 3], cached_left_pad=self.embed)
        self.made = self.made[:, :, frames:]
        b, ch, t, f = x.shape
        x = m.embed.out_norm(m.embed.out(
            x.transpose(1, 2).reshape(b, t, ch * f)))
        left = 2 * c.left
        unheard = (torch.arange(left, device=x.device)[None] >= self.done
                   ).flip(1)
        mask = torch.cat([unheard, unheard.new_zeros(1, t)], 1)
        self.done += t
        out, _, self.states = m.encoder.streaming_forward(
            x.transpose(0, 1), torch.tensor([t], device=x.device),
            self.states, mask)
        return self.last(out.transpose(0, 1))[0]

    @torch.no_grad()
    def hear(self, wave: torch.Tensor) -> torch.Tensor:
        """Any multiple of ``FRAME`` samples."""
        wave = torch.cat([self.wave, wave.to(self.wave)[None]], 1)
        self.wave = wave[:, wave.size(1) - (WINDOW - HOP):]
        self._embedded(self.model.features(wave, first=False))
        size, out = 2 * self.model.config.chunk, []
        while self.made is not None and self.made.size(2) >= size + 3:
            out.append(self._answer(size))
        return (torch.cat(out) if out
                else self.wave.new_zeros(0, self.vocab))

    @torch.no_grad()
    def end(self) -> torch.Tensor:
        quiet = self.model._silence(self.wave.new_zeros(1, 1, 1), AFTER)
        self._embedded(quiet)
        size, out = 2 * self.model.config.chunk, []
        while self.made is not None and self.made.size(2) > 3:
            out.append(self._answer(min(size, self.made.size(2) - 3)))
        return (torch.cat(out) if out
                else self.wave.new_zeros(0, self.vocab))


def begin_from(model: ZipStudent, path) -> None:
    """Take the ears of an icefall model of this size, not what it writes.

    ``path`` is its state dict. Everything but the last layer has to be there
    and fit, or this raises: a layer left random would only look like a poor
    result."""
    theirs = torch.load(path, map_location="cpu", weights_only=True)
    theirs = theirs.get("model", theirs)
    ears = {k.replace("encoder_embed.", "embed.", 1): v
            for k, v in theirs.items()
            if k.startswith(("encoder_embed.", "encoder."))}
    missing, unknown = model.load_state_dict(ears, strict=False)
    missing = [k for k in missing if not k.startswith(("head.", "letters."))]
    if missing or unknown:
        raise ValueError(f"not this model: lacks {missing[:3]}, "
                         f"has {unknown[:3]}")


def optimiser(model: nn.Module, rate: float = 0.045, batches: float = 7500,
              epochs: float = 3.5, head: Optional[float] = None
              ) -> Tuple[ScaledAdam, Eden]:
    """The authors' own, which the model is designed around. ``head``: another
    rate for the last layers, when only those are new."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    new = lambda name: name.startswith(("head.", "letters."))
    last = [x for x in named if head and new(x[0])]
    rest = [x for x in named if not (last and new(x[0]))]
    groups = [{"named_params": rest, "lr": rate}]
    if last:
        groups.append({"named_params": last, "lr": head})
    adam = ScaledAdam(groups, lr=rate, clipping_scale=2.0)
    return adam, Eden(adam, batches, epochs, warmup_start=0.1)
