"""A phoneme recogniser small enough for a phone, that hears as it goes.

Everything in it looks back a fixed way and ahead by at most one chunk, so a
recitation can be fed in as it is spoken and each chunk is answered at once,
at a cost that does not grow with how long the reciter has been going. What
comes out chunk by chunk is exactly what the whole recording would give
(``test_student`` holds it to that), so training and phone are one model.

It is also kept short of context on purpose. A model that sees the whole ayah
learns the ayah, and writes the right word when it hears the wrong one.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

RATE = 16000
WINDOW, HOP, MELS = 400, 160, 80
FRAME = 4 * HOP
"""Samples to one output: 40 ms."""


@dataclass
class Config:
    vocab: int = 73
    width: int = 256
    layers: int = 10
    heads: int = 4
    kernel: int = 9
    left: int = 16               # frames each layer may look back: 0.64 s
    chunk: int = 8               # frames answered at a time: 0.32 s
    dropout: float = 0.1

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def mel_filters() -> torch.Tensor:
    """Triangles evenly spaced on the mel scale, ``[bins, mels]``."""
    mel = lambda f: 1127.0 * np.log1p(np.asarray(f) / 700.0)
    edges = 700.0 * np.expm1(np.linspace(mel(20.0), mel(RATE / 2), MELS + 2)
                             / 1127.0)
    bins = np.linspace(0, RATE / 2, 257)[:, None]
    up = (bins - edges[None, :-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[None, 2:] - bins) / (edges[2:] - edges[1:-1])
    return torch.tensor(np.maximum(0, np.minimum(up, down)),
                        dtype=torch.float32)


class Features(nn.Module):
    """Log mel energies, each frame from samples already heard.

    Scaled by fixed numbers and not by the clip's own mean: a phone does not
    know the mean of what has not been said yet.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("window", torch.hann_window(WINDOW),
                             persistent=False)
        self.register_buffer("filters", mel_filters(), persistent=False)

    def forward(self, wave: torch.Tensor, first: bool = True) -> torch.Tensor:
        """``[batch, samples] -> [batch, frames, mels]``. When not ``first``,
        ``wave`` begins with the last ``WINDOW - HOP`` samples of before."""
        if first:
            wave = F.pad(wave, (WINDOW - HOP, 0))
        frames = wave.unfold(-1, WINDOW, HOP) * self.window
        power = torch.fft.rfft(frames, n=512).abs().square()
        return ((power @ self.filters).clamp_min(1e-8).log() + 6.0) / 4.0


class KaldiFeatures(Features):
    """What models trained with icefall expect, for starting from one: the
    log mels of kaldi, up to 7600 Hz, of sound between -1 and 1.

    Kaldi centres its frames. These end where ours do, 7.5 ms sooner, so that
    nothing is waited for; the model cannot tell.
    """

    def __init__(self) -> None:
        nn.Module.__init__(self)
        mel = lambda f: 1127.0 * np.log1p(np.asarray(f) / 700.0)
        edges = np.linspace(mel(20.0), mel(RATE / 2 - 400), MELS + 2)
        bins = mel(np.arange(257) * RATE / 512)[:, None]
        up = (bins - edges[None, :-2]) / (edges[1:-1] - edges[:-2])
        down = (edges[None, 2:] - bins) / (edges[2:] - edges[1:-1])
        self.register_buffer("filters", torch.tensor(
            np.maximum(0, np.minimum(up, down)), dtype=torch.float32),
            persistent=False)
        self.register_buffer("window", torch.hann_window(
            WINDOW, periodic=False) ** 0.85, persistent=False)

    def forward(self, wave: torch.Tensor, first: bool = True) -> torch.Tensor:
        if first:
            wave = F.pad(wave, (WINDOW - HOP, 0))
        x = wave.unfold(-1, WINDOW, HOP)
        x = x - x.mean(-1, keepdim=True)
        x = torch.cat([x[..., :1] * 0.03, x[..., 1:] - 0.97 * x[..., :-1]], -1)
        power = torch.fft.rfft(x * self.window, n=512).abs().square()
        return (power @ self.filters).clamp_min(1.1920929e-07).log()


class Attention(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.heads, self.left, self.dropout = c.heads, c.left, c.dropout
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.out = nn.Linear(c.width, c.width)
        # How far back or ahead, learned. Beyond 64 ahead is never asked for.
        self.bias = nn.Parameter(torch.zeros(c.heads, c.left + 64 + 64))

    def forward(self, x, past, allowed, offset):
        """``x`` attends to ``past`` and itself. ``allowed`` is what each may
        see and ``offset`` how far away it is, ``[.., len(x), len(all)]``."""
        every = x if past is None else torch.cat([past, x], 1)
        b, t, w = x.shape
        q = self.qkv(x)[..., :w]
        k, v = self.qkv(every)[..., w:].chunk(2, -1)
        split = lambda y: y.view(b, -1, self.heads, w // self.heads
                                 ).transpose(1, 2)
        near = self.bias[:, (offset + self.left + 64).clamp(
            0, self.bias.size(1) - 1)]
        mask = near.unsqueeze(0).masked_fill(~allowed.unsqueeze(1),
                                             float("-inf"))
        y = F.scaled_dot_product_attention(
            split(q), split(k), split(v), attn_mask=mask.to(q.dtype),
            dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, w))


class Convolution(nn.Module):
    """Looks back only, so it needs nothing from the chunk to come."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.back = c.kernel - 1
        self.enter = nn.Linear(c.width, 2 * c.width)
        self.depth = nn.Conv1d(c.width, c.width, c.kernel, groups=c.width)
        self.norm = nn.LayerNorm(c.width)
        self.leave = nn.Linear(c.width, c.width)

    def forward(self, x, past):
        y = F.glu(self.enter(x), -1)
        y = torch.cat([past, y], 1)
        keep = y[:, y.size(1) - self.back:]
        y = self.depth(y.transpose(1, 2)).transpose(1, 2)
        return self.leave(F.silu(self.norm(y))), keep


def _feed(c: Config) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, 4 * c.width),
                         nn.SiLU(), nn.Dropout(c.dropout),
                         nn.Linear(4 * c.width, c.width), nn.Dropout(c.dropout))


class Block(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.first, self.second = _feed(c), _feed(c)
        self.norm_a, self.norm_c = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attend, self.convolve = Attention(c), Convolution(c)
        self.drop, self.norm = nn.Dropout(c.dropout), nn.LayerNorm(c.width)

    def forward(self, x, past, allowed, offset):
        seen, heard = past
        x = x + 0.5 * self.first(x)
        a = self.norm_a(x)
        x = x + self.drop(self.attend(a, seen, allowed, offset))
        y, heard = self.convolve(self.norm_c(x), heard)
        x = x + self.drop(y)
        x = x + 0.5 * self.second(x)
        every = a if seen is None else torch.cat([seen, a], 1)
        return self.norm(x), (every, heard)


class Student(nn.Module):
    def __init__(self, config: Optional[Config] = None) -> None:
        super().__init__()
        c = self.config = config or Config()
        self.features = Features()
        self.shrink = nn.ModuleList([nn.Conv1d(MELS, c.width, 3, stride=2),
                                   nn.Conv1d(c.width, c.width, 3, stride=2)])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.head = nn.Linear(c.width, c.vocab)
        with torch.no_grad():
            self.head.bias[0] = 2.0           # most frames are blank

    # ---- whole recordings, for training

    @staticmethod
    def frames(samples: torch.Tensor) -> torch.Tensor:
        """How many outputs so many samples give."""
        mels = torch.div(samples, HOP, rounding_mode="floor")
        half = torch.div(mels + 1, 2, rounding_mode="floor")
        return torch.div(half + 1, 2, rounding_mode="floor")

    def forward(self, wave: torch.Tensor, samples: Optional[torch.Tensor] = None,
                chunk: Optional[int] = None) -> torch.Tensor:
        """``[batch, samples] -> [batch, frames, vocab]`` before softmax."""
        chunk = chunk or self.config.chunk
        with torch.autocast(wave.device.type, enabled=False):
            x = self.features(wave.float())
        x = x.transpose(1, 2)
        for conv in self.shrink:
            x = F.silu(conv(F.pad(x, (2, 0))))
        x = x.transpose(1, 2)
        b, t, w = x.shape
        at = torch.arange(t, device=x.device)
        offset = at[None] - at[:, None]
        begin = (at // chunk * chunk)[:, None]
        allowed = ((at[None] < begin + chunk)
                   & (at[None] >= begin - self.config.left))[None]
        if samples is not None:
            real = at[None] < self.frames(samples)[:, None]
            allowed = allowed & (real[:, None] | (offset == 0)[None])
        for block in self.blocks:
            hush = x.new_zeros(b, self.config.kernel - 1, w)
            x, _ = block(x, (None, hush), allowed, offset)
        return self.head(x)

    # ---- as it is spoken

    def begin(self) -> "Listening":
        return Listening(self)


class Listening:
    """One recitation being heard. Give it sound; it gives probabilities."""

    def __init__(self, model: Student) -> None:
        self.model, c = model, model.config
        p = next(model.parameters())
        zeros = lambda *s: torch.zeros(1, *s, device=p.device, dtype=p.dtype)
        self.wave = zeros(WINDOW - HOP)
        self.mels = zeros(2, MELS)
        self.halves = zeros(2, c.width)
        self.past: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (zeros(0, c.width), zeros(c.kernel - 1, c.width))
            for _ in range(c.layers)]

    @property
    def needs(self) -> int:
        """Samples in one chunk."""
        return self.model.config.chunk * FRAME

    @torch.no_grad()
    def hear(self, wave: torch.Tensor) -> torch.Tensor:
        """One chunk of ``needs`` samples (the last may be any multiple of
        ``FRAME``), ``[samples] -> [frames, vocab]`` before softmax."""
        m, c = self.model, self.model.config
        wave = torch.cat([self.wave, wave.to(self.wave)[None]], 1)
        self.wave = wave[:, -(WINDOW - HOP):]
        mels = torch.cat([self.mels, m.features(wave, first=False)], 1)
        self.mels = mels[:, -2:]
        x = F.silu(m.shrink[0](mels.transpose(1, 2))).transpose(1, 2)
        halves = torch.cat([self.halves, x], 1)
        self.halves = halves[:, -2:]
        x = F.silu(m.shrink[1](halves.transpose(1, 2))).transpose(1, 2)
        t, before = x.size(1), self.past[0][0].size(1)
        offset = (torch.arange(before + t, device=x.device)[None]
                  - before - torch.arange(t, device=x.device)[:, None])
        allowed = torch.ones(1, t, before + t, dtype=torch.bool,
                             device=x.device)
        for n, block in enumerate(m.blocks):
            x, (seen, heard) = block(x, self.past[n], allowed, offset)
            self.past[n] = (seen[:, max(0, seen.size(1) - c.left):], heard)
        return m.head(x)[0]


def load(folder) -> nn.Module:
    """A trained one from its folder, whichever kind it is."""
    import json
    from pathlib import Path

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("kind") == "zipformer":
        import zipformer_student as zs
        model = zs.ZipStudent(zs.Config(**config))
    else:
        model = Student(Config(**config))
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu"))
    return model.eval()


# ------------------------------------------------------------------- losses

def teach(logits: torch.Tensor, target: torch.Tensor, lengths: torch.Tensor,
          has: torch.Tensor, late: int = 5, tau: float = 2.0,
          quiet: float = 0.05) -> torch.Tensor:
    """KL divergence from the teacher, letting the student answer late.

    The teacher heard the whole clip and names a sound the moment it begins.
    The student has to wait to hear it. Held to the same frame it would learn
    to guess ahead from context, which is the fault being trained out, so for
    each clip the best delay of up to ``late`` frames is the one that counts.

    Most frames are blank to both and teach nothing; they are weighted down to
    ``quiet`` unless beside a sound. ``tau`` softens both sides, because what
    is wanted is the second and third guess too, not just the first.
    """
    if not bool(has.any()):
        return logits.sum() * 0.0
    return _costs(logits, target, lengths, has, late, tau, quiet
                  ).min(0).values.mean() * tau * tau


def teach_together(pairs, lengths: torch.Tensor, has: torch.Tensor,
                   late: int = 5, tau: float = 2.0, quiet: float = 0.05
                   ) -> List[torch.Tensor]:
    """``teach`` for several ``(logits, target)``, all late by the same: what
    two layers say of one sound has to be said at one time."""
    if not bool(has.any()):
        return [logits.sum() * 0.0 for logits, _ in pairs]
    costs = torch.stack([_costs(a, b, lengths, has, late, tau, quiet)
                         for a, b in pairs])
    best = costs.sum(0).argmin(0)
    at = torch.arange(costs.size(2), device=costs.device)
    return [c[best, at].mean() * tau * tau for c in costs]


def _costs(logits, target, lengths, has, late, tau, quiet) -> torch.Tensor:
    """``[delays, clips]``."""
    logits, target, lengths = logits[has].float(), target[has], lengths[has]
    said = F.log_softmax(logits / tau, -1)
    soft = target.clamp_min(1e-6) ** (1.0 / tau)
    soft = soft / soft.sum(-1, keepdim=True)
    entropy = (soft * soft.log()).sum(-1)
    sound = (target[..., 0] < 0.95).float()
    beside = F.max_pool1d(sound[:, None], 3, 1, 1)[:, 0]
    weight = beside + (1 - beside) * quiet
    weight = weight * (target.sum(-1) > 0.5)     # nothing is taught there
    t = logits.size(1)
    at = torch.arange(t, device=logits.device)[None]
    costs = []
    for d in range(min(late, t - 1) + 1):
        kl = entropy[:, :t - d] - (soft[:, :t - d] * said[:, d:]).sum(-1)
        w = weight[:, :t - d] * (at[:, :t - d] < lengths[:, None] - d)
        costs.append((kl * w).sum(1) / w.sum(1).clamp_min(1e-6))
    return torch.stack(costs)


def ctc(logits, labels, lengths, sizes) -> torch.Tensor:
    """Per sound of the label, so that long clips do not count for more."""
    said = F.log_softmax(logits.float(), -1).transpose(0, 1)
    loss = F.ctc_loss(said, labels, lengths, sizes, reduction="none",
                      zero_infinity=True)
    return (loss / sizes.clamp_min(1)).mean()
