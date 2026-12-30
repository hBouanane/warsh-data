"""Lean a plain long aa into imala, or back, in the voice that says it.

Nothing is cut or joined and no other voice comes in. The mouth's two lowest
resonances are moved while the vowel lasts -- the first down and the second up,
which is what closing and fronting the mouth does -- and pitch, breath and
room stay as they are.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

RATE, SIZE, HOP, ORDER = 16000, 512, 80, 18
F = np.fft.rfftfreq(SIZE, 1 / RATE)


def _lpc(x: np.ndarray, order: int) -> np.ndarray:
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    R = r[np.abs(np.arange(order)[:, None] - np.arange(order))]
    return np.concatenate([[1.0], -np.linalg.solve(
        R + np.eye(order) * (r[0] * 1e-5 + 1e-9), r[1:])])


def resonances(frames: np.ndarray) -> Optional[tuple]:
    """The usual first and second resonance over these frames, in Hz."""
    found = []
    for x in frames:
        z = np.roots(_lpc(x, ORDER))
        z = z[z.imag > 0.01]
        hz, wide = np.angle(z) * RATE / 2 / np.pi, -np.log(np.abs(z)) * RATE / np.pi
        one = sorted(hz[(wide < 450) & (hz > 350) & (hz < 1050)])
        two = sorted(hz[(wide < 600) & (hz > 1000) & (hz < 2300)])
        if one and two:
            found.append((one[-1], next((h for h in two if h > one[-1] + 250), two[-1])))
    return tuple(np.median(found, 0)) if len(found) >= 3 else None


def lean(wave: np.ndarray, start: float, end: float, first: float = 0.72,
         second: float = 1.25, edge: float = 0.03) -> Optional[np.ndarray]:
    """``wave`` with the vowel from ``start`` to ``end`` seconds moved, or None."""
    a, b = int(start * RATE), int(end * RATE)
    lo, hi = max(0, a - SIZE), min(len(wave), b + SIZE)
    x = np.pad(wave[lo:hi].astype(np.float64), SIZE)
    window = np.sqrt(np.hanning(SIZE + 1)[:-1])
    at = np.arange(0, len(x) - SIZE, HOP)
    cut = x[at[:, None] + np.arange(SIZE)]
    middle = (at + SIZE / 2 - SIZE + lo) / RATE
    much = np.clip(np.minimum(middle - start, end - middle) / edge, 0, 1)
    much = 0.5 - 0.5 * np.cos(np.pi * much)
    flat = np.diff(cut, axis=1, prepend=cut[:, :1]) * np.hamming(SIZE)
    full = much > 0.9
    r = resonances(flat[full][::3]) if full.sum() >= 6 else None
    if r is None:
        return None
    one, two = r
    # Where each frequency of the new sound is taken from in the old.
    new = np.array([0, one * first, two * second, max(2750, two * second + 350), 4200, 8000])
    old = np.array([0, one, two, max(2650, two + 350), 4200, 8000])
    source = np.interp(F, new, old)
    spec = np.fft.rfft(cut * window, axis=1)
    for n in np.flatnonzero(much > 0):
        if (cut[n] ** 2).mean() < 1e-9:
            continue
        shape = -np.log(np.abs(np.fft.rfft(_lpc(flat[n], ORDER), SIZE)) + 1e-9)
        gain = np.clip(np.interp(source, F, shape) - shape, -2.3, 2.3) * much[n]
        was = (np.abs(spec[n]) ** 2).sum()
        spec[n] *= np.exp(gain)
        spec[n] *= np.sqrt(was / ((np.abs(spec[n]) ** 2).sum() + 1e-12))
    y, norm = np.zeros(len(x)), np.zeros(len(x))
    for n, s in zip(at, np.fft.irfft(spec, SIZE, axis=1) * window):
        y[n:n + SIZE] += s
        norm[n:n + SIZE] += window ** 2
    y = y / np.maximum(norm, 1e-3)
    # Only where something was moved, so that the rest is the same to the bit.
    out = wave.astype(np.float32).copy()
    i, j = max(lo, a - SIZE // 2), min(hi, b + SIZE // 2)
    w = np.ones(j - i)
    k = min(160, (j - i) // 4)
    w[:k], w[-k:] = np.linspace(0, 1, k), np.linspace(1, 0, k)
    out[i:j] = (1 - w) * out[i:j] + w * y[SIZE + i - lo:SIZE + j - lo]
    return out
