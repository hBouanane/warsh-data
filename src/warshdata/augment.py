"""Making studio recitation sound like a phone in a room.

The corpus is fifteen professional reciters in treated rooms. The product is a
person holding a phone in a kitchen. That gap, not the labelling, is the most
likely reason a model trained on this corpus would fail on its user's voice,
and it is the cheapest thing to fix: the published ablation for a comparable
system puts corruption plus scrambling at 4.00% error against 5.58% without,
the largest single effect they measured.

Everything here is numpy in, numpy out, at a fixed sample rate, so it can be
tested without a GPU or an audio backend.

One of these is not an acoustic effect at all. ``pad_silence`` exists because
training clips are cut tightly at the waqf and real recordings are not --
people press record, wait, then begin. A model that has only ever heard audio
start on speech will put something in that gap; the system this was learned
from watched its teacher invent a syllable there, and random padding took its
phone error from 7.4% to 4.2% within a thousand steps.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = ["AugmentConfig", "augment", "pad_silence", "add_noise", "reverb",
           "change_speed", "apply_gain", "band_limit"]

SAMPLE_RATE = 16000


@dataclass
class AugmentConfig:
    """How hard to damage a clip.  Every effect is applied with a probability,
    so an unaugmented copy still appears and the model does not conclude that
    all audio is noisy."""

    silence_prob: float = 0.8
    #: Seconds of lead-in and tail.  Generous on the lead: that is where
    #: someone presses record and waits.
    lead_seconds: tuple = (0.0, 1.5)
    tail_seconds: tuple = (0.0, 0.8)

    noise_prob: float = 0.7
    #: Signal-to-noise in dB, uniformly chosen.  Down to 0 dB, i.e. noise as
    #: loud as the recitation, because a phone in a room sometimes is that bad.
    snr_db: tuple = (0.0, 30.0)

    reverb_prob: float = 0.4
    #: Decay time of the simulated room, seconds.
    rt60: tuple = (0.1, 0.7)
    #: How much of the result is reflections. Keeping the dry signal dominant
    #: is what stops the room replacing the recitation.
    reverb_wet: tuple = (0.1, 0.5)

    speed_prob: float = 0.5
    speed: tuple = (0.85, 1.25)

    gain_prob: float = 0.6
    gain_db: tuple = (-12.0, 6.0)

    #: A phone microphone rolls off the extremes; so does any codec in the way.
    band_prob: float = 0.5
    band_hz: tuple = (120.0, 7000.0)

    #: Hard clipping, as from a gain-staged phone recording.
    clip_prob: float = 0.15
    clip_ceiling: tuple = (0.3, 0.9)


def pad_silence(wave: np.ndarray, rng: random.Random,
                lead: tuple = (0.0, 1.5), tail: tuple = (0.0, 0.8),
                sample_rate: int = SAMPLE_RATE,
                noise_floor: float = 1e-4) -> np.ndarray:
    """Lead-in and tail silence, with a faint floor rather than true zeros.

    Digital silence is not a thing a microphone produces, and a model trained
    on exact zeros can learn to treat them as a boundary marker rather than as
    the absence of speech.
    """
    lead_n = int(rng.uniform(*lead) * sample_rate)
    tail_n = int(rng.uniform(*tail) * sample_rate)
    if not lead_n and not tail_n:
        return wave
    parts = []
    if lead_n:
        parts.append(np.random.default_rng(rng.randrange(1 << 30))
                     .normal(0, noise_floor, lead_n).astype(np.float32))
    parts.append(wave)
    if tail_n:
        parts.append(np.random.default_rng(rng.randrange(1 << 30))
                     .normal(0, noise_floor, tail_n).astype(np.float32))
    return np.concatenate(parts)


def add_noise(wave: np.ndarray, rng: random.Random, snr_db: tuple = (0.0, 30.0),
              noise: Optional[np.ndarray] = None) -> np.ndarray:
    """Mix noise in at a chosen signal-to-noise ratio.

    ``noise`` may be a real recording; without one, pink-ish noise is used,
    which is closer to a room than white noise is.
    """
    target = rng.uniform(*snr_db)
    signal_power = float(np.mean(wave.astype(np.float64) ** 2))
    if signal_power <= 0:
        return wave

    if noise is None:
        white = np.random.default_rng(rng.randrange(1 << 30)).normal(
            0, 1, wave.size)
        # 1/f shaping: a running sum is a crude but cheap pink filter.
        pink = np.cumsum(white)
        pink -= pink.mean()
        noise = pink / (np.max(np.abs(pink)) or 1.0)
    else:
        noise = np.resize(noise, wave.size)

    noise_power = float(np.mean(noise.astype(np.float64) ** 2)) or 1e-12
    scale = np.sqrt(signal_power / (noise_power * (10 ** (target / 10))))
    return (wave + noise * scale).astype(np.float32)


def reverb(wave: np.ndarray, rng: random.Random, rt60: tuple = (0.1, 0.7),
           sample_rate: int = SAMPLE_RATE, wet: tuple = (0.1, 0.5)
           ) -> np.ndarray:
    """Mix the clip with a synthetic decaying-noise room, dry signal intact.

    The reflections are generated as decaying noise and then *mixed in* at a
    chosen level, rather than the clip being replaced by its convolution.
    Convolving alone and normalising the impulse response to unit energy
    spreads that energy across thousands of reflection samples, so the direct
    sound ends up a vanishing fraction of the result: measured on a tone, the
    output correlated -0.18 with its input. That is not a room, it is noise
    shaped like one, and a label no longer describes it.
    """
    decay = rng.uniform(*rt60)
    mix = rng.uniform(*wet)
    length = max(8, int(decay * sample_rate))
    gen = np.random.default_rng(rng.randrange(1 << 30))
    tail = gen.normal(0, 1, length) * np.exp(
        -6.9078 * np.arange(length) / length)
    tail /= np.sqrt(np.sum(tail ** 2)) or 1.0

    wet_signal = np.convolve(wave, tail)[: wave.size]
    peak = float(np.max(np.abs(wet_signal))) or 1.0
    wet_signal = wet_signal / peak * (float(np.max(np.abs(wave))) or 1.0)
    return ((1.0 - mix) * wave + mix * wet_signal).astype(np.float32)


def change_speed(wave: np.ndarray, rng: random.Random,
                 speed: tuple = (0.85, 1.25)) -> np.ndarray:
    """Resample without pitch correction, which also shifts the voice.

    Deliberate: a different speaker's pitch is as useful a variation as a
    different tempo, and both are cheap here.
    """
    rate = rng.uniform(*speed)
    if abs(rate - 1.0) < 1e-3:
        return wave
    n = max(1, int(wave.size / rate))
    source = np.linspace(0, wave.size - 1, n)
    return np.interp(source, np.arange(wave.size), wave).astype(np.float32)


def apply_gain(wave: np.ndarray, rng: random.Random,
               gain_db: tuple = (-12.0, 6.0)) -> np.ndarray:
    return (wave * (10 ** (rng.uniform(*gain_db) / 20))).astype(np.float32)


def band_limit(wave: np.ndarray, rng: random.Random,
               band_hz: tuple = (120.0, 7000.0),
               sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Roll off the extremes, the way a phone mic and a codec both do."""
    low, high = band_hz
    low = rng.uniform(low * 0.5, low)
    high = rng.uniform(high, min(high * 1.1, sample_rate / 2 - 100))
    spectrum = np.fft.rfft(wave)
    freqs = np.fft.rfftfreq(wave.size, 1 / sample_rate)
    spectrum[(freqs < low) | (freqs > high)] = 0
    return np.fft.irfft(spectrum, n=wave.size).astype(np.float32)


def augment(wave: np.ndarray, config: AugmentConfig = None,
            seed: Optional[int] = None,
            noises: Optional[Sequence[np.ndarray]] = None,
            sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply the chain. Order matters: speed and room before the microphone,
    noise and clipping after it, which is the order the real signal path has.
    """
    config = config or AugmentConfig()
    rng = random.Random(seed)
    out = np.asarray(wave, dtype=np.float32).reshape(-1)
    if out.size == 0:
        return out

    if rng.random() < config.speed_prob:
        out = change_speed(out, rng, config.speed)
    if rng.random() < config.reverb_prob:
        out = reverb(out, rng, config.rt60, sample_rate,
                     config.reverb_wet)
    if rng.random() < config.band_prob:
        out = band_limit(out, rng, config.band_hz, sample_rate)
    if rng.random() < config.silence_prob:
        out = pad_silence(out, rng, config.lead_seconds, config.tail_seconds,
                          sample_rate)
    if rng.random() < config.noise_prob:
        noise = rng.choice(list(noises)) if noises else None
        out = add_noise(out, rng, config.snr_db, noise)
    if rng.random() < config.gain_prob:
        out = apply_gain(out, rng, config.gain_db)
    if rng.random() < config.clip_prob:
        ceiling = rng.uniform(*config.clip_ceiling)
        out = np.clip(out, -ceiling, ceiling)

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)
