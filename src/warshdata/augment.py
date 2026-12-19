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
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["AugmentConfig", "augment", "pad_silence", "add_noise", "reverb",
           "change_speed", "apply_gain", "band_limit", "codec",
           "breath_decay"]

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

    #: A real lossy codec, via ffmpeg. Kept below the others because it costs
    #: two subprocesses per clip, which the data workers feel.
    codec_prob: float = 0.35

    #: Someone running out of breath towards the end of a phrase. Never seen
    #: in the corpus, which is fifteen professionals.
    breath_prob: float = 0.25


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

    wet_signal = _fft_convolve(wave, tail)[: wave.size]
    peak = float(np.max(np.abs(wet_signal))) or 1.0
    wet_signal = wet_signal / peak * (float(np.max(np.abs(wave))) or 1.0)
    return ((1.0 - mix) * wave + mix * wet_signal).astype(np.float32)


def _fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``np.convolve(a, b)``, by FFT.

    Not only faster. ``np.convolve`` is direct, and numpy computes each of its
    output samples with a BLAS dot product; OpenBLAS threads a dot product
    longer than a few thousand, and a room's tail is up to 11,000 samples. So
    a 30-second clip made half a million thread hand-offs. Alone that is under
    a second. In several data-loader workers on one machine, each with a
    thread per core, the hand-offs wait on each other: measured here, one
    reverb went from 0.8 s to more than five minutes, and training stood
    still with every core busy.
    """
    n = a.size + b.size - 1
    size = 1 << max(0, (n - 1).bit_length())
    out = np.fft.irfft(np.fft.rfft(a.astype(np.float64), size) *
                       np.fft.rfft(b.astype(np.float64), size), size)
    return out[:n]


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
    if rng.random() < config.breath_prob:
        out = breath_decay(out, rng)
    if rng.random() < config.clip_prob:
        ceiling = rng.uniform(*config.clip_ceiling)
        out = np.clip(out, -ceiling, ceiling)
    # Last, because everything before it is what the microphone and the room
    # did, and the codec is what happened to the recording afterwards.
    if rng.random() < config.codec_prob:
        out = codec(out, rng, sample_rate)

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)

#: Codecs a phone recording actually passes through. Opus is what a browser
#: or a messaging app uses, AAC what a phone records to, MP3 what anything
#: downloaded from the web has been through -- often more than once.
CODECS = (("libopus", "ogg", (12, 32)),
          ("aac", "m4a", (24, 64)),
          ("libmp3lame", "mp3", (32, 96)))


def codec(wave: np.ndarray, rng: random.Random,
          sample_rate: int = SAMPLE_RATE,
          codecs: Sequence = CODECS) -> np.ndarray:
    """Encode and decode through a lossy codec, as real audio has been.

    Band-limiting approximates the frequency response of a phone, but not
    what a codec does: it discards whatever a psychoacoustic model thinks is
    masked, and the artefacts it leaves are structured rather than a smooth
    roll-off.  A model trained only on clean studio audio has never heard
    them, and the corpus here is fifteen professional recordings.

    Shelling out to ffmpeg rather than approximating it, because the point is
    the real artefacts.  Returns the input unchanged if ffmpeg is missing or
    fails -- a missing encoder should cost a weaker augmentation, not a dead
    training run.
    """
    import shutil
    import subprocess
    import threading

    if wave.size < 256 or not shutil.which("ffmpeg"):
        return wave

    name, container, bitrates = rng.choice(list(codecs))
    bitrate = rng.randint(*bitrates)
    pcm = (np.clip(wave, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    quiet = ["-loglevel", "error", "-nostdin"]
    raw_in = ["-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0"]

    # Piped rather than written through temp files, which cost 400 ms a clip
    # and the data workers cannot absorb that once per clip.
    #
    # stdin is fed from a thread, which is not optional. Writing it inline
    # deadlocks: a few hundred KB of PCM overruns the 64 KB pipe buffer, the
    # decoder blocks because nothing is draining *its* output, so it stops
    # reading the encoder, so the encoder stops reading us, and the write
    # never returns.
    try:
        encode = subprocess.Popen(
            ["ffmpeg", *quiet, *raw_in, "-c:a", name, "-b:a", f"{bitrate}k",
             "-f", container, "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        decode = subprocess.Popen(
            ["ffmpeg", *quiet, "-i", "pipe:0", "-f", "s16le", "-ar",
             str(sample_rate), "-ac", "1", "pipe:1"],
            stdin=encode.stdout, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        encode.stdout.close()          # so the encoder sees the decoder exit

        def feed():
            try:
                encode.stdin.write(pcm)
                encode.stdin.close()
            except Exception:
                pass

        writer = threading.Thread(target=feed, daemon=True)
        writer.start()
        out_bytes, _ = decode.communicate(timeout=30)
        writer.join(timeout=5)
        encode.wait(timeout=5)
    except Exception:
        for proc in ("encode", "decode"):
            try:
                locals()[proc].kill()
            except Exception:
                pass
        return wave

    if not out_bytes:
        return wave
    out = np.frombuffer(out_bytes, dtype="<i2").astype(np.float32) / 32767.0
    # A codec may hand back a slightly different length. The label describes
    # the speech, not the sample count, but a drifting length upsets the
    # frame arithmetic, so it is trimmed or padded back.
    if out.size > wave.size:
        out = out[: wave.size]
    elif out.size < wave.size:
        out = np.pad(out, (0, wave.size - out.size))
    return out.astype(np.float32)


def breath_decay(wave: np.ndarray, rng: random.Random,
                 floor_db: tuple = (-18.0, -4.0),
                 onset: tuple = (0.4, 0.8)) -> np.ndarray:
    """Fade the tail of a phrase, as someone running out of air does.

    A learner who has not learned to manage breath gets quieter towards the
    end of a phrase; a professional does not.  Attenuation rather than
    silence, deliberately: removing part of the audio would leave the label
    describing words that cannot be heard, and teach the model to produce
    text from nothing -- which is the one failure a recitation checker must
    not have.
    """
    if wave.size < 1024:
        return wave
    start = int(rng.uniform(*onset) * wave.size)
    floor = 10 ** (rng.uniform(*floor_db) / 20)
    envelope = np.ones(wave.size, dtype=np.float32)
    envelope[start:] = np.linspace(1.0, floor, wave.size - start)
    return (wave * envelope).astype(np.float32)
