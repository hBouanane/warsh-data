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

import functools
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["AugmentConfig", "augment", "pad_silence", "add_noise", "reverb", "in_room",
           "change_tempo", "change_voice", "change_tone", "apply_gain", "band_limit", "codec",
           "breath_decay"]

SAMPLE_RATE = 16000

SILENCE_FLOOR = 1e-4
"""The level of every silence this pipeline puts into a clip.

One value, used for the lead-in, the tail, the gap at a join and the room left
after an open-ended cut, because a silence that differs from the others is a
cue the model can learn instead of the acoustics. The join gap used to be
filled at the clip's own measured noise floor, which sounds more faithful and
is worse: in a studio recording that floor is ten times the lead-in's, so the
one silence in the middle of the clip was the loud one.

Not digital zero either -- a microphone does not produce exact zeros, and a
model trained on them can read them as a boundary marker rather than as the
absence of speech. Where a clip should sound like a real room, that comes from
augmentation, which runs over the whole clip and raises every silence in it
together.
"""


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
    #: Signal-to-noise in dB, uniformly chosen.  The floor is 5 dB rather
    #: than 0: see AUDIBLE below.
    snr_db: tuple = (5.0, 30.0)

    reverb_prob: float = 0.4
    #: Decay time of the simulated room, seconds.
    rt60: tuple = (0.1, 0.7)
    #: How much of the result is reflections. Keeping the dry signal dominant
    #: is what stops the room replacing the recitation.
    reverb_wet: tuple = (0.1, 0.5)

    #: Tempo only. The voice stays where it is; see change_tempo.
    speed_prob: float = 0.5
    target_rate: float = 11.5
    max_factor: float = 2.2

    #: A different speaker, pitch and formants together. The corpus is
    #: fifteen adult men, so every woman and child using this is out of
    #: distribution.
    voice_prob: float = 0.25
    voice_shift: tuple = (1.08, 1.45)

    gain_prob: float = 0.6
    gain_db: tuple = (-9.0, 6.0)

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


AUDIBLE = """Why the quiet end of every range stops where it does.

Attenuating a clip towards nothing while the label still lists every phoneme
does not teach the model that quiet means absent. It teaches the model to
emit a sound it cannot hear: CTC has to produce that token from whatever is
in the signal, so it learns to fill the expected phoneme in from context.

For a recitation checker that is the one unrecoverable failure. A model that
hallucinates the expected vowel out of noise can never report that the vowel
was dropped, and every real error becomes a silent pass -- the opposite of
what this exists to do.

So each range stops where a short vowel still survives in the signal:
 * noise at 5 dB SNR rather than 0, where a vowel between two consonants is
   genuinely gone,
 * gain down 9 dB rather than 12,
 * the breath fade to -12 dB rather than -18, which was an eighth of the
   amplitude by the end of the phrase.
A stretched clip gets 12 dB; see _gentle.

Still far below studio, and still covering someone reciting quietly into a
phone across the room.
"""


def pad_silence(wave: np.ndarray, rng: random.Random,
                lead: tuple = (0.0, 1.5), tail: tuple = (0.0, 0.8),
                sample_rate: int = SAMPLE_RATE,
                noise_floor: float = SILENCE_FLOOR) -> np.ndarray:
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


def add_noise(wave: np.ndarray, rng: random.Random, snr_db: tuple = (5.0, 30.0),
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


def in_room(wave: np.ndarray, clap: np.ndarray, rng: random.Random,
            wet: tuple = (0.3, 0.8)) -> np.ndarray:
    """The clip in a real room, given what that room does to a clap.

    ``clap`` starts at the clap itself, so nothing moves in time and a label
    says when as well as it did.
    """
    heard = _fft_convolve(wave, clap)[:wave.size]
    level = np.sqrt(np.mean(wave.astype(np.float64) ** 2))
    heard = heard * (level / (np.sqrt(np.mean(heard ** 2)) + 1e-12))
    if float(clap[0]) < 0:             # or it would cancel what it joins
        heard = -heard
    mix = rng.uniform(*wet)
    return ((1.0 - mix) * wave + mix * heard).astype(np.float32)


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
    size = _quick(n)
    out = np.fft.irfft(np.fft.rfft(a.astype(np.float64), size) *
                       np.fft.rfft(b.astype(np.float64), size), size)
    return out[:n]


@functools.lru_cache(maxsize=None)
def _smooth(limit: int) -> np.ndarray:
    """Every number up to ``limit`` made of twos, threes and fives."""
    found = [2 ** a * 3 ** b * 5 ** c
             for a in range(limit.bit_length())
             for b in range(limit.bit_length())
             for c in range(limit.bit_length())
             if 2 ** a * 3 ** b * 5 ** c <= limit]
    return np.array(sorted(found))


def _quick(n: int) -> int:
    """The next length up that an FFT is quick at.

    A clip is as long as it happens to be, and an FFT over a length with a
    large prime in it takes ten times one over its neighbour.
    """
    sizes = _smooth(1 << 24)
    return int(sizes[np.searchsorted(sizes, n)]) if n <= sizes[-1] else n


@functools.lru_cache(maxsize=None)
def _has_ffmpeg() -> bool:
    """Asked once: looking along PATH took 15 ms, two or three times a clip."""
    import shutil
    return shutil.which("ffmpeg") is not None


TARGET_RATE = 11.5
"""Fastest speech rate to augment towards, in phonemes a second.

The corpus runs 3.6 to 5.9 and is entirely tartil -- not one reciter in it
reads hadr. A model trained on it has never heard fast recitation, which is
why reading quickly fails, and no amount of streaming or windowing changes
that. Judged by ear from samples at 1.0 to 2.5 times: 11.5 is about where it
stops sounding like a person reciting.
"""

MAX_FACTOR = 2.2
"""Hard cap on the stretch, whatever rate it leaves.

Rate alone does not predict how fast a recitation *sounds*. Al-Hussary at
2.5 times is 9 phonemes a second and sounds faster than Benkirane at the
same multiple reaching 11 -- a slow, deliberate style with long madd reads
as rushed well before the phoneme count says so. So both bind: the target
rate caps the fast reciters and this caps the slow ones.
"""

MIN_FACTOR = 0.85


def change_tempo(wave: np.ndarray, rng: random.Random,
                 rate_now: Optional[float] = None,
                 target_rate: float = TARGET_RATE,
                 max_factor: float = MAX_FACTOR,
                 min_factor: float = MIN_FACTOR) -> np.ndarray:
    """Stretch the recitation in time, leaving the voice where it is.

    This used to resample, which moves tempo and pitch together, and the
    docstring called that deliberate -- a different speaker's pitch being as
    useful a variation as a different tempo. Listening says otherwise: at the
    multiples needed to reach hadr it does not sound like a faster reciter,
    it sounds like a child. A person reciting quickly does not develop a
    higher voice.

    So tempo moves on its own here, and the voice is a separate augmentation
    with a range of its own.

    The factor is drawn from the clip's own speech rate where that is known,
    not from a fixed multiplier: the same 2.0 takes the slowest reciter to a
    plausible 7 phonemes a second and the fastest to nearly 12, which nobody
    produces.
    """
    if rate_now and rate_now > 0:
        reach = min(max_factor, max(1.0, target_rate / rate_now))
        factor = rng.uniform(min_factor, reach)
    else:
        factor = rng.uniform(min_factor, 1.6)
    if abs(factor - 1.0) < 1e-3:
        return wave
    return _ffmpeg_filter(wave, f"atempo={factor:.4f}") if factor <= 2.0 else \
        _ffmpeg_filter(wave, f"atempo=2.0,atempo={factor / 2.0:.4f}")


VOICE_SHIFT = (1.08, 1.45)
"""Pitch-and-formant shift, for voices the corpus does not contain.

Fifteen adult men recite this corpus. Every woman and every child using the
app is out of distribution, and that is a real gap rather than a cosmetic
one.

Shifting pitch and formants together is what makes a voice sound like a
different person rather than like a tape played fast, and the range matters:
a woman's voice sits roughly 1.1 to 1.25 above a man's and a child's 1.25 to
1.5. The old augmentation reached those ratios only as a side effect of
stretching for tempo, at 2.0 and beyond, which is far outside any human
voice -- hence the cartoon.

Nothing here is written to disk. Augmentation happens per epoch so the model
sees a different rendering each time, and a stored one would be both a
memorisable artefact and, as you said, simply bad audio to keep.
"""


def change_voice(wave: np.ndarray, rng: random.Random,
                 shift: tuple = VOICE_SHIFT) -> np.ndarray:
    """Raise pitch and formants together, holding the duration.

    Resampling alone shifts both but drags the tempo with it; the tempo is
    then put back, so the speaker changes and the recitation does not.
    """
    k = rng.uniform(*shift)
    if abs(k - 1.0) < 1e-3:
        return wave
    rate = int(SAMPLE_RATE * k)
    back = 1.0 / k
    chain = f"asetrate={rate},aresample={SAMPLE_RATE}"
    while back < 0.5:                      # atempo's floor is 0.5
        chain += ",atempo=0.5"
        back /= 0.5
    chain += f",atempo={back:.4f}"
    return _ffmpeg_filter(wave, chain)


def change_tone(wave: np.ndarray, rng: random.Random, most_db: float = 5.0
                ) -> np.ndarray:
    """Make the voice a little brighter, darker, thinner or fuller.

    A smooth curve over pitch, never more than ``most_db`` either way: enough
    for another chest or microphone, not enough to turn one sound into
    another, which sharp peaks could.
    """
    if not wave.size:
        return wave
    size = _quick(wave.size)
    at = np.log2(np.maximum(np.fft.rfftfreq(size, 1 / SAMPLE_RATE), 60.0))
    points = np.log2([60, 200, 600, 1800, 4000, 8000])
    curve = np.interp(at, points, [rng.uniform(-most_db, most_db)
                                   for _ in points])
    out = np.fft.irfft(np.fft.rfft(wave, size) * 10 ** (curve / 20), size)
    out = out[:wave.size]
    out *= np.sqrt(np.mean(wave ** 2) / (np.mean(out ** 2) + 1e-12))
    return out.astype(np.float32)


@functools.lru_cache(maxsize=None)
def _av():
    """ffmpeg's libraries inside this process, or None if not installed.

    Starting the ffmpeg program takes 80 ms and stretching a ten-second clip
    takes 13. Two or three starts to a clip was most of what the data workers
    did, and the GPU waited on them.
    """
    try:
        import av
    except ImportError:
        return None
    av.logging.set_level(None)
    return av


def _pull(graph, av) -> list:
    out = []
    while True:
        try:
            out.append(graph.pull().to_ndarray().reshape(-1))
        except (av.error.BlockingIOError, av.error.EOFError):
            return out


def _frames(pcm: np.ndarray, av, size: int = 4096):
    for at in range(0, pcm.size, size):
        frame = av.AudioFrame.from_ndarray(pcm[None, at:at + size],
                                           format="s16", layout="mono")
        frame.sample_rate, frame.pts = SAMPLE_RATE, at
        yield frame


def _av_filter(wave: np.ndarray, chain: str, av) -> np.ndarray:
    """The same filter chain, without starting a program for it."""
    graph = av.filter.Graph()
    last = graph.add_abuffer(sample_rate=SAMPLE_RATE, format="s16",
                             layout="mono")
    for step in chain.split(","):
        node = graph.add(*step.split("=", 1))
        last.link_to(node)
        last = node
    for step in (("aformat", f"sample_fmts=s16:sample_rates={SAMPLE_RATE}"),
                 ("abuffersink",)):
        node = graph.add(*step)
        last.link_to(node)
        last = node
    graph.configure()
    out = []
    for frame in _frames((np.clip(wave, -1.0, 1.0) * 32767).astype("<i2"), av):
        graph.push(frame)
        out += _pull(graph, av)
    graph.push(None)
    out += _pull(graph, av)
    return np.concatenate(out).astype(np.float32) / 32767.0


def _av_codec(wave: np.ndarray, name: str, container: str, bitrate: int,
              sample_rate: int, av) -> np.ndarray:
    """Encode and decode in memory."""
    import io

    packed = io.BytesIO()
    with av.open(packed, "w", format=container) as sink:
        stream = sink.add_stream(name, rate=sample_rate)
        stream.codec_context.layout = "mono"
        stream.codec_context.bit_rate = bitrate * 1000
        for frame in _frames((np.clip(wave, -1.0, 1.0) * 32767).astype("<i2"),
                             av):
            sink.mux(stream.encode(frame))
        sink.mux(stream.encode(None))
    packed.seek(0)
    out = []
    even = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    with av.open(packed) as source:
        for frame in source.decode(audio=0):
            out += [f.to_ndarray().reshape(-1) for f in even.resample(frame)]
    out += [f.to_ndarray().reshape(-1) for f in even.resample(None)]
    late = LATE.get(name, 0)
    return np.concatenate(out)[late:].astype(np.float32) / 32767.0


LATE = {"aac": 1024, "libmp3lame": 529}
"""Samples an encoder adds in front that nothing takes off again.

It matters where a clip's sounds are matched to times. Through the ffmpeg
program an mp3 came back 1,105 samples late, 69 ms, and aac not at all: m4a
cannot be written to a pipe, so it failed every time and the clip was returned
as it was. Nothing trained before December 2026 has heard aac.
"""


def _ffmpeg_filter(wave: np.ndarray, chain: str) -> np.ndarray:
    """Run one ffmpeg filter chain over raw PCM, in and out through pipes.

    communicate() does the feeding. A bare stdin.write() deadlocks once the
    samples exceed the pipe buffer -- ffmpeg stops reading to write output
    nobody is draining, and both ends wait -- and so does writing from a
    helper thread: communicate() opens by flushing stdin, which blocks on the
    buffer lock that thread holds, so the main thread never reaches the loop
    that would drain stdout, and the timeout never starts. communicate(input=)
    writes stdin and drains stdout in one selector loop, which is the point
    of it.
    """
    import subprocess

    if wave.size < 256:
        return wave
    if _av() is not None:
        try:
            return _av_filter(wave, chain, _av())
        except Exception:
            pass                       # the program can still do it
    if not _has_ffmpeg():
        return wave
    pcm = (np.clip(wave, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    proc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-nostdin",
         "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
         "-filter:a", chain,
         "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "pipe:1"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    try:
        out, _ = proc.communicate(input=pcm, timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return wave
    except BrokenPipeError:
        proc.kill()
        proc.communicate()
        return wave
    if not out:
        return wave
    return np.frombuffer(out, dtype="<i2").astype(np.float32) / 32767.0


def apply_gain(wave: np.ndarray, rng: random.Random,
               gain_db: tuple = (-9.0, 6.0)) -> np.ndarray:
    return (wave * (10 ** (rng.uniform(*gain_db) / 20))).astype(np.float32)


def band_limit(wave: np.ndarray, rng: random.Random,
               band_hz: tuple = (120.0, 7000.0),
               sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Roll off the extremes, the way a phone mic and a codec both do."""
    low, high = band_hz
    low = rng.uniform(low * 0.5, low)
    high = rng.uniform(high, min(high * 1.1, sample_rate / 2 - 100))
    size = _quick(wave.size)
    spectrum = np.fft.rfft(wave, size)
    freqs = np.fft.rfftfreq(size, 1 / sample_rate)
    spectrum[(freqs < low) | (freqs > high)] = 0
    return np.fft.irfft(spectrum, size)[:wave.size].astype(np.float32)


def _gentle(config: AugmentConfig) -> AugmentConfig:
    """The chain as it applies to a clip that has already been stretched.

    What goes entirely: the codec, hard clipping, the breath fade and the
    voice shift. The first two are the ones that click; the breath fade
    quietens the end of a phrase that is already shorter than it was; and the
    voice shift is a second resample on top of the stretch, which is where
    "barely clear what he is saying" comes from.

    What stays, softened: noise no worse than 12 dB signal-to-noise instead of
    0, and a drier room. What stays untouched: band-limiting, gain and the
    padding, none of which obscure the words.
    """
    from dataclasses import replace
    return replace(
        config,
        codec_prob=0.0,
        clip_prob=0.0,
        breath_prob=0.0,
        voice_prob=0.0,
        snr_db=(max(config.snr_db[0], 12.0), config.snr_db[1]),
        reverb_wet=(config.reverb_wet[0], min(config.reverb_wet[1], 0.3)),
    )


def augment(wave: np.ndarray, config: AugmentConfig = None,
            seed: Optional[int] = None,
            noises: Optional[Sequence[np.ndarray]] = None,
            sample_rate: int = SAMPLE_RATE,
            rate_now: Optional[float] = None,
            clap: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply the chain. Order matters: speed and room before the microphone,
    noise and clipping after it, which is the order the real signal path has.
    ``noises`` and ``clap``, a room's, are used in place of made up ones.
    """
    config = config or AugmentConfig()
    rng = random.Random(seed)
    out = np.asarray(wave, dtype=np.float32).reshape(-1)
    if out.size == 0:
        return out

    stretched = False
    if rng.random() < config.speed_prob:
        before = out.size
        out = change_tempo(out, rng, rate_now, config.target_rate,
                           config.max_factor)
        stretched = abs(out.size - before) > before * 0.02

    # A stretched clip is already hard to follow, and the damage does not add
    # up gently: time-stretching leaves its own transients, and a codec at
    # 12 kbit on top of them is where the clicks come from. The point of the
    # fast clip is that the model hears fast recitation, which it cannot do
    # through audio no listener can parse either. So a clip gets speed or the
    # heavy end of the chain, not both.
    if stretched:
        config = _gentle(config)

    if rng.random() < config.voice_prob:
        out = change_voice(out, rng, config.voice_shift)
    if rng.random() < config.reverb_prob:
        out = (in_room(out, clap, rng) if clap is not None else
               reverb(out, rng, config.rt60, sample_rate, config.reverb_wet))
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
          ("aac", "adts", (24, 64)),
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
    import subprocess
    import threading

    if wave.size < 256:
        return wave

    name, container, bitrates = rng.choice(list(codecs))
    bitrate = rng.randint(*bitrates)
    if _av() is not None:
        try:
            return _as_long(_av_codec(wave, name, container, bitrate,
                                      sample_rate, _av()), wave.size)
        except Exception:
            pass                       # the program can still do it
    if not _has_ffmpeg():
        return wave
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
    return _as_long(np.frombuffer(out_bytes, dtype="<i2").astype(np.float32)
                    / 32767.0, wave.size)


def _as_long(out: np.ndarray, size: int) -> np.ndarray:
    """A codec may hand back a slightly different length. The label describes
    the speech, not the sample count, but a drifting length upsets the frame
    arithmetic, so it is trimmed or padded back."""
    if out.size < size:
        out = np.pad(out, (0, size - out.size))
    return out[:size].astype(np.float32)


def breath_decay(wave: np.ndarray, rng: random.Random,
                 floor_db: tuple = (-12.0, -4.0),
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
