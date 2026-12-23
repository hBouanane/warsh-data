"""Corrupting studio audio into something phone-shaped."""

from __future__ import annotations

import numpy as np
import pytest

from warshdata import augment as A


@pytest.fixture
def speech():
    """A tone with an envelope -- not speech, but it has the properties that
    matter here: finite, non-silent, and with a measurable power."""
    t = np.arange(A.SAMPLE_RATE * 2) / A.SAMPLE_RATE
    wave = np.sin(2 * np.pi * 220 * t) * np.hanning(t.size)
    return (wave * 0.4).astype(np.float32)


def test_the_chain_leaves_audio_a_model_can_consume(speech):
    for seed in range(12):
        out = A.augment(speech, seed=seed)
        assert out.dtype == np.float32
        assert out.size > 0
        assert np.all(np.isfinite(out)), "NaN or inf would poison a batch"
        assert np.max(np.abs(out)) <= 1.0, "must stay inside the sample range"


def test_the_same_seed_gives_the_same_corruption(speech):
    assert np.array_equal(A.augment(speech, seed=7), A.augment(speech, seed=7))
    assert not np.array_equal(A.augment(speech, seed=7),
                              A.augment(speech, seed=8))


def test_every_effect_can_be_switched_off(speech):
    """The probabilities are discovered rather than listed, so an effect
    added later cannot quietly escape this: the hand-written version passed
    until a codec and a breath fade were added, and then claimed audio was
    untouched while two effects were still running."""
    import dataclasses

    off = {f.name: 0 for f in dataclasses.fields(A.AugmentConfig)
           if f.name.endswith("_prob")}
    assert len(off) >= 7, f"only found {sorted(off)}"
    assert np.array_equal(A.augment(speech, A.AugmentConfig(**off), seed=1),
                          speech)


def test_the_new_effects_leave_usable_audio(speech):
    """A codec round trip and a breath fade both rewrite the waveform, so
    both can return something a model cannot consume."""
    import random

    for name, fn in (("codec", A.codec), ("breath_decay", A.breath_decay)):
        out = fn(speech, random.Random(0))
        assert out.dtype == np.float32, name
        assert out.size == speech.size, f"{name} changed the length"
        assert np.all(np.isfinite(out)), name
        assert np.max(np.abs(out)) <= 1.0, name


def test_breath_decay_attenuates_the_tail_and_keeps_the_head(speech):
    """Attenuation, never removal: deleting part of the audio would leave the
    label describing words that cannot be heard, and teach the model to
    produce text from nothing -- the one failure a recitation checker must
    not have."""
    import random

    out = A.breath_decay(speech, random.Random(0))
    head = slice(0, speech.size // 5)
    tail = slice(-speech.size // 10, None)
    assert np.allclose(out[head], speech[head]), "the opening must be intact"
    quieter = np.sqrt((out[tail] ** 2).mean()) / max(
        np.sqrt((speech[tail] ** 2).mean()), 1e-9)
    assert quieter < 0.95, "the tail should fade"
    assert np.count_nonzero(out) > 0.99 * np.count_nonzero(speech), (
        "nothing should be silenced outright")


def test_codec_survives_a_missing_ffmpeg(monkeypatch, speech):
    """A missing encoder should cost a weaker augmentation, not a dead run."""
    import random

    monkeypatch.setattr(A, "_has_ffmpeg", lambda: False)
    monkeypatch.setattr(A, "_av", lambda: None)
    assert np.array_equal(A.codec(speech, random.Random(0)), speech)


def test_silence_is_padded_with_a_floor_not_with_zeros(speech):
    """Digital silence is not something a microphone produces, and a model
    trained on exact zeros can read them as a boundary marker rather than as
    the absence of speech."""
    import random

    out = A.pad_silence(speech, random.Random(0), lead=(0.5, 0.5), tail=(0, 0))
    lead = out[: A.SAMPLE_RATE // 2]
    assert lead.size == A.SAMPLE_RATE // 2
    assert not np.all(lead == 0), "padding must not be digital silence"
    assert np.max(np.abs(lead)) < 1e-2, "but it must still be quiet"


def test_padding_keeps_the_speech_intact(speech):
    import random

    out = A.pad_silence(speech, random.Random(3), lead=(0.25, 0.25),
                        tail=(0.25, 0.25))
    offset = A.SAMPLE_RATE // 4
    assert np.array_equal(out[offset: offset + speech.size], speech)


def test_noise_lands_near_the_requested_snr(speech):
    import random

    for target in (0.0, 10.0, 25.0):
        out = A.add_noise(speech, random.Random(1), snr_db=(target, target))
        noise = out - speech
        measured = 10 * np.log10(np.mean(speech.astype(np.float64) ** 2) /
                                 max(np.mean(noise.astype(np.float64) ** 2), 1e-18))
        assert abs(measured - target) < 1.5, f"asked {target}, got {measured:.1f}"


def test_tempo_change_shortens_the_clip_without_moving_the_voice(speech):
    """Tempo and pitch move together only if you resample, and at the
    multiples hadr needs that does not sound like a faster reciter -- it
    sounds like a child. So the duration changes and the spectrum does not."""
    import random

    class Fixed(random.Random):
        def __init__(self, value):
            super().__init__(0)
            self.value = value

        def uniform(self, a, b):
            return self.value

    faster = A.change_tempo(speech, Fixed(2.0))
    assert faster.size == pytest.approx(speech.size / 2, rel=0.05)

    def centroid(x):
        mag = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, 1 / 16000)
        return float((mag * freqs).sum() / max(mag.sum(), 1e-9))

    # Within a few per cent: resampling to double speed would double it.
    assert centroid(faster) == pytest.approx(centroid(speech), rel=0.2)


def test_the_tempo_factor_comes_from_the_clips_own_rate(speech):
    """A fixed multiplier takes the slowest reciter to a plausible 7
    phonemes a second and the fastest to nearly 12, which nobody produces."""
    import random

    slow = A.change_tempo(speech, random.Random(0), rate_now=3.6)
    fast = A.change_tempo(speech, random.Random(0), rate_now=5.9)
    assert slow.size < fast.size      # the slow reciter is stretched further


def test_a_voice_shift_moves_the_spectrum_and_keeps_the_length(speech):
    """Fifteen adult men recite this corpus, so every woman and child using
    it is out of distribution."""
    import random

    other = A.change_voice(speech, random.Random(1), shift=(1.4, 1.4))
    assert other.size == pytest.approx(speech.size, rel=0.08)

    def centroid(x):
        mag = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, 1 / 16000)
        return float((mag * freqs).sum() / max(mag.sum(), 1e-9))

    assert centroid(other) > centroid(speech) * 1.1


def test_band_limiting_removes_energy_outside_the_band():
    import random

    t = np.arange(A.SAMPLE_RATE) / A.SAMPLE_RATE
    low = np.sin(2 * np.pi * 40 * t).astype(np.float32)       # below the band
    out = A.band_limit(low, random.Random(0), band_hz=(300.0, 7000.0))
    assert np.max(np.abs(out)) < np.max(np.abs(low)) * 0.2


def test_reverb_extends_nothing_and_keeps_the_direct_sound(speech):
    import random

    out = A.reverb(speech, random.Random(0), rt60=(0.3, 0.3))
    assert out.size == speech.size, "a clip must not grow past its label"
    assert np.corrcoef(out, speech)[0, 1] > 0.5, "the speech must survive"


def test_an_empty_clip_is_returned_rather_than_crashing():
    assert A.augment(np.zeros(0, dtype=np.float32)).size == 0


def test_a_silent_clip_does_not_divide_by_zero():
    silent = np.zeros(A.SAMPLE_RATE, dtype=np.float32)
    out = A.augment(silent, seed=5)
    assert np.all(np.isfinite(out))


def test_a_stretched_clip_skips_the_effects_that_obscure_the_words(speech,
                                                                   monkeypatch):
    """Speed or the heavy end of the chain, never both.

    Time-stretching leaves transients of its own, and a 12 kbit codec on top
    of them is audibly a string of clicks -- a fast clip nobody can parse
    teaches the model nothing about fast recitation.
    """
    real_tempo = A.change_tempo
    marker = {}

    def tempo(wave, *args, **kwargs):
        out = real_tempo(wave, *args, **kwargs)
        # The same 2% the chain itself uses: a 1% nudge obscures nothing.
        marker["stretched"] = abs(out.size - wave.size) > wave.size * 0.02
        return out

    monkeypatch.setattr(A, "change_tempo", tempo)
    ran = []
    for name in ("codec", "breath_decay", "change_voice"):
        monkeypatch.setattr(A, name,
                            lambda w, *a, _n=name, **k: ran.append(_n) or w)

    stretched = 0
    for seed in range(40):
        ran.clear()
        marker.clear()
        A.augment(speech, seed=seed, rate_now=3.6)
        if marker.get("stretched"):
            stretched += 1
            assert not ran, f"seed {seed} stretched and also ran {ran}"
    assert stretched, "no seed stretched the clip, so nothing was tested"


def test_an_unstretched_clip_still_gets_the_full_chain(speech, monkeypatch):
    monkeypatch.setattr(A, "change_tempo", lambda w, *a, **k: w)
    ran = []
    for name in ("codec", "breath_decay"):
        monkeypatch.setattr(A, name,
                            lambda w, *a, _n=name, **k: ran.append(_n) or w)
    for seed in range(40):
        A.augment(speech, seed=seed, rate_now=3.6)
    assert set(ran) == {"codec", "breath_decay"}


def test_nothing_in_the_chain_buries_a_vowel(speech):
    """No seed may leave the recitation so quiet or so buried that a short
    vowel is gone from the signal while the label still demands it.

    That does not teach "quiet means absent" -- it teaches the model to emit
    a phoneme it cannot hear, which is the one failure a checker must not
    have: an error then becomes a silent pass.
    """
    power = float((speech.astype(np.float64) ** 2).mean())
    for seed in range(60):
        out = A.augment(speech, seed=seed)
        ratio = float((out.astype(np.float64) ** 2).mean()) / power
        assert ratio > 0.02, f"seed {seed} left the clip at {ratio:.3f} power"


def test_the_quiet_ends_of_the_ranges_stay_where_they_were_judged():
    c = A.AugmentConfig()
    assert c.snr_db[0] >= 5.0
    assert c.gain_db[0] >= -9.0
    assert A._gentle(c).snr_db[0] >= 12.0


@pytest.mark.parametrize("change", [
    lambda A, w: A._ffmpeg_filter(w, "atempo=1.4000"),
    lambda A, w: A._ffmpeg_filter(w, "atempo=2.0,atempo=1.0500"),
    lambda A, w: A._ffmpeg_filter(
        w, "asetrate=19200,aresample=16000,atempo=0.8333"),
])
def test_inside_the_process_is_as_good_as_the_program(monkeypatch, change):
    """Same length, and each sound at the same moment and pitch."""
    from warshdata import augment as A
    if A._av() is None or not A._has_ffmpeg():
        pytest.skip("needs both")
    t = np.arange(16000 * 3) / 16000
    f = np.where((t * 2).astype(int) % 2, 440.0, 900.0)
    w = (0.4 * np.sin(2 * np.pi * np.cumsum(f) / 16000)
         * (np.sin(2 * np.pi * 1.5 * t) > -0.8)).astype(np.float32)
    here = change(A, w)
    # No falling back: that would compare the program with itself.
    monkeypatch.setattr(A, "_av", lambda: None)
    there = change(A, w)
    assert abs(here.size - there.size) <= 320
    n = min(here.size, there.size) // 512 * 512
    look = lambda x: np.abs(np.fft.rfft(
        x[:n].reshape(-1, 512) * np.hanning(512))).ravel()
    assert np.corrcoef(look(here), look(there))[0, 1] > 0.95


@pytest.mark.parametrize("kind", [("libopus", "ogg", (24, 24)),
                                  ("aac", "adts", (48, 48)),
                                  ("libmp3lame", "mp3", (64, 64))])
def test_a_codec_changes_the_sound_and_not_when_it_is(kind):
    import random
    if A._av() is None:
        pytest.skip("needs av")
    t = np.arange(48000) / 16000                    # a sweep: no two alike
    w = (0.4 * np.sin(2 * np.pi * (300 * t + 300 * t ** 2))).astype(np.float32)
    out = A.codec(w, random.Random(0), codecs=[kind])
    assert out.size == w.size and not np.array_equal(out, w)
    size = 1 << 17
    match = np.fft.irfft(np.fft.rfft(out, size)
                         * np.conj(np.fft.rfft(w, size)))
    late = int(match.argmax())
    assert min(late, size - late) <= 16             # a millisecond
    assert match.max() / (np.linalg.norm(out) * np.linalg.norm(w)) > 0.95
