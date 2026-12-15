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
    quiet = A.AugmentConfig(silence_prob=0, noise_prob=0, reverb_prob=0,
                            speed_prob=0, gain_prob=0, band_prob=0, clip_prob=0)
    assert np.array_equal(A.augment(speech, quiet, seed=1), speech)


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


def test_speed_change_shortens_or_lengthens_the_clip(speech):
    import random

    class Fixed(random.Random):
        def __init__(self, value):
            super().__init__(0)
            self.value = value

        def uniform(self, a, b):
            return self.value

    assert A.change_speed(speech, Fixed(2.0)).size == pytest.approx(
        speech.size / 2, rel=0.01)
    assert A.change_speed(speech, Fixed(0.5)).size == pytest.approx(
        speech.size * 2, rel=0.01)
    assert A.change_speed(speech, Fixed(1.0)).size == speech.size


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
