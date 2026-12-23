"""Real rooms and noises must not move or bury what is recited."""

import random
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "src")]

from places import LONGEST, RATE, Places  # noqa: E402
from warshdata.augment import AugmentConfig, augment, in_room  # noqa: E402


@pytest.fixture
def places(tmp_path):
    real = tmp_path / "R" / "real_rirs_isotropic_noises"
    point = tmp_path / "R" / "pointsource_noises"
    made = tmp_path / "R" / "simulated_rirs"
    for d in (real, point, made):
        d.mkdir(parents=True)
    clap = np.zeros((RATE * 3, 2), np.float32)
    clap[800] = -0.9                               # late, and upside down
    clap[800 + 1600] = -0.3
    sf.write(real / "air_type1_hall.wav", clap, RATE)
    hum = 0.1 * np.sin(np.arange(RATE * 5) / 9)
    sf.write(real / "RVB2014_type1_noise_room.wav", hum, RATE)
    sf.write(point / "noise-free-sound-0001.wav", hum[:RATE], RATE)
    sf.write(made / "Room001.wav", clap, RATE)
    return Places(tmp_path)


def test_measured_rooms_and_recorded_noises_only(places):
    assert [p.stem for p in places.rooms] == ["air_type1_hall"]
    assert len(places.noises) == 2


def test_a_room_adds_an_echo_and_moves_nothing(places):
    clap = places.room(random.Random(0))
    assert abs(clap[0]) == np.abs(clap).max() and clap.size <= LONGEST * RATE
    wave = np.zeros(RATE, np.float32)
    wave[4000] = 0.5
    out = in_room(wave, clap, random.Random(0))
    assert out.size == wave.size and np.abs(out).argmax() == 4000
    assert out[4000] > 0.3 and abs(out[5600]) > 0.02


def test_noise_is_as_loud_as_it_was_asked_to_be(places):
    only = dict(noise_prob=1.0, reverb_prob=0, speed_prob=0, voice_prob=0,
                band_prob=0, silence_prob=0, gain_prob=0, breath_prob=0,
                clip_prob=0, codec_prob=0, snr_db=(10.0, 10.0))
    wave = 0.2 * np.sin(np.arange(RATE * 2) / 3).astype(np.float32)
    noise = places.noise(random.Random(1), wave.size)
    out = augment(wave, AugmentConfig(**only), seed=1, noises=[noise])
    got = 10 * np.log10(np.mean(wave ** 2) / np.mean((out - wave) ** 2))
    assert abs(got - 10) < 0.5
