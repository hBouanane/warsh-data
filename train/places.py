"""Real rooms and real noises, for recitation recorded in neither.

Read from https://www.openslr.org/28/ (Apache 2.0), unpacked: echoes measured
in real rooms, and noises recorded in the world. The echoes that file has made
by computer are left out, being what warshdata.augment makes already.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

RATE = 16000
LONGEST = 1.2
"""Seconds of echo kept. A hall that rings longer buries the next sound."""


class Places:
    def __init__(self, folder) -> None:
        root = Path(folder)
        real = sorted(root.rglob("real_rirs_isotropic_noises/*.wav"))
        self.rooms = [p for p in real if "noise" not in p.stem.lower()]
        self.noises = ([p for p in real if "noise" in p.stem.lower()]
                       + sorted(root.rglob("pointsource_noises/*.wav")))
        if not self.rooms or not self.noises:
            raise FileNotFoundError(f"no rooms or noises under {root}")

    @staticmethod
    def _read(path, rng: random.Random, seconds: float = 0.0) -> np.ndarray:
        import soundfile as sf

        with sf.SoundFile(str(path)) as f:
            if f.samplerate != RATE:
                raise ValueError(f"{path} is at {f.samplerate} Hz")
            want = int(seconds * RATE) or f.frames
            if f.frames > want:
                f.seek(rng.randrange(f.frames - want))
            wave = f.read(want, dtype="float32", always_2d=True)
        return wave[:, rng.randrange(wave.shape[1])]

    def noise(self, rng: random.Random, size: int):
        """Some noise, or None if what was picked is silent."""
        wave = self._read(rng.choice(self.noises), rng, size / RATE)
        wave = wave - wave.mean() if wave.size else wave
        return wave if wave.size > 400 and np.abs(wave).max() > 1e-4 else None

    def room(self, rng: random.Random) -> np.ndarray:
        """What the room does to a clap, from the clap itself on."""
        clap = self._read(rng.choice(self.rooms), rng)
        clap = clap[int(np.abs(clap).argmax()):][:int(LONGEST * RATE)].copy()
        fade = min(clap.size, RATE // 10)
        clap[clap.size - fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        return clap / (np.sqrt(np.sum(clap ** 2)) + 1e-9)
