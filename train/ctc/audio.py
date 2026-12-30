"""The sound of a clip: cut from its recording, or joined from stored pieces."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .clips import SAMPLE_RATE, Clip

MAX_GAP = 3.0
"""Longest real gap a joined clip may contain, in seconds.

Measured over 127,314 adjacent pairs: the median gap is 0.74 s and 99.8% are
under three seconds, but the tail runs to 96 -- holes in Al-Hussary's radio
tapes, where the segmenter found no speech because there was none. Cutting a
span across one of those would hand the model a minute of audio no label
accounts for.

At three seconds, 118,668 of 118,964 joins are cut from the recording whole
and 296 fall back, 235 of them Hussary's. Two seconds would cost 3,394 joins
for nothing -- a two-second pause is a long breath -- and five would admit the
holes.
"""

GAP_SPLICE = 0.005
"""Fade at each side of a spliced-in pause, in seconds.

Concatenating speech to silence leaves a step in the waveform, and two of them
per gap. A step is a click, and a click at the one place in the clip where the
label says "stop" is the cheapest cue in the data -- the model would find the
stops by listening for the edit rather than for the reciter. Five
milliseconds, below the scale of any phoneme, and the clips carry 40 ms of
padding at each end for it to land in.
"""

GAPS_FILE = "gaps.json"
"""Real pause lengths, per reciter, measured from the corpus.

A stitched pause used to be drawn from a flat 0.35-1.60 s, which I described
as "the shortest waqf in the corpus" to "near the median gap". Both were
wrong, and badly: measured across 127,314 adjacent pairs the median gap is
0.74 s, the shortest is 0.12 s, and the spread between reciters is ninefold --

    ahmad-deban                median 0.20 s
    hicham-lharraz                    0.30 s
    abdelmoujib-benkirane             0.58 s
    al-qaria-yassen                   0.74 s
    abdulbasit-abdulsamad             1.32 s
    mahmoud-khalil-al-hussary         1.76 s

So the old range was longer than every pause Deban takes and shorter than
most of Hussary's: a model given those clips would learn a pause length no
reciter in the corpus produces.

The file holds 300 real gap lengths per reciter rather than a range, so a
drawn pause has the shape of that reciter's breathing and not just its
extent. It is only needed for the joins that cannot be cut from the source
recording.
"""


class ClipStore:
    """Audio for an example: a span of the source recording where one exists,
    and the stored segment clips otherwise.

    Cutting from the source is the better of the two and not only on storage.
    A joined example used to be assembled from the stored pieces with an
    invented pause between them -- three splices and a silence nobody
    recited. The span holds the pause the reciter actually took, breath and
    all, and has no splice in it at all. Verified sample-identical to the
    stored clip for the same segment, correlation 1.0000.

    ``sources`` is a directory of 16 kHz flac, one per recording, laid out as
    ``<reciter>/<name>.flac``. Flac rather than the published mp3 because a
    span has to be seeked to: twelve seconds out of an mp3 costs 190 ms and
    rises with the position in the file, where flac costs 5 ms whatever the
    position. A GPU spends 60-250 ms on a clip, so one is free and the other
    is not.

    Shards are still cached for the fallback, because clips of one recording
    arrive together once the sampler is length-sorted.
    """

    def __init__(self, repo_id: str, local_root: Optional[Path] = None,
                 max_cached: int = 6, sources: Optional[Path] = None,
                 spans: Optional[Dict[str, tuple]] = None,
                 gaps: Optional[Dict[str, Sequence[float]]] = None,
                 max_gap: float = MAX_GAP) -> None:
        self.repo_id = repo_id
        self.local_root = Path(local_root) if local_root else None
        self.max_cached = max_cached
        self.sources = Path(sources) if sources else None
        self.spans = spans or {}
        self.gaps = gaps or {}
        self.max_gap = max_gap
        self._cache: Dict[str, Dict[str, bytes]] = {}
        self._order: List[str] = []
        self._complained: set = set()
        self._fs = None

    @property
    def rng(self):
        if getattr(self, "_rng", None) is None:
            self._rng = np.random.default_rng(0)
        return self._rng

    def _shard(self, source_id: str) -> Dict[str, bytes]:
        if source_id in self._cache:
            return self._cache[source_id]
        import pyarrow.parquet as pq

        local = (self.local_root / "data" / f"{source_id}.parquet"
                 if self.local_root else None)
        if local is not None and local.exists():
            table = pq.ParquetFile(local).read(columns=["segment_id", "audio"])
        else:
            from huggingface_hub import HfFileSystem

            from warshdata.hub import _open_projected

            if self._fs is None:
                self._fs = HfFileSystem()
            table = _open_projected(
                self._fs, f"datasets/{self.repo_id}/data/{source_id}.parquet"
            ).read(columns=["segment_id", "audio"])

        clips = {sid: blob["bytes"]
                 for sid, blob in zip(table.column("segment_id").to_pylist(),
                                      table.column("audio").to_pylist())
                 if isinstance(blob, dict) and blob.get("bytes")}
        self._cache[source_id] = clips
        self._order.append(source_id)
        while len(self._order) > self.max_cached:
            self._cache.pop(self._order.pop(0), None)
        return clips

    def _source(self, source_id: str) -> Optional[Path]:
        if not self.sources:
            return None
        slug, name = source_id.split("/")[-2:]
        path = self.sources / slug / f"{name}.flac"
        return path if path.exists() else None

    def _span(self, path: Path, start_ms: int, end_ms: int) -> np.ndarray:
        import soundfile as sf

        wave, _ = sf.read(path, dtype="float32",
                          start=int(start_ms / 1000 * SAMPLE_RATE),
                          frames=int((end_ms - start_ms) / 1000 * SAMPLE_RATE))
        return np.asarray(wave).reshape(-1)

    def from_source(self, clip: Clip) -> Optional[np.ndarray]:
        """The clip as one span of its recording, or None if that cannot be.

        Returns None rather than guessing when the recording is not here, a
        segment has no recorded position, or the gap between two parts is too
        long to be a pause -- over three seconds, which is a hole in the tape
        rather than a breath, the worst of them 96 seconds. Those fall back to
        the stored clips, where only the silence is invented.
        """
        path = self._source(clip.source_id)
        if path is None:
            return None
        try:
            parts = [self.spans[sid] for sid in clip.segment_ids]
        except KeyError:
            return None
        holes = [(parts[i + 1][0] - parts[i][1]) / 1000
                 for i in range(len(parts) - 1)]
        if holes and max(holes) > self.max_gap:
            return None
        try:
            return self._span(path, parts[0][0], parts[-1][1])
        except Exception as exc:                       # a truncated file, say
            if clip.source_id not in self._complained:
                print(f"  ({path.name}: {exc}; using the stored clips)")
                self._complained.add(clip.source_id)
            return None

    def waveform(self, clip: Clip) -> Optional[np.ndarray]:
        """One array for the clip: a span of the recording where possible."""
        import io

        import soundfile as sf

        whole = self.from_source(clip)
        if whole is not None and whole.size:
            return self._cut(clip, whole)

        shard = self._shard(clip.source_id)
        parts = []
        for segment_id in clip.segment_ids:
            data = shard.get(segment_id)
            if not data:
                return None
            wave, _ = sf.read(io.BytesIO(data), dtype="float32")
            parts.append(np.asarray(wave).reshape(-1))
        if len(parts) == 1:
            return self._cut(clip, parts[0])
        return self._cut(clip, _stitch(parts, clip, self.rng, self.gaps))

    def _cut(self, clip: Clip, wave: np.ndarray) -> np.ndarray:
        """Stop the clip mid-phrase, where the example says to.

        The cut point was chosen at build time by forced alignment and lands
        at the end of a word, never where ikhfa, iqlab or idgham reaches into
        the word being removed. Here it is only applied.

        Faded over 5 ms: a cut leaves the waveform mid-cycle at a tenth of
        full scale, and a click at the end of every such clip is the cheapest
        cue in the data -- the model would learn the edit rather than the
        speech.
        """
        if clip.cut_seconds is None:
            return wave
        keep = min(wave.size, int(clip.cut_seconds * SAMPLE_RATE))
        if keep <= 0:
            return wave
        out = wave[:keep].copy()
        taper = min(int(GAP_SPLICE * SAMPLE_RATE), out.size)
        if taper > 1:
            ramp = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper)))
            out[-taper:] = (out[-taper:] * ramp).astype(out.dtype)
        if clip.tail_seconds > 0:
            from warshdata.augment import SILENCE_FLOOR

            width = int(clip.tail_seconds * SAMPLE_RATE)
            hush = self.rng.standard_normal(width).astype(np.float32)
            out = np.concatenate([out, hush * SILENCE_FLOOR])
        return out


def _stitch(parts: Sequence[np.ndarray], clip: Clip, rng,
            gaps: Optional[Dict[str, Sequence[float]]] = None) -> np.ndarray:
    """Concatenate the parts with a silence between them.

    The fallback, for a join whose real audio cannot be used -- see
    ClipStore.waveform. Where the source recording is available the span is
    cut from it whole, which needs no invented pause at all.

    The segmenter cuts the pause out: between two consecutive segments the
    median gap in the original recording is 1.54 seconds, and not one pair
    is contiguous. So concatenating glues speech directly to speech and
    produces a clip in which the reciter never stops -- while the label says
    they stopped, because the boundary is a waqf. The model would be trained
    to read a stop token off a transition with no silence in it.

    The length is drawn per clip rather than fixed. A constant silence is a
    cue the model can learn instead of the acoustics -- "0.7 seconds exactly
    means a stop" -- and it does not survive contact with a real reciter,
    whose pauses are as long as their breath requires.

    The gap is filled at the same floor as every other silence this pipeline
    makes -- see SILENCE_FLOOR. It used to be filled at this clip's own
    measured noise floor, which sounds more faithful and is worse: that floor
    can be ten times the lead-in's, so the one silence in the middle of the
    clip was the loud one, and a model could find the stop by looking for it.
    Where the clip should sound like a real room, augmentation does that over
    the whole clip, gap included.
    """
    choices = (gaps or {}).get(getattr(clip, "reciter_slug", ""), ())
    gap = (float(rng.choice(np.asarray(choices))) if len(choices)
           else float(rng.uniform(0.2, 1.2)))
    width = int(gap * SAMPLE_RATE)
    from warshdata.augment import SILENCE_FLOOR

    level = SILENCE_FLOOR
    taper = int(GAP_SPLICE * SAMPLE_RATE)
    out = [_taper(parts[0], taper, "out")]
    for part in parts[1:]:
        hush = rng.standard_normal(width).astype(np.float32) * level
        out += [hush, _taper(part, taper, "in")]
    return np.concatenate(out)


def _taper(wave: np.ndarray, width: int, which: str) -> np.ndarray:
    """Ease one end of a part to nothing, so a splice is not a step."""
    if width < 2 or wave.size < width * 2:
        return wave
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, width)))
    out = wave.copy()
    if which == "in":
        out[:width] = (out[:width] * ramp).astype(out.dtype)
    else:
        out[-width:] = (out[-width:] * ramp[::-1]).astype(out.dtype)
    return out
