"""Feedback while the recitation is still going, on a sliding window.

Wav2Vec2-BERT is bidirectional: it attends over the whole clip, so it cannot
emit anything until the audio ends. Real streaming needs a causal model, which
this is not. What it can do is re-read a window of the recent past often
enough that the feedback arrives while the reciter is still on the page.

The window has to be fixed, not growing. Attention is quadratic and this GPU
shows it plainly -- 2 s of audio takes 497 ms, 6 s takes 1.76 s, 20 s takes
9.5 s. Re-reading everything from the start falls behind within a few verses
and never catches up. A fixed 6-second window costs the same 1.76 s however
long the recitation runs.

That is a 1.8-second lag, and it is honest to call it that rather than live.
It is also enough: the reciter learns a word was wrong while still on the
same verse, which is what revision needs, instead of at the end when the
context is gone.

What this does *not* do is make the model better at fast recitation. The
corpus runs 3.6-5.9 phonemes a second and contains no hadr at all, so a
model trained on it has never heard one. Reading quickly fails for that
reason, and a sliding window changes when the answer arrives, not whether it
is right. The fix for fast reading is speed augmentation in training.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 6.0
"""Seconds of audio re-read each pass. Past this the lag grows faster than
the recitation does."""

HOP = 1.5
"""Seconds of new audio before the window is re-read. Shorter than the
compute time only wastes work, since passes would queue."""


class Session:
    """One recitation in progress: audio in, a verdict per word out.

    The reference words are matched left to right with a cursor that only
    advances. A word once judged is not revisited, because the window will
    slide past it and a later pass that no longer contains it would otherwise
    appear to un-say it -- feedback that changes its mind is worse than
    feedback that arrives late.
    """

    def __init__(self, words: Sequence[Dict[str, str]], model, vocab,
                 extractor, device: str = "cuda",
                 window: float = WINDOW, hop: float = HOP) -> None:
        self.words = list(words)
        self.model, self.vocab, self.extractor = model, vocab, extractor
        self.device = device
        self.window, self.hop = window, hop

        self.audio = np.zeros(0, dtype=np.float32)
        self.cursor = 0                      # first word not yet settled
        self.verdicts: List[Dict[str, object]] = []
        self.heard = ""
        self.passes = 0
        self.lag = 0.0
        self._consumed = 0                   # samples already read by a pass
        self._lock = threading.Lock()
        self._busy = False

    # ------------------------------------------------------------------ in

    def feed(self, chunk: np.ndarray) -> None:
        with self._lock:
            self.audio = np.concatenate([self.audio, chunk])

    @property
    def seconds(self) -> float:
        return self.audio.size / SAMPLE_RATE

    def due(self) -> bool:
        """Whether enough new audio has arrived to be worth another pass."""
        if self._busy:
            return False
        fresh = (self.audio.size - self._consumed) / SAMPLE_RATE
        return fresh >= self.hop

    # ----------------------------------------------------------------- out

    def advance(self) -> None:
        """Read the current window and settle whatever words it decides.

        A word is settled only when the window has moved past it, so its
        verdict was made with the whole word in view. The last word in the
        window is left unsettled: the reciter may still be in the middle of
        saying it, and judging half a word is how a checker invents errors.
        """
        from predict import transcribe_timed
        from verdict import judge_words

        with self._lock:
            if self._busy:
                return
            self._busy = True
            audio = self.audio.copy()
            self._consumed = audio.size

        try:
            started = time.time()
            width = int(self.window * SAMPLE_RATE)
            window = audio[-width:] if audio.size > width else audio
            offset = max(0, audio.size - width) / SAMPLE_RATE
            if window.size < SAMPLE_RATE // 2:
                return

            heard, times = transcribe_timed(self.model, self.vocab,
                                            self.extractor, window,
                                            self.device)
            self.heard = heard
            remaining = self.words[self.cursor:]
            if not remaining:
                return

            judged = judge_words(remaining, heard, times)
            # Settle only what the window finished hearing. Counting every
            # word the aligner touched settles them far too early: the model
            # emits phonemes for the whole window, the aligner spreads them
            # over all the words still outstanding, and words the reciter has
            # not reached get a verdict from audio of a different word. On a
            # 9-second clip that settled all five words by 4.5 seconds.
            #
            # The onset times say when each was actually heard, so a word
            # counts as finished only if it ended a margin before the window
            # did -- the reciter may still be in the middle of anything after
            # that.
            window_end = window.size / SAMPLE_RATE
            edge = window_end - self.hop
            settle = -1
            for i, w in enumerate(judged):
                if not w.get("heard") or "end" not in w:
                    break
                if w["end"] > edge:
                    break
                settle = i
            if settle < 0:
                return

            for i in range(settle + 1):
                w = dict(judged[i])
                if "start" in w:
                    w["start"] = round(w["start"] + offset, 3)
                    w["end"] = round(w["end"] + offset, 3)
                self.verdicts.append(w)
            self.cursor += settle + 1
            self.passes += 1
            self.lag = round(time.time() - started, 2)
        finally:
            self._busy = False

    def finish(self) -> None:
        """Settle whatever is left, with the tail of the audio in full."""
        from predict import transcribe_timed
        from verdict import judge_words

        remaining = self.words[self.cursor:]
        if not remaining or self.audio.size < SAMPLE_RATE // 4:
            return
        width = int(self.window * SAMPLE_RATE)
        tail = self.audio[-width:] if self.audio.size > width else self.audio
        offset = max(0, self.audio.size - width) / SAMPLE_RATE
        heard, times = transcribe_timed(self.model, self.vocab,
                                        self.extractor, tail, self.device)
        for w in judge_words(remaining, heard, times):
            w = dict(w)
            if "start" in w:
                w["start"] = round(w["start"] + offset, 3)
                w["end"] = round(w["end"] + offset, 3)
            self.verdicts.append(w)
        self.cursor = len(self.words)

    def state(self) -> Dict[str, object]:
        settled = self.verdicts
        return {
            "seconds": round(self.seconds, 1),
            "settled": len(settled),
            "total": len(self.words),
            "passes": self.passes,
            "lag": self.lag,
            "heard": self.heard,
            "words": [
                {**w, "state": "done"} for w in settled
            ] + [
                {"text": w["text"], "ref": w.get("ref"), "state": "waiting"}
                for w in self.words[self.cursor:]
            ],
            "wrong": sum(1 for w in settled if w.get("verdict") == "wrong"),
            "minor": sum(1 for w in settled if w.get("verdict") == "minor"),
        }


def pcm16_to_float(data: bytes) -> np.ndarray:
    """Raw little-endian int16 from the browser to float32.

    The browser sends PCM rather than WebM because a MediaRecorder chunk
    after the first is not independently decodable -- it has no header, and
    feeding one to a decoder fails. Raw samples have no such problem and need
    no decode at all.
    """
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767.0
