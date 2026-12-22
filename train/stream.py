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

FINAL_WINDOW = 20.0
"""Seconds re-read by the closing pass. Bounded only because attention is
quadratic -- 20 s costs 9.5 s on this GPU, which is tolerable once."""

WARMUP = 3.0
"""Seconds to hear before settling anything.

The first pass has only one hop of audio -- 1.5 seconds -- and a
bidirectional model given 1.5 seconds is a much worse model than the same one
given nine. So the words at the very start, which a reciter is most likely to
be reading carefully, were being judged on the least context of the whole
recitation. Waiting for a few seconds costs nothing: the feedback is already
a second or two behind, and nobody corrects the first word of an ayah before
they have finished the second.
"""

CONTEXT = 2
"""Settled words kept in the window as context, and aligned against.

Cutting the audio at the cursor wrecks the word on the cut. The model is
bidirectional and a word with its onset removed is not that word any more:
starting a window 0.92 s in, mid-word, it read ``a rˤ tˤ u: b i`` where
``l m a ɣ dˤ u: b i`` was said, and the next window lost the ``w a`` of the
following word the same way. Three of five words came out wrong on a clip
the model transcribes at a PER of 0.03.

So the window reaches back over words already decided, and those words are
given to the aligner as well. Their audio then matches their own phonemes
instead of being pushed onto the first undecided word. Only words past the
context are settled; the rest are there to be read, not judged.
"""


class Session:
    """One recitation in progress: audio in, a verdict per word out.

    A verdict is shown as soon as the window has heard the word, and revised
    whenever a later pass can see that word better.

    I first made verdicts final, reasoning that feedback which changes its
    mind is worse than feedback that arrives late. That was wrong. A word
    judged on two seconds of audio was judged on the least context it will
    ever have, and the audio that would settle it arrives a moment later --
    so refusing to look again means keeping an answer we already know to be
    the worse one. On the clip this was built against, live said a word was
    wrong where one pass over the whole recording said it differed only by a
    tanween, and the later audio was sitting there unused.

    So a word stays open while the window can still reach it, and is revised
    in place. Revisions are marked, so a corrected verdict reads as a
    correction rather than as the checker contradicting itself.
    """

    def __init__(self, words: Sequence[Dict[str, str]], model, vocab,
                 extractor, device: str = "cuda",
                 window: float = WINDOW, hop: float = HOP) -> None:
        self.words = list(words)
        self.model, self.vocab, self.extractor = model, vocab, extractor
        self.device = device
        self.window, self.hop = window, hop

        self.audio = np.zeros(0, dtype=np.float32)
        self.cursor = 0                      # first word not yet judged
        self.decided: Dict[int, Dict[str, object]] = {}
        self.heard = ""
        self.passes = 0
        self.lag = 0.0
        self._consumed = 0                   # samples already read by a pass
        self._settled_to = 0                 # samples whose words are decided
        self._lock = threading.Lock()
        self._busy = False

    # ------------------------------------------------------------------ in

    def feed(self, chunk: np.ndarray) -> None:
        with self._lock:
            self.audio = np.concatenate([self.audio, chunk])

    @property
    def verdicts(self) -> List[Dict[str, object]]:
        return [self.decided[i] for i in sorted(self.decided)]

    @property
    def seconds(self) -> float:
        return self.audio.size / SAMPLE_RATE

    def due(self) -> bool:
        """Whether enough new audio has arrived to be worth another pass."""
        if self._busy or self.seconds < WARMUP:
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
            # The window starts where the cursor is, not at a fixed distance
            # back from the end. Taking the last six seconds regardless meant
            # the window still held the audio of words already settled, and
            # the aligner matched those phonemes onto the next word that had
            # not been settled yet -- so a clip the model transcribed at a PER
            # of 0.03 came out with three wrong words out of five. The
            # transcription was right the whole time; it was being compared
            # against the wrong words.
            # Reach back over CONTEXT settled words, to the start of the
            # earliest one, so no word sits on the cut.
            back = min(CONTEXT, self.cursor)
            start = 0
            if back:
                earlier = [self.decided[i] for i in
                           range(self.cursor - back, self.cursor)
                           if i in self.decided]
                starts = [w["start"] for w in earlier if "start" in w]
                if starts:
                    start = int(min(starts) * SAMPLE_RATE)
            elif self.cursor:
                start = self._settled_to
            if audio.size - start > width:
                # Falling behind -- a fast reciter outruns the GPU. Drop the
                # backlog rather than queue it: late feedback on an early
                # word is worth less than timely feedback on this one.
                start = audio.size - width
                back = 0
            window = audio[start:]
            offset = start / SAMPLE_RATE
            if window.size < SAMPLE_RATE // 2:
                return

            heard, times = transcribe_timed(self.model, self.vocab,
                                            self.extractor, window,
                                            self.device)
            self.heard = heard
            if self.cursor >= len(self.words):
                return
            # The context words first, then the undecided ones.
            against = self.words[self.cursor - back:]
            judged = judge_words(against, heard, times)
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
            # A word is finished only when the window has moved into the one
            # after it. Judging by the word's own end time is not enough: a
            # word cut in half by the window edge has heard phonemes that end
            # well before the edge, passes a time test, and is then judged as
            # though all of it had been heard. That is how a model with a PER
            # of 0.03 on a clip produced three wrong words out of five -- the
            # transcription was very nearly perfect and the attribution was
            # reading half a word at a time.
            #
            # Requiring the next word to have been heard too means the
            # window contained this word's ending, whatever the alignment
            # thought the timings were.
            # A word is finished only when the window has moved into the one
            # after it. Its own end time is not enough: a word cut in half by
            # the window edge has heard phonemes that end well before the
            # edge, passes a time test, and is judged as though all of it had
            # been heard.
            settle = back - 1
            for i in range(back, len(judged)):
                w = judged[i]
                if not w.get("heard") or "end" not in w:
                    break
                nxt = judged[i + 1] if i + 1 < len(judged) else None
                if nxt is None or not nxt.get("heard"):
                    break            # this word may still be in progress
                settle = i
            if settle < back:
                return

            # Only words this pass settles for the first time.
            #
            # Re-judging an already-decided word from a later pass makes it
            # worse. In a window that slides forward, a word's context
            # *degrades* with time: when it is first settled it sits at the
            # trailing edge with the whole window behind it, and every later
            # pass has it nearer the leading cut, until its onset is gone.
            # Revising the context words took two correct verdicts to wrong.
            # The pass that first settles a word is its best view.
            #
            # Later audio still corrects earlier verdicts -- but it takes a
            # pass over the whole recording to do it, not a sliding one. That
            # is what finish() is for.
            for i in range(back, settle + 1):
                index = self.cursor - back + i
                if index < 0:
                    continue
                w = dict(judged[i])
                if "start" in w:
                    w["start"] = round(w["start"] + offset, 3)
                    w["end"] = round(w["end"] + offset, 3)
                was = self.decided.get(index)
                if was and was.get("verdict") != w.get("verdict"):
                    w["revised_from"] = was.get("verdict")
                self.decided[index] = w
            last = judged[settle]
            if "end" in last:
                self._settled_to = min(audio.size,
                                       int((last["end"] + offset) * SAMPLE_RATE))
            self.cursor += settle + 1 - back
            self.passes += 1
            self.lag = round(time.time() - started, 2)
        finally:
            self._busy = False

    def finish(self) -> None:
        """Re-read the whole recording and correct every verdict it can.

        Not one closing window: a recitation longer than the window leaves
        its opening judged by the live passes, which is exactly the part the
        live passes are worst at. Al-Fil runs past twenty seconds, so a
        single closing window reached only its tail and the early words kept
        verdicts made from two seconds of audio.

        So the whole recording is swept in overlapping windows, each one
        anchored a couple of words behind where the last left off, as the
        live passes do -- but with no one waiting, so the windows are long
        and every word is judged with as much context as the GPU will hold.
        Attention is quadratic, which is why this is a sweep of long windows
        rather than one pass over everything.
        """
        from predict import transcribe_timed
        from verdict import judge_words

        if self.audio.size < SAMPLE_RATE // 4:
            return
        width = int(max(self.window, FINAL_WINDOW) * SAMPLE_RATE)
        audio = self.audio
        at = 0              # first word not yet re-judged
        start = 0

        while at < len(self.words) and start < audio.size:
            window = audio[start:start + width]
            if window.size < SAMPLE_RATE // 2:
                break
            offset = start / SAMPLE_RATE
            back = min(CONTEXT, at)
            heard, times = transcribe_timed(self.model, self.vocab,
                                            self.extractor, window,
                                            self.device)
            # Fixed for the pass: ``at`` advances below as words settle.
            base = at - back
            judged = judge_words(self.words[base:], heard, times)

            last_end = None
            settled_any = False
            for i, w in enumerate(judged):
                if not w.get("heard") or "end" not in w:
                    break
                index = base + i
                if index < 0:
                    continue
                # The final window of the recording has nothing after it, so
                # its last word is complete; earlier ones hold the tail back.
                tail = start + width >= audio.size
                nxt = judged[i + 1] if i + 1 < len(judged) else None
                if not tail and (nxt is None or not nxt.get("heard")):
                    break
                if i >= back:
                    entry = dict(w)
                    entry["start"] = round(w["start"] + offset, 3)
                    entry["end"] = round(w["end"] + offset, 3)
                    was = self.decided.get(index)
                    if was and was.get("verdict") != entry.get("verdict"):
                        entry["revised_from"] = was.get("verdict")
                    self.decided[index] = entry
                    at = index + 1
                    settled_any = True
                last_end = w["end"] + offset

            if not settled_any:
                break
            if start + width >= audio.size:
                break
            # Next window begins where this one stopped being sure, less the
            # context the following pass needs.
            nxt_start = int(((last_end or 0) - 1.0) * SAMPLE_RATE)
            start = max(start + width // 2, nxt_start)

        self.cursor = len(self.words)

    def compare(self) -> Dict[str, object]:
        """The same audio judged twice: live, and in one pass at the end.

        This is the measurement that says whether live mode can be trusted.
        The recitation is identical and the model is identical; the only
        difference is how much was in view when each word was judged, so any
        disagreement is the cost of not waiting, stated in words rather than
        in theory.
        """
        from predict import transcribe_timed
        from verdict import judge_words, summarise

        if self.audio.size < SAMPLE_RATE // 2:
            return {"error": "nothing recorded"}
        heard, times = transcribe_timed(self.model, self.vocab,
                                        self.extractor, self.audio,
                                        self.device)
        full = judge_words(self.words, heard, times)

        rows, agree = [], 0
        for i, word in enumerate(self.words):
            a = self.decided.get(i)
            b = full[i] if i < len(full) else None
            same = bool(a and b and a.get("verdict") == b.get("verdict"))
            agree += same
            rows.append({
                "text": word["text"], "ref": word.get("ref"), "same": same,
                "live": (a or {}).get("verdict"),
                "live_detail": (a or {}).get("detail"),
                "live_heard": (a or {}).get("heard"),
                "revised_from": (a or {}).get("revised_from"),
                "full": (b or {}).get("verdict"),
                "full_detail": (b or {}).get("detail"),
                "full_heard": (b or {}).get("heard"),
                "start": (b or {}).get("start"), "end": (b or {}).get("end"),
            })
        return {"rows": rows, "agree": agree, "total": len(self.words),
                "heard": heard, "full_summary": summarise(full),
                "live_summary": summarise(self.verdicts) if self.decided
                                else None,
                "seconds": round(self.seconds, 1)}

    def state(self) -> Dict[str, object]:
        settled = self.verdicts
        return {
            "seconds": round(self.seconds, 1),
            "settled": len(settled),
            "revised": sum(1 for w in settled if "revised_from" in w),
            "total": len(self.words),
            "passes": self.passes,
            "lag": self.lag,
            "heard": self.heard,
            "words": [
                {**self.decided[i], "state": "done"} if i in self.decided
                else {"text": self.words[i]["text"],
                      "ref": self.words[i].get("ref"), "state": "waiting"}
                for i in range(len(self.words))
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
