"""A page for reciting into, to see what the model heard.

`predict.py` answers the same question from the command line, but checking a
model against your own voice is a loop -- recite, look, recite again -- and a
loop with a shell command in it does not get run often enough.

Deliberately not a mushaf tracker. This answers one question: of the things
it flagged, which are real? So it shows both readings side by side, strict
and tolerant, and the gap between them is the answer. A flag that survives
tolerance is worth your attention; one that does not is the model holding you
to a professional reciter's tajweed when you were revising from memory.

    python train/ui.py --model Haitam03/warsh-ctc-v1

Then open http://127.0.0.1:8900. Nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional, Sequence
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import (Reader, compare,  # noqa: E402
                            second_opinion)
import beginner  # noqa: E402
import drills  # noqa: E402
import judge  # noqa: E402
import whole  # noqa: E402
from forms import word_forms  # noqa: E402
from stream import Session, pcm16_to_float
from verdict import fold, judge_words, summarise
from predict import (differences, load_model, read_audio,  # noqa: E402
                     soften, transcribe_timed)
from train_ctc import per  # noqa: E402

STATE: dict = {}


def _phonemizer():
    if "phonemizer" not in STATE:
        import quranic_phonemizer as qp

        STATE["phonemizer"] = qp.Phonemizer(riwayah="warsh")
    return STATE["phonemizer"]


def expected_for(ref: str) -> list:
    """The words of a span, each with its joined, stopped and started forms."""
    cache = STATE.setdefault("forms", {})
    if ref not in cache:
        cache[ref] = word_forms(_phonemizer(), ref)
    return cache[ref]


SURAHS = Path(__file__).resolve().parents[1] / "out" / "surahs.json"


def surah_list() -> list:
    """Every surah with its opening words, so the picker needs no name table.

    And its *own* verse count, which is not the familiar one: the phonemiser
    numbers by a different Warsh tradition -- al-Baqarah is 285 verses to the
    286 most mushafs print -- so a picker built on the usual numbers would
    quietly hand back the wrong text.
    """
    cached = STATE.get("surahs")
    if cached:
        return cached

    # Working it out takes most of a minute, and until then the page is blank,
    # so it is kept between runs -- for this version of the phonemiser only.
    from importlib.metadata import version
    kept = SURAHS.with_name(f"surahs-{version('quranic-phonemizer')}.json")
    if kept.exists():
        STATE["surahs"] = json.loads(kept.read_text(encoding="utf-8"))
        return STATE["surahs"]

    phonemizer = _phonemizer()
    out = []
    for n in range(1, 115):
        lo, hi = 1, 300
        try:
            first = phonemizer.analyse(f"{n}:1")
        except Exception:
            continue
        # Binary search the last verse rather than walking: 114 surahs by
        # linear scan is over six thousand analyse calls.
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                phonemizer.analyse(f"{n}:{mid}")
                lo = mid
            except Exception:
                hi = mid - 1
        opening = " ".join(w.text for w in first.words[:3])
        out.append({"n": n, "verses": lo, "opening": opening})
    STATE["surahs"] = out
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def word_faults(words: list, heard: str, tolerant: bool = False) -> list:
    """Which words the mismatches fall in, so the Arabic can be marked up.

    A list of phoneme flags is hard to act on: the reciter has to map
    "expected m, heard n" back onto the text themselves, in a script whose
    letters they may be reading rather than hearing. Marking the word is the
    whole difference between a report and a correction.

    Each word is scored by the phonemes that belong to it, so the alignment
    is done once over the clip and then attributed. An insertion is charged
    to the word it falls before, because a reciter who adds a sound has added
    it somewhere, and the word after is the one they were heading for.
    """
    import difflib

    spans, pos = [], 0
    for i, word in enumerate(words):
        n = len((soften(word["phonemes"]) if tolerant
                 else word["phonemes"]).split())
        spans.append((pos, pos + n, i))
        pos += n

    want = " ".join((soften(w["phonemes"]) if tolerant else w["phonemes"])
                    for w in words).split()
    got = (soften(heard) if tolerant else heard).split()

    faults = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=want, b=got, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        lo, hi = (i1, max(i2, i1 + 1))
        for start, end, idx in spans:
            if start < hi and end > lo:
                faults[idx] = "extra" if tag == "insert" else (
                    "missing" if tag == "delete" else "wrong")
    return [{"text": w["text"], "ref": w["ref"], "fault": faults.get(i)}
            for i, w in enumerate(words)]


def check(audio_path: Path, ref: str, head: str = "main") -> dict:
    """``head`` picks who is listened to: the final head, the early one, or
    the final head with the early one as a second opinion."""
    wave = read_audio(audio_path)
    placed = said = None
    if head == "both":
        said = STATE["readers"][0].read(wave)
        heard = said["heard"]
        times = [round(a * wave.size / 16000, 3) for a in said["at"]]
    elif head == "early":
        said = STATE["readers"][0].read(wave)
        if "early" not in said:
            return {"error": "this checkpoint has no early head"}
        heard = " ".join(said["early"])
        times = None
        placed = (said["heard"], [round(a * wave.size / 16000, 3)
                                  for a in said["at"]])
    else:
        heard, times = transcribe_timed(STATE["model"], STATE["vocab"],
                                        STATE["extractor"], wave,
                                        STATE["device"])
    STATE["last_wave"] = wave
    out = {"heard": heard, "seconds": round(wave.size / 16000, 1),
           "head": head}
    if not ref:
        return out

    try:
        words = expected_for(ref)
    except Exception as exc:
        out["error"] = f"could not read {ref!r}: {exc}"
        return out

    out["arabic"] = " ".join(w["text"] for w in words)
    judged = judge_words(words, heard, times)
    if head == "both" and "early" in said:
        judged = second_opinion(judged, said["early"], said["sure"])
    if placed:
        # The early head does not know when it heard anything; the final head
        # does, so each word is played back from there.
        for w, timed in zip(judged, judge_words(words, *placed)):
            if "start" in timed:
                w["start"], w["end"] = timed["start"], timed["end"]
    out["judged"] = judged
    # What this recitation should have sounded like, given where it stopped.
    expected = " ".join(
        f"{w['expected']} |" if w["heard"].endswith("|") else w["expected"]
        for w in judged)
    out["expected"] = expected
    out["summary"] = summarise(judged)
    # The phoneme view stays, behind a toggle: it is what to look at when the
    # word view says something surprising.
    for name, want, got in (("strict", expected, heard),
                            ("tolerant", soften(expected), soften(heard))):
        out[name] = {"match": round(1.0 - per(want, got), 3),
                     "flags": differences(want, got)}
    return out


def hafs_for(ref: str) -> list:
    """How Hafs says the words of a span, to know its readings by."""
    cache = STATE.setdefault("hafs_forms", {})
    if ref not in cache:
        if "hafs" not in STATE:
            import quranic_phonemizer as qp

            STATE["hafs"] = qp.Phonemizer(riwayah="hafs")
        cache[ref] = beginner.hafs_forms(STATE["hafs"], expected_for(ref))
    return cache[ref]


def check_beginner(audio_path: Path, ref: str) -> dict:
    """The right words with the right harakat; see beginner.py."""
    import torch

    wave = read_audio(audio_path)
    STATE["last_wave"] = wave
    words = expected_for(ref)
    reader = STATE["readers"][0]

    def run(piece):
        return reader._run(reader.model, piece)[0]

    try:
        probs = beginner.read_long(run, wave)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        probs = beginner.read_long(run, wave, window=8.0, overlap=3.0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    heard, frames, near = beginner.guesses(probs, STATE["vocab"])
    seconds = wave.size / 16000
    times = [round(f * seconds / len(probs), 3) for f in frames]
    judged = beginner.judge(judge_words(words, " ".join(heard), times), words,
                            heard, near, hafs_for(ref))
    return {"heard": " ".join(heard), "seconds": round(seconds, 1),
            "beginner": True, "judged": judged,
            "arabic": " ".join(w["text"] for w in words),
            "expected": " ".join(w["expected"] for w in judged),
            "summary": beginner.summarise(judged)}


def all_right(blob: bytes, ref: str, flagged: list) -> dict:
    """Keep a reading that was correct though something in it was flagged:
    what the next rule is made from, and tested on."""
    row = keep(blob, ref, "none", "beginner: read correctly, flagged "
               + (", ".join(flagged) or "nothing"), STATE["errorset"])
    drills.Notes(STATE["errorset"]).save(row["id"], {
        "ops": [], "confirmed": True, "beginner": True, "flagged": flagged})
    return {"ok": True, "id": row["id"]}


def check_all(audio_path: Path, ref: str, always: list = ()) -> dict:
    """One recording through every checkpoint."""
    wave = read_audio(audio_path)
    STATE["last_wave"] = wave
    return compare(STATE["readers"], wave, expected_for(ref), always)


def drill_list() -> list:
    """The mistakes to read out, with the ones already recorded marked."""
    if "drills" not in STATE:
        # Kept beside the recordings: they must go on meaning what they did
        # when they were read, whatever becomes of the code that chose them.
        kept = Path(STATE["errorset"]) / "prompts.json"
        if not kept.exists():
            first = drills.build(expected_for)
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(first, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        STATE["drills"] = json.loads(kept.read_text(encoding="utf-8"))
    done = {note.get("drill") for note in
            drills.Notes(STATE["errorset"]).load().values()}
    return [{**d, "done": d["id"] in done} for d in STATE["drills"]]


def recording_list() -> list:
    """Every kept recording with its words and what is marked in it."""
    notes = drills.Notes(STATE["errorset"])
    said, out = notes.load(), []
    for row in notes.recordings():
        note = said.get(row["id"], {})
        out.append({"id": row["id"], "ref": row["ref"], "note": row["note"],
                    "words": drills.base_words(expected_for(row["ref"])),
                    "ops": note.get("ops", []),
                    "confirmed": bool(note.get("confirmed"))})
    return out


def annotate(recording: str, ops: list) -> dict:
    notes = drills.Notes(STATE["errorset"])
    row = next((r for r in notes.recordings() if r["id"] == recording), None)
    if row is None:
        raise ValueError("no such recording")
    words = drills.base_words(expected_for(row["ref"]))
    note = notes.load().get(recording, {})
    note.update(ops=drills.clean_ops(ops, words), confirmed=True)
    notes.save(recording, note)
    return {"ok": True}


def _drill(drill_id: str) -> dict:
    drill = next((d for d in drill_list() if d["id"] == drill_id), None)
    if drill is None:
        raise ValueError("no such prompt")
    return drill


def listen_drill(blob: bytes, drill_id: str) -> dict:
    """What the model heard in a take that has not been kept yet."""
    drill = _drill(drill_id)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "take.webm"
        path.write_bytes(blob)
        wave = read_audio(path)
    return {"words": drills.listen(
        drill, expected_for(drill["ref"]), STATE["readers"][0].read(wave),
        judge_words, lambda a, b: fold(a) == fold(b))}


def check_whole(blob: bytes, ref: str) -> dict:
    """Each word judged whole, by the big model and by the last small one."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "take.webm"
        path.write_bytes(blob)
        wave = read_audio(path)
    STATE["last_wave"] = wave
    words, seconds = expected_for(ref), wave.size / 16000
    reader = STATE["readers"][0]
    run = lambda piece: reader._run(reader.model, piece)[0]
    heard = {"big": (reader.name, STATE["vocab"].tokens,
                     beginner.read_long(run, wave).clamp_min(1e-11).log()
                     .numpy())}
    for small in STATE["small"][-1:]:
        heard["small"] = small.name, small.vocab, small.log_probs(wave)
    models = []
    for kind, (name, tokens, probs) in heard.items():
        judged, _ = whole.judge(probs, words, tokens, frame=seconds / len(
            probs) if kind == "big" else 0.04)
        models.append(whole.shown(name, kind, judged))
    return {"seconds": round(seconds, 1), "models": models}


def judge_state() -> dict:
    if "judge" not in STATE:
        STATE["judge"] = judge.prompts(expected_for)
    notes = drills.Notes(STATE["judged"]).load()
    done = {n.get("drill") for n in notes.values()}
    return {"prompts": [{**p, "done": p["id"] in done}
                        for p in STATE["judge"]],
            "table": judge.table(STATE["judge"], notes)}


def _judged(prompt_id: str) -> dict:
    return next(p for p in judge_state()["prompts"] if p["id"] == prompt_id)


def listen_judge(blob: bytes, prompt_id: str) -> dict:
    prompt = _judged(prompt_id)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "take.webm"
        path.write_bytes(blob)
        wave = read_audio(path)
    heard = {"big, step 6000": STATE["readers"][0].read(wave)["heard"]}
    heard.update((m.name, m.read(wave)) for m in STATE["small"])
    words = expected_for(prompt["ref"])
    return {"reference": judge.reference(prompt, words),
            "heard": {name: judge.wrote(prompt, words, h, judge_words)
                      for name, h in heard.items()}}


def keep_judge(blob: bytes, prompt_id: str, true: dict, heard: dict) -> dict:
    prompt = _judged(prompt_id)
    row = keep(blob, f"{prompt['ref']}-{prompt['ref']}",
               "wrong-letter" if prompt["wrong"] else "none", prompt_id,
               STATE["judged"])
    drills.Notes(STATE["judged"]).save(row["id"], {
        "ops": prompt["ops"], "confirmed": True, "drill": prompt_id,
        "true": true, "heard": heard})
    return {"ok": True, "table": judge_state()["table"]}


def keep_drill(blob: bytes, drill_id: str) -> dict:
    drill = _drill(drill_id)
    kind = {"none": "none", "letter": "wrong-letter",
            "hafs": "wrong-letter"}.get(
        drill["kind"], "wrong-vowel")
    row = keep(blob, f"{drill['ref']}-{drill['ref']}", kind, drill["how"],
               STATE["errorset"])
    drills.Notes(STATE["errorset"]).save(row["id"], {
        "ops": drill["ops"], "confirmed": True, "drill": drill_id})
    return {"ok": True, "id": row["id"]}


ERRORS = [
    ("none", "nothing wrong -- recited correctly"),
    ("wrong-word", "said a different word"),
    ("skipped-word", "left a word out"),
    ("added-word", "said an extra word"),
    ("wrong-vowel", "wrong harakah"),
    ("wrong-madd", "held a madd too long or too short"),
    ("jumped-ayah", "went to the wrong ayah"),
    ("other", "something else -- see the note"),
]


def keep(blob: bytes, ref: str, error: str, note: str, out_dir: Path) -> dict:
    """Save a recording and what was deliberately wrong with it.

    This is the one thing none of the other tools can produce. Every metric
    in this project so far measures transcription of *correct* recitation --
    the corpus is fifteen professionals making no mistakes -- so nothing
    says whether an error would be caught. A few dozen recordings with known
    planted mistakes is the whole difference between guessing and knowing.

    The audio and the annotation are written together, because an annotation
    whose recording has been lost is worth nothing and the reverse is worse:
    a recording nobody remembers the intention for looks like correct
    recitation.
    """
    import datetime

    out_dir = Path(out_dir)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    name = f"{stamp}.webm"
    (out_dir / "audio" / name).write_bytes(blob)

    row = {"id": stamp, "audio": f"audio/{name}", "ref": ref,
           "error": error, "note": note, "bytes": len(blob)}
    index = out_dir / "index.jsonl"
    with index.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    row["saved_to"] = str(index)
    row["total"] = sum(1 for _ in index.open(encoding="utf-8"))
    return row


def _handler():
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, body):
            self._send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _send(self, code, body: bytes, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            # The page carries its own script, so a cached copy survives a
            # restart and silently runs the old code against the new server.
            # That looked twice like a feature disappearing.
            if "html" in ctype or "json" in ctype:
                self.send_header("Cache-Control",
                                 "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def _try(self, make):
            """A JSON answer, or the reason there is not one."""
            try:
                self._json(make())
            except Exception as exc:
                self._json({"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self):
            url = urlparse(self.path)
            pages = {"/record": drills.RECORD_PAGE,
                     "/annotate": drills.ANNOTATE_PAGE,
                     "/judge": judge.PAGE,
                     "/whole": whole.PAGE}
            if url.path in pages:
                self._send(200, pages[url.path].encode("utf-8"),
                           "text/html; charset=utf-8")
                return
            if url.path == "/api/judge":
                self._try(judge_state)
                return
            if url.path == "/api/drills":
                self._try(lambda: {"drills": drill_list()})
                return
            if url.path == "/api/recordings":
                self._try(lambda: {"recordings": recording_list()})
                return
            if url.path == "/api/audio":
                path = drills.Notes(STATE["errorset"]).audio(
                    (parse_qs(url.query).get("id") or [""])[0])
                if path is None or not path.exists():
                    self._send(404, b"no such recording", "text/plain")
                else:
                    self._send(200, path.read_bytes(), "audio/webm")
                return
            if url.path == "/api/live":
                q = parse_qs(url.query)
                sess = STATE.get("session")
                if sess is None:
                    self._json({"error": "no session"})
                    return
                if (q.get("done") or [""])[0] == "1":
                    sess.finish()
                self._json(sess.state())
                return
            if url.path == "/api/compare":
                sess = STATE.get("session")
                if sess is None:
                    self._json({"error": "no session"})
                    return
                STATE["last_wave"] = sess.audio
                self._json(sess.compare())
                return
            if url.path == "/api/slice":
                import io as _io

                import soundfile as _sf
                q = parse_qs(url.query)
                wave = STATE.get("last_wave")
                if wave is None:
                    self._send(404, b"nothing recorded", "text/plain")
                    return
                start = float((q.get("start") or ["0"])[0])
                end = float((q.get("end") or ["0"])[0])
                lo = max(0, int(start * 16000))
                hi = min(wave.size, int(end * 16000))
                if hi <= lo:
                    self._send(400, b"empty span", "text/plain")
                    return
                buf = _io.BytesIO()
                _sf.write(buf, wave[lo:hi], 16000, format="WAV")
                self._send(200, buf.getvalue(), "audio/wav")
                return
            if url.path == "/api/surahs":
                self._send(200, json.dumps(surah_list(),
                           ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
                return
            if url.path == "/api/text":
                ref = (parse_qs(url.query).get("ref") or [""])[0]
                try:
                    words = _phonemizer().analyse(ref).words
                    # The refs go too. Without them the preview can only
                    # print a run-on line: the ayah number belongs wherever
                    # the next word starts a new ayah, and that is not
                    # recoverable from the joined text.
                    body = {"arabic": " ".join(w.text for w in words),
                            "items": [{"text": w.text, "ref": w.ref}
                                      for w in words],
                            "words": len(words)}
                except Exception as exc:
                    body = {"error": str(exc)}
                self._send(200, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
                return
            if urlparse(self.path).path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            url = urlparse(self.path)
            if url.path in ("/api/judge/listen", "/api/judge/save"):
                q = parse_qs(url.query)
                body = self.rfile.read(
                    int(self.headers.get("Content-Length") or 0))
                if not body:
                    self._json({"error": "no audio"})
                elif url.path.endswith("listen"):
                    with lock:
                        self._try(lambda: listen_judge(body, q["id"][0]))
                else:
                    self._try(lambda: keep_judge(
                        body, q["id"][0], json.loads(q["true"][0]),
                        json.loads(q["heard"][0])))
                return
            if url.path == "/api/whole":
                ref = (parse_qs(url.query).get("ref") or [""])[0]
                body = self.rfile.read(
                    int(self.headers.get("Content-Length") or 0))
                with lock:
                    self._try(lambda: check_whole(body, ref) if body
                              else {"error": "no audio"})
                return
            if url.path == "/api/right":
                query = parse_qs(url.query)
                body = self.rfile.read(
                    int(self.headers.get("Content-Length") or 0))
                self._try(lambda: all_right(
                    body, (query.get("ref") or [""])[0],
                    query.get("flagged") or []) if body
                    else {"error": "no audio"})
                return
            if url.path in ("/api/annotate", "/api/drill",
                            "/api/drill/listen"):
                body = self.rfile.read(
                    int(self.headers.get("Content-Length") or 0))
                if url.path == "/api/drill/listen":
                    which = (parse_qs(url.query).get("id") or [""])[0]
                    with lock:
                        self._try(lambda: listen_drill(body, which))
                elif url.path == "/api/drill":
                    which = (parse_qs(url.query).get("id") or [""])[0]
                    self._try(lambda: keep_drill(body, which) if body
                              else {"error": "no audio"})
                else:
                    def mark():
                        asked = json.loads(body)
                        return annotate(asked["id"], asked["ops"])
                    self._try(mark)
                return
            if url.path == "/api/live/start":
                q = parse_qs(url.query)
                ref = (q.get("ref") or [""])[0]
                try:
                    words = expected_for(ref)
                except Exception as exc:
                    self._json({"error": str(exc)})
                    return
                STATE["session"] = Session(words, STATE["model"],
                                           STATE["vocab"], STATE["extractor"],
                                           STATE["device"])
                self._json({"ok": True, "words": len(words)})
                return
            if url.path == "/api/live/feed":
                sess = STATE.get("session")
                if sess is None:
                    self._json({"error": "no session"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                sess.feed(pcm16_to_float(self.rfile.read(length)))
                if sess.due():
                    # On this thread: the server is threading, so a slow pass
                    # does not block the next chunk arriving, and running it
                    # here means the answer is ready for the next poll.
                    sess.advance()
                self._json(sess.state())
                return
            if url.path == "/api/keep":
                q = parse_qs(url.query)
                one = lambda k: (q.get(k) or [""])[0]
                length = int(self.headers.get("Content-Length") or 0)
                blob = self.rfile.read(length)
                if not blob:
                    self._send(400, b'{"error":"no audio"}', "application/json")
                    return
                with lock:
                    row = keep(blob, one("ref"), one("error"), one("note"),
                               Path(STATE.get("errorset", "out/errorset")))
                self._send(200, json.dumps(row, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
                return
            if url.path not in ("/api/check", "/api/all"):
                self._send(404, b"not found", "text/plain")
                return
            query = parse_qs(url.query)
            ref = (query.get("ref") or [""])[0]
            head = (query.get("head") or ["main"])[0]
            length = int(self.headers.get("Content-Length") or 0)
            blob = self.rfile.read(length)
            if not blob:
                self._send(400, b'{"error":"no audio"}', "application/json")
                return

            # One at a time: a second request mid-forward would share the
            # model and the GPU, and the answer is wanted in seconds anyway.
            with lock:
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "clip.webm"
                    path.write_bytes(blob)
                    try:
                        result = (check_all(path, ref, query.get("said") or [])
                                  if url.path == "/api/all"
                                  else check_beginner(path, ref)
                                  if query.get("beginner") and ref
                                  else check(path, ref, head))
                    except Exception as exc:
                        result = {"error": f"{type(exc).__name__}: {exc}"}
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

    return Handler


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Warsh check</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Amiri+Quran&family=Amiri&display=swap">
<style>
 :root { color-scheme: light dark; --line: rgba(128,128,128,.3);
         --dim: rgba(128,128,128,.95); --bad: #dc2626; --ok: #16a34a;
         --warn: #d97706; }
 * { box-sizing: border-box; }
 body { font: 15px/1.6 system-ui, sans-serif; margin: 0 auto; max-width: 54rem;
        padding: 1.5rem 1rem 5rem; }
 h1 { font-size: 1.2rem; margin: 0 0 .2rem; }
 .lede { color: var(--dim); margin: 0 0 1.2rem; font-size: .9rem; }
 .bar { display: flex; gap: .5rem; align-items: center; flex-wrap: wrap;
        padding: .8rem; border: 1px solid var(--line); border-radius: 10px; }
 input, button, select { font: inherit; padding: .4rem .7rem; border-radius: 7px;
        border: 1px solid var(--line); background: transparent; color: inherit; }
 button { cursor: pointer; }
 button.go { background: #2563eb; border-color: #2563eb; color: #fff; }
 button.rec { background: var(--bad); border-color: var(--bad); color: #fff; }
 #ref { width: 11rem; font-family: ui-monospace, monospace; }
 .hint { color: var(--dim); font-size: .8rem; }
 .card { border: 1px solid var(--line); border-radius: 10px; padding: 1rem;
         margin-top: 1rem; }
 .ar { font-size: 1.6rem; line-height: 2.2; }
 /* The page of a mushaf, as closely as a browser gets: the reciter is
    reading, and a word they cannot find on the page is a word they cannot
    fix. Highlighting sits on the text itself rather than in a table beside
    it, so the error is where the eye already is. */
 .mushaf { direction: rtl; text-align: right; padding: 1rem .9rem;
           border-radius: .75rem; border: 1px solid var(--line);
           font-family: 'Amiri Quran', 'Amiri', 'Noto Naskh Arabic',
                        'Scheherazade New', serif;
           font-size: clamp(22px, 6.5vw, 34px); line-height: 2.6;
           word-spacing: .08em; }
 .mushaf .w { padding: 0 .1em; border-radius: .25em; white-space: nowrap;
              cursor: default; }
 .mushaf .w.wrong { background: #fcebeb; color: #a32d2d; cursor: pointer; }
 .mushaf .w.unread { opacity: .4; }
 .w.minor { background: #faeeda; color: #854f0b; cursor: pointer; }
 /* The badge carries the number of the card below, so a flagged word in the
    middle of a page can be looked up without hunting. */
 .mushaf .num { font-family: system-ui, sans-serif; font-size: .4em;
                font-weight: 700; vertical-align: super; color: #fff;
                background: #a32d2d; border-radius: 9px; padding: 0 .45em;
                margin: 0 .1em; }
 .mushaf .num.minor { background: #854f0b; }
 .mushaf .tag { font-family: system-ui, sans-serif; font-size: .36em;
                vertical-align: super; color: #5f5e5a; background: #f1efe8;
                border-radius: 8px; padding: .1em .45em; margin: 0 .14em;
                white-space: nowrap; }
 /* The ayah number, in the circle the mushaf puts it in. */
 .mushaf .ayah { color: #0f6e56; padding: 0 .15em; }
 .mushaf .surah { display: block; height: .5em; }
 /* The same badge in the table below, where it is read at body size
    rather than superscripted over Arabic. */
 table .num { font-family: system-ui, sans-serif; font-size: .7rem;
              font-weight: 700; color: #fff; background: #a32d2d;
              border-radius: 9px; padding: .05rem .4rem; }
 table .num.minor { background: #854f0b; }
 .legend { font-size: .75rem; color: var(--dim); margin: .5rem .1rem 0;
           display: flex; flex-wrap: wrap; gap: .5rem .9rem; }
 .legend i { font-style: normal; padding: 0 .3em; border-radius: .25em; }
 @media (prefers-color-scheme: dark) {
   .mushaf .w.wrong { background: #4a1d1d; color: #ffb4b4; }
   .mushaf .w.minor { background: #4a3410; color: #ffd79a; }
   .mushaf .tag { background: #2a2a2a; color: #b5b5b5; }
   .mushaf .ayah { color: #4cc8a4; }
 }
 .row { display: flex; gap: .7rem; margin: .45rem 0; align-items: baseline; }
 .row b { flex: 0 0 4.5rem; font-size: .72rem; text-transform: uppercase;
          letter-spacing: .06em; color: var(--dim); font-weight: 600; }
 .ph { font-family: ui-monospace, monospace; font-size: .86rem;
       word-break: break-word; flex: 1; }
 .w { padding: 0 .15rem; border-radius: .25rem; }
 /* Every tinted surface sets its own text colour. The page follows the
    system theme, so a hardcoded pale background with inherited text is
    white on cream as soon as the theme is dark -- which is how the
    comparison table became unreadable. */
 .w.wrong { background: #fecdd3; color: #881337;
            box-shadow: 0 0 0 2px #fecdd3; cursor: pointer; }
 .w.minor { background: #fef3c7; color: #78350f;
            box-shadow: 0 0 0 2px #fef3c7; cursor: pointer; }
 .w.waiting { color: #a8a29e; }
 tr.differs { background: rgba(217,119,6,.14); }
 tr.differs .ph, tr.differs .hint { color: inherit; opacity: .9; }
 th { text-align: left; font-size: .78rem; color: #78716c; padding: .3rem .4rem; }
 .pl { font-style: normal; font-size: .6rem; opacity: .55; margin: 0 .15rem; }
 .rev { font-style: normal; font-size: .7rem; color: #0369a1; margin: 0 .15rem; }
 .summary { font-size: 1.05rem; font-weight: 600; padding: .6rem .8rem;
            border-radius: .4rem; margin: 0 0 .6rem; }
 .summary.clean { background: #dcfce7; color: #14532d; }
 .summary.flagged { background: #ffe4e6; color: #881337; }
 .ph { font-family: ui-monospace, monospace; font-size: .82rem; }
 .ar2 { font-size: 1.2rem; padding: .25rem .5rem; }
 .tag { font-size: .75rem; padding: .1rem .4rem; border-radius: .25rem;
        text-align: center; }
 .tag.wrong { background: #fecdd3; color: #881337; }
 .tag.minor { background: #fef3c7; color: #78350f; }
 td { border-bottom: 1px solid #f5f5f4; padding: .3rem .4rem;
      vertical-align: middle; }
 details { margin: .4rem 0 0; }
 summary { cursor: pointer; color: #57534e; font-size: .85rem; }
 .verdicts { display: grid; grid-template-columns: 1fr 1fr; gap: .8rem;
             margin-top: 1rem; }
 @media (max-width: 40rem) { .verdicts { grid-template-columns: 1fr; } }
 .v { border: 1px solid var(--line); border-radius: 9px; padding: .7rem .8rem; }
 .v h3 { margin: 0 0 .1rem; font-size: .8rem; text-transform: uppercase;
         letter-spacing: .06em; color: var(--dim); }
 .score { font-size: 1.5rem; font-variant-numeric: tabular-nums; }
 .v.clean { border-color: var(--ok); }
 .v.clean .score { color: var(--ok); }
 .v.flagged { border-color: var(--warn); }
 .v.flagged .score { color: var(--warn); }
 ul { margin: .5rem 0 0; padding-left: 1.1rem; font-size: .84rem; }
 li { margin: .2rem 0; }
 .note { margin-top: .9rem; padding: .6rem .8rem; border-radius: 8px;
         background: rgba(22,163,74,.12); font-size: .88rem; }
 .err { color: var(--bad); }
 audio { width: 100%; margin-top: .6rem; height: 34px; }
</style></head><body>
<h1>Warsh check</h1>
<p class="hint"><a href="/annotate">mark my recordings</a> &middot;
 <a href="/record">read mistakes</a>
 &middot; <a href="/judge">true or false</a></p>
<p class="lede">Recite, and see what the model heard. Two verdicts: every rule,
and letters only. A flag that survives the tolerant reading is worth your
attention &mdash; one that does not is the model holding you to a professional
reciter's tajweed.</p>

<div class="bar">
  <select id="surah" style="max-width:15rem"></select>
  <label class="hint">ayah</label>
  <input id="from" type="number" min="1" value="1" style="width:4.5rem">
  <label class="hint">to</label>
  <input id="to" type="number" min="1" value="4" style="width:4.5rem">
  <input id="ref" style="width:9rem" title="the span, editable">
  <button id="rec" class="rec">● record</button>
  <input type="file" id="file" accept="audio/*" style="max-width:13rem">
  <label title="only harakat, shadda, hamza and Hafs readings; not makhraj or tajweed">
    <input type="checkbox" id="beginner" checked> beginner</label>
  <button id="go" class="go">check</button>
  <button id="all" title="read this recording with every checkpoint">all models</button>
  <button id="live">live</button>
  <span class="hint" id="status">ready</span>
</div>

<div class="bar" style="margin-top:.7rem">
  <span class="hint">keep for the error set:</span>
  <select id="err"></select>
  <input id="note" placeholder="which word, what you did" style="flex:1;min-width:10rem">
  <button id="keep">save</button>
  <span class="hint" id="kept"></span>
</div>
<div class="card"><label class="hint" for="saved">my saved recordings:</label>
  <select id="saved" style="max-width:100%"><option value="">choose one</option></select>
  <div id="said"></div></div>
<div id="out"></div>

<script>
const $ = (i) => document.getElementById(i);
let media = null, chunks = [], blob = null, surahs = [];

async function loadSurahs() {
  surahs = await (await fetch('/api/surahs')).json();
  $('surah').innerHTML = surahs.map((s) =>
    `<option value="${s.n}">${s.n}. ${s.opening}</option>`).join('');
  $('surah').value = 112;
  syncRef();
}
function syncRef() {
  const s = surahs.find((x) => x.n === +$('surah').value);
  if (!s) return;
  $('from').max = $('to').max = s.verses;
  if (+$('from').value > s.verses) $('from').value = 1;
  if (+$('to').value > s.verses) $('to').value = s.verses;
  if (+$('to').value < +$('from').value) $('to').value = $('from').value;
  $('ref').value = `${s.n}:${$('from').value}-${s.n}:${$('to').value}`;
  preview();
}
async function preview() {
  const r = await (await fetch('/api/text?ref=' +
    encodeURIComponent($('ref').value))).json();
  if (r.error) { $('out').innerHTML = `<p class="err">${r.error}</p>`; return; }
  // The same renderer as the result, with every word unflagged: the page
  // you are about to recite should look like the page you just recited,
  // ayah numbers included, or the markers appear only after a check and
  // look like part of the verdict.
  const page = mushafHTML((r.items || []).map(
    (w) => ({ text: w.text, ref: w.ref, verdict: 'ok', detail: '', heard: '' })));
  $('out').innerHTML = `<div class="card">
    <div class="hint">what you are about to recite &mdash; ${r.words} words</div>
    <div class="mushaf" lang="ar">${page.html}</div></div>`;
}
for (const id of ['surah', 'from', 'to']) $(id).onchange = syncRef;
$('ref').onchange = preview;
// ---- recordings already kept, with what was really said in them -------
let saved = [], known = [];
async function loadSaved() {
  saved = (await (await fetch('/api/recordings')).json()).recordings || [];
  $('saved').innerHTML = '<option value="">choose one</option>' + saved.map((r) =>
    `<option value="${esc(r.id)}">${esc(r.ref.split('-')[0])} \u2014 ${
      r.ops.length ? `${r.ops.length} mistake${r.ops.length > 1 ? 's' : ''}`
      : r.confirmed ? 'read correctly' : 'not marked'}</option>`).join('');
}
function forget() { known = []; $('said').innerHTML = ''; $('saved').value = ''; }
async function openSaved(id) {
  const r = saved.find((x) => x.id === id);
  if (!r) return;
  $('saved').value = id;
  const [a, b] = r.ref.split('-'), [s, v] = a.split(':');
  $('surah').value = s; $('from').value = v;
  $('to').value = (b || a).split(':')[1]; syncRef();
  blob = await (await fetch('/api/audio?id=' + encodeURIComponent(id))).blob();
  known = r.ops;
  $('said').innerHTML = `<audio controls src="/api/audio?id=${
    encodeURIComponent(id)}" style="margin-top:.6rem;max-width:100%"></audio>` + (known.length
    ? known.map((o) => `<div>you said <b class="ph">${esc(o.to) || 'nothing'}</b>
        instead of <b class="ph">${esc(o.from)}</b> in <span class="ar2" dir="rtl">${
        esc(r.words.find((w) => w.ref === o.ref).text)}</span></div>`).join('')
    : `<div class="hint">${r.confirmed ? 'marked as read correctly'
      : 'nothing marked yet'}</div>`);
  await $('all').onclick();
}
$('saved').onchange = (e) => openSaved(e.target.value);
Promise.all([loadSurahs(), loadSaved()]).then(() => {
  const id = new URLSearchParams(location.search).get('rec');
  if (id) openSaved(id);
});

$('rec').onclick = async () => {
  if (media && media.state === 'recording') {
    media.stop(); $('rec').textContent = '● record'; $('status').textContent = 'stopped';
    return;
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  media = new MediaRecorder(stream); chunks = [];
  media.ondataavailable = (e) => chunks.push(e.data);
  media.onstop = () => {
    blob = new Blob(chunks, { type: media.mimeType }); forget();
    stream.getTracks().forEach((t) => t.stop());
    $('status').textContent = `recorded ${(blob.size/1024).toFixed(0)} KB`;
  };
  media.start(); $('rec').textContent = '■ stop'; $('status').textContent = 'recording…';
};

$('file').onchange = (e) => { forget(); blob = e.target.files[0]; $('status').textContent = blob.name; };

const ERRORS = __ERRORS__;
$('err').innerHTML = ERRORS.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
$('keep').onclick = async () => {
  if (!blob) { $('kept').textContent = 'record something first'; return; }
  const p = new URLSearchParams({ ref: $('ref').value.trim(),
    error: $('err').value, note: $('note').value });
  const r = await (await fetch('/api/keep?' + p, { method: 'POST', body: blob })).json();
  $('kept').textContent = r.error ? r.error : `saved — ${r.total} in the set`;
  $('note').value = '';
};

$('go').onclick = async () => {
  if (!blob) { $('status').textContent = 'record or choose a file first'; return; }
  $('status').textContent = 'checking…'; $('go').disabled = true;
  try {
    const r = await fetch('/api/check?ref=' + encodeURIComponent($('ref').value.trim())
                          + ($('beginner').checked ? '&beginner=1' : ''),
                          { method: 'POST', body: blob });
    draw(await r.json());
    $('status').textContent = 'done';
  } catch (e) {
    $('out').innerHTML = `<p class="err">${e}</p>`;
    $('status').textContent = 'failed';
  }
  $('go').disabled = false;
};

$('beginner').onchange = () => { if (blob && !$('go').disabled) $('go').click(); };

async function allRight() {
  const flagged = shown.filter((w) => w.verdict === 'wrong');
  $('right').disabled = true;
  try {
    const r = await (await fetch('/api/right?ref='
      + encodeURIComponent($('ref').value.trim())
      + flagged.map((w) => '&flagged=' + encodeURIComponent(
        `${w.ref} ${w.detail}`)).join(''), { method: 'POST', body: blob })).json();
    if (r.error) throw new Error(r.error);
    $('right').textContent = 'saved'; loadSaved();
  } catch (e) { $('right').textContent = String(e); $('right').disabled = false; }
}
let shown = [];

// ---- every checkpoint on one recording --------------------------------
$('all').onclick = async () => {
  if (!blob) { $('status').textContent = 'record or choose a file first'; return; }
  $('status').textContent = 'running every model…'; $('all').disabled = true;
  try {
    const r = await fetch('/api/all?ref=' + encodeURIComponent($('ref').value.trim())
                          + known.map((o) => '&said=' + encodeURIComponent(o.ref)).join(''),
                          { method: 'POST', body: blob });
    drawAll(await r.json());
    $('status').textContent = 'done';
  } catch (e) {
    $('out').innerHTML = `<p class="err">${esc(e)}</p>`;
    $('status').textContent = 'failed';
  }
  $('all').disabled = false;
};

function cellHTML(c, mistake) {
  if (mistake && c) {
    const hit = c.verdict !== 'ok';
    return `<td><b style="color:var(${hit ? '--ok' : '--bad'})">${
      hit ? '\u2713 caught it' : '\u2717 missed it'}</b>
      <div class="ph">${esc(c.heard) || '(nothing)'}</div></td>`;
  }
  if (!c || c.verdict === 'ok') return '<td class="hint">&#10003;</td>';
  return `<td><div class="tag ${c.verdict}">${esc(c.detail)}</div>
    <div class="ph">${esc(c.heard) || '(nothing)'}</div></td>`;
}

function drawAll(d) {
  if (d.error) { $('out').innerHTML = `<p class="err">${esc(d.error)}</p>`; return; }
  const wrong = new Set(known.map((o) => o.ref));
  const rows = d.rows.filter((r) => wrong.has(r.ref)
    || r.cells.some((c) => c && c.verdict !== 'ok'));
  let html = `<div class="card"><div style="overflow-x:auto"><table>
    <tr><th></th>${d.models.map((m) => `<th>${esc(m.name)}<br>
      <span class="hint">${m.main_flags} flagged</span>
      </th>`).join('')}</tr>`;
  for (const r of rows) {
    html += `<tr><td class="ar2" dir="rtl" title="${esc(r.ref)}">${esc(r.text)}</td>${
      r.cells.map((c) => cellHTML(c, wrong.has(r.ref))).join('')}</tr>`;
  }
  html += `</table></div><div class="hint">${d.total - rows.length} of ${
    d.total} other words were flagged by no model.</div>`;
  html += '<details><summary>phonemes</summary>' + d.models.map((m) =>
    `<div class="row"><b>${esc(m.name)}</b><span class="ph">${esc(m.heard)}</span></div>`
    ).join('') + '</details>';
  $('out').innerHTML = html + '</div>';
}

// ---- live mode -------------------------------------------------------
// Raw PCM, not MediaRecorder: a WebM chunk after the first has no header and
// no decoder will take it on its own.
let ctx = null, node = null, stream = null, liveOn = false, pending = [];

async function liveStart() {
  const r = await (await fetch('/api/live/start?ref=' +
    encodeURIComponent($('ref').value), { method: 'POST' })).json();
  if (r.error) { $('out').innerHTML = `<p class="err">${r.error}</p>`; return; }

  stream = await navigator.mediaDevices.getUserMedia({ audio: {
    channelCount: 1, echoCancellation: false, noiseSuppression: false } });
  ctx = new AudioContext({ sampleRate: 16000 });
  const src = ctx.createMediaStreamSource(stream);
  node = ctx.createScriptProcessor(4096, 1, 1);
  node.onaudioprocess = (e) => {
    if (!liveOn) return;
    const f = e.inputBuffer.getChannelData(0);
    const pcm = new Int16Array(f.length);
    for (let i = 0; i < f.length; i++) {
      pcm[i] = Math.max(-1, Math.min(1, f[i])) * 32767;
    }
    pending.push(pcm);
  };
  src.connect(node); node.connect(ctx.destination);
  liveOn = true;
  $('live').textContent = 'stop';
  $('status').textContent = 'listening';
  pump();
}

async function pump() {
  while (liveOn) {
    if (pending.length) {
      const total = pending.reduce((n, c) => n + c.length, 0);
      const buf = new Int16Array(total);
      let at = 0;
      for (const c of pending) { buf.set(c, at); at += c.length; }
      pending = [];
      try {
        const st = await (await fetch('/api/live/feed',
          { method: 'POST', body: buf.buffer })).json();
        drawLive(st);
      } catch (e) { /* a slow pass; the next chunk carries on */ }
    }
    await new Promise((r) => setTimeout(r, 400));
  }
}

async function liveStop() {
  liveOn = false;
  $('live').textContent = 'live';
  $('status').textContent = 'finishing';
  if (node) { node.disconnect(); node = null; }
  if (ctx) { await ctx.close(); ctx = null; }
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  const st = await (await fetch('/api/live?done=1')).json();
  drawLive(st);
  $('status').textContent = 'comparing with one pass...';
  const cmp = await (await fetch('/api/compare')).json();
  drawCompare(cmp);
  $('status').textContent = 'done';
}

function drawCompare(c) {
  if (!c || c.error) return;
  const n = c.total - c.agree;
  let html = `<div class="card">
    <div class="summary ${n ? 'flagged' : 'clean'}">
      Live and one-pass agree on ${c.agree} of ${c.total} words${
        n ? ` &mdash; ${n} differ, and those are the cost of not waiting`
          : ''}.</div>
    <div class="hint">Same recording, same model. The only difference is how
      much of it was in view when each word was judged. The one-pass column is
      the one to trust.</div>
    <table><tr><th></th><th>live</th><th>one pass</th><th></th></tr>`;
  for (const r of c.rows) {
    html += `<tr class="${r.same ? '' : 'differs'}">
      <td class="ar2" dir="rtl">${r.text}</td>
      <td class="tag ${r.live || ''}">${r.live || '&mdash;'}${
        r.revised_from ? ` <span class="hint">(was ${r.revised_from})</span>` : ''}</td>
      <td class="tag ${r.full || ''}">${r.full || '&mdash;'}</td>
      <td>${r.start !== undefined && r.start !== null
        ? `<button onclick="play(${r.start},${r.end})">play</button>` : ''}</td>
    </tr>`;
    if (!r.same) {
      html += `<tr class="differs"><td></td><td colspan="3" class="ph">
        live heard <b>${r.live_heard || '(nothing)'}</b><br>
        one pass heard <b>${r.full_heard || '(nothing)'}</b></td></tr>`;
    }
  }
  html += '</table></div>';
  $('out').innerHTML += html;
}

function drawLive(st) {
  if (!st || st.error) return;
  const cls = st.wrong ? 'flagged' : 'clean';
  let html = `<div class="card">
    <div class="summary ${cls}">${st.settled} of ${st.total} words &middot;
      ${st.wrong} wrong &middot; ${st.minor} minor${
        st.revised ? ` &middot; ${st.revised} corrected as more was heard` : ''
      }</div>
    <div class="ar" dir="rtl" lang="ar">${st.words.map((w) =>
      w.state === 'waiting'
        ? `<span class="w waiting">${w.text}</span>`
        : wordHTML(w)).join(' ')}</div>
    <div class="hint">${st.seconds}s heard &middot; ${st.passes} passes
      &middot; last pass ${st.lag}s. Grey words are not yet reached.</div>
    </div>`;
  $('out').innerHTML = html;
}

$('live').onclick = () => (liveOn ? liveStop() : liveStart());

function play(start, end) {
  const a = new Audio(`/api/slice?start=${start}&end=${end}`);
  a.play();
}

const AR_DIGITS = ['\u0660','\u0661','\u0662','\u0663','\u0664',
                   '\u0665','\u0666','\u0667','\u0668','\u0669'];

function arabicNum(n) {
  return String(n).split('').map((d) => AR_DIGITS[+d] || d).join('');
}

function esc(t) {
  return String(t == null ? '' : t)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// The ayah as the reciter sees it, with the flags on the words themselves.
// judge_words gives a flat list; the mushaf needs it grouped, so the ayah
// number goes in wherever the next word belongs to a different ayah.
function mushafHTML(judged) {
  const parts = [];
  const fixes = [];

  judged.forEach((w, i) => {
    const at = String(w.ref || '::').split(':');
    const sura = at[0], ayah = at[1];
    const next = judged[i + 1];
    const to = next ? String(next.ref || '::').split(':') : null;

    if (i > 0) {
      const was = String(judged[i - 1].ref || '::').split(':')[0];
      if (was !== sura) parts.push('<span class="surah"></span>');
    }

    let badge = '';
    if (w.verdict !== 'ok' && w.verdict !== 'unread') {
      fixes.push(w);
      badge = `<span class="num ${w.verdict}">${fixes.length}</span>`;
    }

    const can = (w.start !== undefined);
    const tip = [w.ref, w.detail].filter(Boolean).join(' \u2014 ');
    parts.push(`<span class="w ${w.verdict === 'ok' ? '' : w.verdict}"`
      + ` title="${esc(tip)}"`
      + (can ? ` onclick="play(${w.start},${w.end})"` : '')
      + `>${esc(w.text)}</span>${badge}`);

    // A stop the reciter took correctly is worth showing and worth not
    // counting: pausing for breath is permitted anywhere, and the only
    // thing wrong with a stop is keeping the ending sounded, which comes
    // through as a flag on the word instead.
    if (w.verdict === 'ok' && /\|\s*$/.test(w.heard || '')) {
      parts.push('<span class="tag" title="you stopped here'
        + ' \u2014 correct, the ending was dropped">\u0648\u0642\u0641</span>');
    }

    if (!to || to[1] !== ayah || to[0] !== sura) {
      parts.push(`<span class="ayah">\u06DD${arabicNum(ayah)}</span>`);
    }
    parts.push(' ');
  });

  return { html: parts.join(''), fixes: fixes };
}

function wordHTML(w, i) {
  const cls = w.verdict === 'ok' ? '' : w.verdict;
  const can = (w.start !== undefined);
  const tip = (w.detail ? ` &mdash; ${w.detail}` : '')
    + (w.revised_from ? ` (was ${w.revised_from})` : '');
  return `<span class="w ${cls}" title="${w.ref || ''}${tip}"
    ${can ? `onclick="play(${w.start},${w.end})"` : ''}
    >${w.text}${w.revised_from ? '<i class="rev">&#8635;</i>' : ''}${
      can && w.verdict !== 'ok' ? '<i class="pl">&#9654;</i>' : ''}</span>`;
}

function draw(d) {
  if (d.error) { $('out').innerHTML = `<p class="err">${d.error}</p>`; return; }
  let html = '<div class="card">';

  if (d.judged) {
    const s = d.summary;
    const clean = s.wrong === 0;
    html += `<div class="summary ${clean ? 'clean' : 'flagged'}">${s.line}</div>`;
    const page = mushafHTML(d.judged);
    shown = d.judged;
    if (d.beginner) html += `<div class="row"><button id="right" onclick="allRight()">${
      s.wrong ? 'I read it all right: save these wrong flags'
              : 'save this reading as correct'}</button></div>`;
    html += `<div class="mushaf" lang="ar">${page.html}</div>`;
    html += `<div class="legend">
      <span><i style="background:#fcebeb;color:#a32d2d">&#1603;&#1604;&#1605;&#1577;</i> wrong word, letter or vowel</span>
      ${d.beginner ? '' : `<span><i style="background:#faeeda;color:#854f0b">&#1603;&#1604;&#1605;&#1577;</i> check this: ɛ:, madd, tanween or the ending</span>`}
      <span><i style="background:#f1efe8;color:#5f5e5a">&#1608;&#1602;&#1601;</i> you stopped here &mdash; fine, not counted</span>
      <span>numbers point to the details below</span>
      </div>`;
    html += `<div class="hint">
      ${d.beginner ? 'Beginner: harakat, shadda, hamza and Hafs readings only.'
        : `${s.wrong} word(s) differ &middot; ${s.madd} to check (ɛ:, madd, tanween)
      &middot; ${s.words - s.wrong - s.madd} exact.`}
      Click any marked word to hear what you said there.</div>`;
    if (page.fixes.length) {
      html += '<details open><summary>what differed, word by word</summary><table>';
      page.fixes.forEach((w, n) => {
        html += `<tr><td><span class="num ${w.verdict}">${n + 1}</span></td>
          <td class="ar2" dir="rtl">${esc(w.text)}</td>
          <td class="tag ${w.verdict}">${w.verdict}</td>
          <td class="hint">${esc(w.detail)}</td>
          <td class="ph">expected <b>${esc(w.expected)}</b><br>heard <b>${
            esc(w.heard) || '(nothing)'}</b></td>
          <td>${w.start !== undefined
            ? `<button onclick="play(${w.start},${w.end})">play</button>` : ''}</td>
        </tr>`;
      });
      html += '</table></details>';
    }
  } else if (d.arabic) {
    html += `<div class="mushaf" lang="ar">${esc(d.arabic)}</div>`;
  }

  html += `<details><summary>phonemes</summary>
    <div class="row"><b>heard</b><span class="ph">${d.heard || '(nothing)'}</span></div>
    ${d.expected ? `<div class="row"><b>expected</b><span class="ph">${d.expected}</span></div>` : ''}
    ${d.strict ? `<div class="hint">strict ${d.strict.match.toFixed(3)}
      &middot; letters only ${d.tolerant.match.toFixed(3)}</div>` : ''}
    </details>`;
  html += `<div class="hint">${d.seconds}s</div>`;
  $('out').innerHTML = html + '</div>';
}
</script></body></html>
"""


PAGE = PAGE.replace("__ERRORS__", json.dumps(ERRORS))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Haitam03/warsh-ctc-v1")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument("--device", default=None)
    parser.add_argument("--compare", nargs="*", default=[], metavar="MODEL",
                        help="more checkpoints, for the 'all models' button")
    parser.add_argument("--errorset", default="out/errorset",
                        help="where kept recordings and their annotations go")
    parser.add_argument("--small", nargs="*", default=[], metavar="FOLDER",
                        help="phone models, for the true or false page")
    parser.add_argument("--judged", default="out/judged",
                        help="where the true or false page keeps its takes")
    args = parser.parse_args(argv)

    import torch

    print(f"loading {args.model} ...", flush=True)
    model, vocab, extractor = load_model(args.model)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and args.compare:
        model.half()                 # room for a second model beside it
    model.to(device)
    STATE["readers"] = [Reader(args.model, (model, vocab, extractor))] + [
        Reader(source) for source in args.compare]
    STATE.update(model=model, vocab=vocab, extractor=extractor, device=device,
                 errorset=args.errorset, judged=args.judged,
                 small=[judge.Small(f) for f in args.small])
    print(f"{len(vocab)} symbols, device {device}")
    print("")
    print(f"  http://127.0.0.1:{args.port}")
    print("")
    print("Nothing leaves this machine. Ctrl-C to stop.")

    print(f"error set: {args.errorset}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), _handler())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
