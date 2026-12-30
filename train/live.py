"""Recite, and the small model writes it down as it is said.

The student was made to be heard live: it keeps what it needs of the past and
is given each third of a second once. So nothing is read twice here, as
``ui.py`` has to with the teacher, and what appears is what the phone would
show.

    python train/live.py --model out/models/student-zip-full-latest

The last recitation is kept in memory until the next one, to be listened to
at ``/api/last.wav``. Nothing is written down and nothing leaves this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stream import pcm16_to_float  # noqa: E402
from again import last_reading  # noqa: E402
from verdict import judge_words  # noqa: E402

RATE, FRAME = 16000, 640
KEEP, LONG = 90, 240
"""Past ``LONG`` sounds the words long settled are let go, all but ``KEEP``
sounds to go back to, so that a long surah costs no more than a short one."""

SURE = 4.0
"""How much likelier, in nats, what was heard must be than what was expected
before the word is called wrong. The likeliest sound of each frame is often
only just the likeliest, and most correct words that came out wrong did so by
less than this. Set on recordings of a reciter who said which words he had got
wrong: of 249 correct words 12% were still flagged against 28% without it,
and of 55 with a mistake 49 were still caught against 50."""

EXTRA = 4
"""Sounds beyond a word's own from which they are taken for something else
said beside it, a basmala or a phrase begun again, and not for the word."""


KEPT = 0.0
"""Nats by which a word stopped on must fit better with its last vowel said.
Of one reader's stops made properly the nearest had -5.4, those on a bounced
letter -7.8; of three with the vowel kept the least had 0.3."""


def endings_kept(off: Sequence[str], said: Sequence[str]) -> List[List[str]]:
    """The ways of stopping on a word without giving up its ending: ``off`` is
    the word as it should be when stopped on, ``said`` as it is read on."""
    off, said = ([t for t in f if t not in "|Q"] for f in (off, said))
    if not off or not said or off == said:
        return []
    out = []
    if len(said) > len(off) and said[-1] in {"a", "i", "u", "i:", "u:"}:
        out = [said] + ([said + ["n"]] if said[-1] in {"a", "i", "u"} else [])
    elif len(said) > len(off):                 # its tanween
        out = [said, said[:-1]] if said[-2] in {"i", "u"} else [said]
    elif off[-1] == "a:" and said[-1] == "a":  # one that has gone into the next
        out = [said + ["n"]]
    elif off[-1] == "a:" and said[-2:-1] == ["a"] and said[-1] in {"n", "m"}:
        out = [said]
    return out


def ctc_score(probs: np.ndarray, ids: Sequence[int]) -> float:
    """How likely these frames are to say these sounds, over every timing."""
    states = 2 * len(ids) + 1
    label = np.zeros(states, int)
    label[1::2] = ids
    hop = np.zeros(states, bool)
    hop[3::2] = label[3::2] != label[1:-2:2]
    score = np.full(states, -np.inf)
    score[0] = 0.0
    for t, frame in enumerate(probs):
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.where(hop, np.concatenate([[-np.inf] * 2, score[:-2]]),
                       -np.inf)
        score = np.logaddexp(np.logaddexp(score, one), two) + frame[label]
    return float(np.logaddexp(score[-1], score[-2]) if states > 1
                 else score[-1])


def own_part(heard: Sequence[str], expected: Sequence[str]) -> tuple:
    """``(from, to)``: the part of ``heard`` that is the word itself."""
    n, m = len(heard), len(expected)
    if n < m + EXTRA:
        return 0, n
    cost = np.zeros((m + 1, n + 1), int)       # free to begin anywhere
    cost[:, 0] = np.arange(m + 1)
    came = np.tile(np.arange(n + 1), (m + 1, 1))
    for a in range(1, m + 1):
        came[a, 0] = 0
        for b in range(1, n + 1):
            cost[a, b], came[a, b] = min(
                (cost[a - 1, b - 1] + (expected[a - 1] != heard[b - 1]),
                 came[a - 1, b - 1]),
                (cost[a - 1, b] + 1, came[a - 1, b]),
                (cost[a, b - 1] + 1, came[a, b - 1]))
    end = n - int(np.argmin(cost[m][::-1]))    # the latest, if said twice
    return int(came[m, end]), end


class Merged:
    """A model of one head, heard in a beginner's sounds: what they take
    together is added up. ``begin`` as a model has it."""

    def __init__(self, model, merge: np.ndarray) -> None:
        import torch

        self.model, self.merge = model, torch.from_numpy(merge).float()

    def begin(self, simple: bool = True) -> "Merged":
        it = object.__new__(Merged)
        it.ear, it.merge = self.model.begin(), self.merge
        return it

    @property
    def needs(self) -> int:
        return self.ear.needs

    def _together(self, logits):
        return (logits.softmax(-1).cpu() @ self.merge + 1e-9).log()

    def hear(self, wave):
        return self._together(self.ear.hear(wave))

    def end(self):
        return self._together(self.ear.end())


class Afterwards:
    """The large model, which has to hear a recitation whole: it keeps the
    sound, and answers when it is over. ``begin`` as a streaming model has it.
    """

    needs = FRAME                    # and an answer as often as the small one

    def __init__(self, folder: Path, merge: np.ndarray) -> None:
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForCTC

        self.where = "cuda" if torch.cuda.is_available() else "cpu"
        self.ears = AutoFeatureExtractor.from_pretrained(folder)
        model = AutoModelForCTC.from_pretrained(folder).eval()
        self.model = (model.half() if self.where == "cuda" else model).to(
            self.where)
        self.merge = torch.from_numpy(merge).float()

    def begin(self, simple: bool = True) -> "Afterwards":
        it = object.__new__(Afterwards)
        it.__dict__.update(self.__dict__, kept=[])
        return it

    def _run(self, wave):
        import torch

        x = {k: v.to(self.where, self.model.dtype if v.is_floating_point()
                     else None) for k, v in self.ears(
            [wave], sampling_rate=RATE, return_tensors="pt").items()}
        with torch.no_grad():
            return self.model(**x).logits[0].float().softmax(-1).cpu()

    def hear(self, wave):
        self.kept.append(wave.numpy())
        return self.merge.new_zeros((0, self.merge.shape[1]))

    def end(self):
        import torch
        from beginner import read_long

        wave = np.concatenate(self.kept or [np.zeros(0, "f4")])
        if len(wave) < RATE // 2:
            return self.merge.new_zeros((0, self.merge.shape[1]))
        probs = read_long(self._run, wave, window=12.0, overlap=4.0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (probs @ self.merge + 1e-9).log()


class Recitation:
    """Sound in, words with their verdicts out."""

    def __init__(self, model, tokens: Sequence[str],
                 words: Sequence[Dict[str, object]] = (),
                 sure: float = SURE, whole: bool = False,
                 line: Optional[float] = None, simple: bool = False) -> None:
        """``whole``: judge each word whole (whole.py), not by its letters.
        Every word then has its ``doubt``, for the page to draw a line on;
        ``line`` is the one by which the passage is taken to have begun.
        ``simple``: by the beginner's sounds, which ``tokens`` and ``words``
        are then in (simple.py)."""
        self.ear = model.begin(simple=True) if simple else model.begin()
        self.simple = simple
        self.tokens, self.words = tokens, list(words)
        self.sure = sure
        self.other = None
        if whole:
            from whole import LINES, confusions

            self.other = confusions(tokens)
            self.line = LINES["live"][1] if line is None else line
        self.scored: Dict[tuple, dict] = {}
        self.ids = {t: i + 1 for i, t in enumerate(tokens)}
        self.probs: List[np.ndarray] = []  # log, a row for each frame
        self.at: List[int] = []            # the frame of each sound
        self.placed = self.over = False
        self.waiting = np.zeros(0, np.float32)
        self.last = 0                      # the last frame's answer, for CTC
        self.frames = 0
        self.said: List[str] = []
        self.when: List[float] = []
        self.done: Dict[int, dict] = {}
        self.stops: Dict[int, int] = {}    # words stopped on, and until when
        self.now: Optional[int] = None     # the word being said
        self.word = self.sound = 0         # where judging begins
        self.judged = 0                    # sounds, when last judged
        self.samples = 0
        self.kept: List[np.ndarray] = []   # in memory, until the next Start
        self.loud = 0.0                    # the loudest of the last seconds
        self.took: List[float] = []
        self.ended = False
        self.lock = threading.Lock()

    def _write(self, logits) -> None:
        self.probs.extend(logits.log_softmax(-1).cpu().numpy())
        for t in logits.argmax(-1).tolist():
            if t and t != self.last and not self.over:
                self.at.append(self.frames)
                self.said.append(self.tokens[t - 1])
                self.when.append(self.frames * FRAME / RATE)
            self.last = t
            self.frames += 1

    def feed(self, wave: np.ndarray) -> None:
        import torch

        with self.lock:
            if self.ended:
                return
            self.samples += len(wave)
            self.kept.append(wave)
            if len(wave):
                self.loud = max(self.loud * 0.97, float(np.abs(wave).max()))
            self.waiting = np.concatenate([self.waiting, wave])
            size = self.ear.needs
            while len(self.waiting) >= size:
                began = time.perf_counter()
                self._write(self.ear.hear(torch.from_numpy(
                    self.waiting[:size].copy())))
                self.waiting = self.waiting[size:]
                self.took.append(time.perf_counter() - began)
            self._judge(False)

    def finish(self) -> None:
        import torch

        with self.lock:
            if self.ended:
                return
            whole = len(self.waiting) // FRAME * FRAME
            if whole:
                self._write(self.ear.hear(torch.from_numpy(
                    self.waiting[:whole].copy())))
            # A model that answers only now is read a second at a time, so
            # that what was said past the passage is known not to be of it.
            left = self.ear.end()
            while len(left) > RATE // FRAME:
                self._write(left[:RATE // FRAME])
                left = left[RATE // FRAME:]
                self._judge(False)
            self._write(left)
            self.ended = True
            self._judge(True)

    def _fair(self, w: dict) -> dict:
        """The verdict, unless what was expected is nearly as likely."""
        if w["verdict"] == "ok" or not w["sounds"]:
            return w
        first = self.sound + w["sounds"][0]
        heard, expected = w["heard"].split(), w["expected"].split()
        a, b = own_part(heard, expected)
        if (a, b) != (0, len(heard)) and b > a:
            heard = heard[a:b]
            first += a
            w = {**w, "heard": " ".join(heard)}
        after = first + len(heard)
        lo = self.at[first - 1] + 1 if first else 0
        hi = self.at[after] if after < len(self.at) else len(self.probs)
        frames = np.array(self.probs[lo:hi])
        stop = ["|"] if heard and heard[-1] == "|" else []
        ids = lambda ts: [self.ids[t] for t in ts]
        best = max(ctc_score(frames, ids(ts + stop)) for ts in
                   (expected, [t for t in expected if t != "Q"]))
        w["margin"] = ctc_score(frames, ids(heard)) - best
        if w["margin"] < self.sure:
            w.update(verdict="ok", detail="")
        return w

    def _whole(self, i: int, w: dict) -> dict:
        """The verdict by whole.py. A word is scored once: it is asked about
        again at every chunk, and seldom has anything changed."""
        from whole import doubt, score

        w = {**w, "sounds": [self.sound + n for n in w["sounds"]],
             "rule": self.words[i].get("rule")}
        after = w["sounds"][-1] + 1 if w["sounds"] else 0
        key = (i, w["heard"], after and w["sounds"][0],
               self.at[after] if after < len(self.at) else len(self.probs))
        if key not in self.scored:
            self.scored[key] = score(self.probs, self.at, w, self.ids,
                                     self.other)
        s = self.scored[key]
        d = doubt(s)
        return {**w, **s, "doubt": d, "kept": self._kept(i, w),
                "verdict": "ok" if d <= self.line else "wrong"}

    def _kept(self, i: int, w: dict) -> Optional[float]:
        """How much better a word that was stopped on fits with its last vowel
        still said than without, in nats. None if it was not stopped on, or
        ends alike either way."""
        pause, on = self.stops.get(i), (w["rule"] or {}).get("on")
        sounds = [n for n in w["sounds"] if self.said[n] != "|"]
        if pause is None or not on or not sounds:
            return None
        heard = [self.said[n] for n in sounds]
        a, _ = own_part(heard, w["expected"].split())
        first, end = sounds[a], pause
        key = ("kept", i, first, pause)
        if key not in self.scored:
            frames = np.array(self.probs[self.at[first - 1] + 1 if first else 0
                                         :end])
            fits = lambda ts: ctc_score(frames, [self.ids[t] for t in ts])
            best = {"off": -np.inf, "said": -np.inf}
            for off, said in on.items():
                off, said = off.split(), said.split()
                kept = endings_kept(off, said)
                if not kept:
                    continue
                for form in (off, [t for t in off if t != "Q"]):
                    best["off"] = max(best["off"], fits(form))
                for form in kept:
                    best["said"] = max(best["said"], fits(form))
            self.scored[key] = (float(best["said"] - best["off"])
                                if np.isfinite(best["said"])
                                and np.isfinite(best["off"]) else None)
        return self.scored[key]

    def _stopped(self, judged: Sequence[dict]) -> None:
        """Note the words that a pause was written after, and its frame."""
        self.stops = {k: v for k, v in self.stops.items() if k < self.word}
        for i, w in enumerate(judged):
            mine = [n for n in (self.sound + n for n in w["sounds"])
                    if self.said[n] != "|"]
            if mine and self.said[mine[-1] + 1:mine[-1] + 2] == ["|"]:
                self.stops[self.word + i] = self.at[mine[-1] + 1]

    def _judge(self, last: bool) -> None:
        """Judge again every word still within reach.

        The word being said is only pointed at. It is judged when the one
        after it has begun, or at the end.
        """
        heard = self.said[self.sound:]
        if not self.words or not heard:
            return
        if not last and len(self.said) == self.judged:
            return                         # nothing new was said
        self.judged = len(self.said)
        keep = last_reading(self.words[self.word:], heard)
        judged = judge_words(self.words[self.word:],
                             " ".join(heard[n] for n in keep),
                             [self.when[self.sound + n] for n in keep])
        if self.words[0].get("rule"):
            from simple import hand_back

            judged = hand_back(judged, self.words[self.word:])
        for w in judged:
            w["sounds"] = [keep[n] for n in w["sounds"]]
            # Of a word begun, left and said again, what was said at once.
            for n in range(len(w["sounds"]) - 1, 0, -1):
                if w["sounds"][n] != w["sounds"][n - 1] + 1:
                    w["sounds"] = w["sounds"][n:]
                    w["heard"] = " ".join(heard[k] for k in w["sounds"])
                    break
        reached = [i for i, w in enumerate(judged) if w["sounds"]]
        if not reached:
            return
        end = reached[-1]
        # One sound is too little to say that the next word has begun.
        if not last and len(judged[end]["sounds"]) < 2 and len(reached) > 1:
            end = reached[-2]
        self.done = {k: v for k, v in self.done.items() if k < self.word}
        self._stopped(judged)
        for i in range(end + last):
            w = judged[i]
            if not w["sounds"]:
                w = {**w, "verdict": "wrong", "detail": "not read"}
            self.done[self.word + i] = (
                self._fair(w) if self.other is None
                else self._whole(self.word + i, w))
        # Until the passage has clearly begun it may be the basmala, or
        # another place, that is being held against these words. The basmala
        # has four, and al-Fatiha has two of them again.
        if not self.placed and not last:
            right = [k for k, v in self.done.items() if v["verdict"] == "ok"]
            self.placed = (0 in right or len(right) > 4
                           or self.word + end >= 8)
            if not self.placed:
                self.done, self.stops = {}, {}
        # What is said once the passage is finished is not part of it.
        if (self.word + reached[-1] == len(self.words) - 1
                and heard[-1] == "|" and self.placed):
            self.over = True
        self.now = None if last else self.word + end
        if len(heard) > LONG:
            for i in range(end - 1, 0, -1):
                at = judged[i]["sounds"]
                if at and len(heard) - at[0] >= KEEP:
                    self.word += i
                    self.sound += at[0]
                    break

    def _heard_at(self, v: dict) -> Optional[List[float]]:
        """From when to when a word was said, in seconds, with a little either
        side: a sound is written somewhat after it is heard."""
        at = [self.at[n] for n in v["sounds"] if n < len(self.at)]
        if not at:
            return None
        end = min(self.samples / RATE, at[-1] * FRAME / RATE + 0.3)
        return [round(max(0.0, at[0] * FRAME / RATE - 0.35), 2), round(end, 2)]

    def _result(self, v: dict) -> str:
        """``ok`` or ``wrong``, as a beginner is told: what is only nearly
        right is let be."""
        return "wrong" if (v["doubt"] > self.line
                           or (v.get("kept") or 0) > KEPT) else "ok"

    def state(self) -> dict:
        took = sorted(self.took[-50:])
        return {"seconds": round(self.samples / RATE, 1),
                "ms": round(1000 * took[len(took) // 2]) if took else 0,
                "heard": " ".join(self.said[-60:]), "now": self.now,
                "stops": sorted(self.stops),
                "ended": self.ended, "quiet": self.samples > 2 * RATE
                and self.loud < 0.02,
                "words": {k: {"verdict": v["verdict"], "detail": v["detail"],
                              "heard": v["heard"], "expected": v["expected"],
                              "doubt": v.get("doubt"),
                              **({"result": self._result(v)}
                                 if self.simple else {}), "far": v.get("far"),
                              "at": self._heard_at(v) if self.other else None,
                              "kept": (v.get("kept") or 0) > KEPT,
                              "missed": v.get("missed", {}),
                              "instead": v.get("instead", "")}
                          for k, v in self.done.items()}}


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live recitation</title><style>
[hidden]{display:none!important}body{font:16px/1.5 system-ui;max-width:900px;margin:0 auto;padding:20px 16px;background:#fafaf8;color:#222}
h1{font-size:22px;margin:0}.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0}
select,input,button{font:inherit;padding:7px 10px;border:1px solid #bbb;border-radius:6px;background:#fff}
input[type=number]{width:70px}.how label{border:1px solid #bbb;border-radius:6px;padding:6px 12px;cursor:pointer;background:#fff}.how input{margin:0 6px 0 0}button{background:#17692f;color:#fff;border-color:#17692f;cursor:pointer;min-width:110px}button.on{background:#b3261e;border-color:#b3261e}
button:disabled{opacity:.5}#text{font:30px/2.1 "Amiri Quran","Amiri","Scheherazade New","Traditional Arabic",serif;background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px 20px;max-height:52vh;overflow:auto}
.w{color:#999;border-radius:6px;padding:0 3px;border-bottom:3px solid transparent}.ok{color:#17692f}.minor{color:#8a5a00;border-color:#d99a1c}.wrong{color:#b3261e;border-color:#b3261e;background:#fdecea}.now{background:#dcebff;color:#1558b0}
.can{cursor:pointer}.can:hover{outline:2px solid #bbb}button.hear{min-width:0;padding:3px 10px;font-size:14px;background:#fff;color:#17692f}
.p{color:#17692f;font:13px system-ui;border:1px solid #9cc3a8;border-radius:10px;padding:1px 7px;margin:0 3px;vertical-align:middle}.p.bad{color:#b3261e;border-color:#e0a09b}
.n{color:#aaa;font-size:20px}#heard{font-size:18px;min-height:30px;background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;overflow-wrap:anywhere}
.s{color:#666;font-size:14px}li{margin:4px 0}h2{font-size:15px;margin:18px 0 6px;color:#555}#menu{position:fixed;left:50%;bottom:16px;transform:translateX(-50%);background:#fff;border:1px solid #bbb;border-radius:14px;box-shadow:0 6px 24px #0003;padding:12px 14px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:center;max-width:94vw;z-index:2}
.own{outline:2px dashed #b3261e}.fine{outline:2px dashed #17692f}bdi.a{font:22px "Amiri","Traditional Arabic",serif}</style>
<h1>Live recitation</h1>
<div class="bar"><label>Surah <select id="surah"></select></label><label>from ayah <input id="from" type="number" min="1" value="1"></label>
<label>to <input id="to" type="number" min="1"></label><button id="go">Start</button><span class="s" id="status" role="status"></span></div>
<div class="bar" id="halves" hidden><label>Half of a hizb <select id="half"></select></label><button class="hear" id="drop" hidden>Throw this recording away</button><span class="s">Click any word, also while you recite, to say you made an error there or to redo from it. Saved on this computer only.</span></div>
<div class="bar how" id="models"><span>Model:</span></div>
<div class="bar how" id="strict"><span>How strict:</span><label><input type="radio" name="h" value="0" checked>Beginner</label><label><input type="radio" name="h" value="1">Normal</label><label><input type="radio" name="h" value="2">Strict</label></div>
<div id="text" dir="rtl" lang="ar"></div><div class="s">After you press Stop, click any word to hear how you said it. <span class="p">وقف</span> marks where you stopped.</div><h2>What it hears</h2><div id="heard" dir="ltr"></div>
<h2>Words to check</h2><ul id="faults"></ul><div id="menu" role="dialog" aria-label="This word" hidden></div><script>
const $=i=>document.getElementById(i),esc=t=>String(t??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const LINE=4,KEEP=__KEEP__,M=__MODELS__,which=()=>+document.querySelector('[name=m]:checked').value;let S=[],last=null,items=[],on=false,ctx,node,mic,reader=null,rate=16000,lost=0,queue=[],pumping=null;
let span=null,saidOf={};const ref=()=>span||`${$('surah').value}:${$('from').value||1}-${$('surah').value}:${$('to').value}`;
const ear=new Audio(),play=i=>{const v=last&&last.words[i];if(on||!v||!v.at)return;ear.src=`/api/last.wav?from=${v.at[0]}&to=${v.at[1]}&n=${Date.now()}`;ear.play()};
const hear=(i,v)=>v.at?`<button class="hear" onclick="play(${i})" aria-label="Listen to how you said it" ${on?'disabled':''}>▶ Listen</button> `:'';
const ask=i=>[['no','Not an error'],['yes','Real error']].map(([k,t])=>`<button class="hear" style="${saidOf[i]==k?'background:#17692f;color:#fff':''}" aria-pressed="${saidOf[i]==k}" onclick="say(${i},'${k}')">${t}</button> `).join('');
async function say(i,k){saidOf[i]=saidOf[i]==k?null:k;draw(last);const r=await(await fetch('/api/say?word='+i+'&is='+(saidOf[i]||''),{method:'POST'})).json();if(r.error)$('status').textContent='Not saved: '+r.error}
const touch=i=>{if(!KEEP||!last)return play(i);menu(i)};
function menu(i){const m=$('menu'),v=last.words[i],b=(t,f,k)=>`<button class="hear" style="${k&&saidOf[i]==k?'background:#17692f;color:#fff':''}" onclick="${f}">${t}</button>`;
 m.innerHTML=`<bdi class="a">${esc(items[i].text)}</bdi>`+(v&&v.at&&!on?b('▶ Listen',`play(${i})`):'')+b('I made an error here',`say(${i},'yes');menu(${i})`,'yes')+b('I said it right',`say(${i},'no');menu(${i})`,'no')+b('Redo from this ayah',`redo(${i})`)+b('Close',`$('menu').hidden=true`);m.hidden=false}
async function redo(i){$('menu').hidden=true;const a=items[i].ref.split(':').slice(0,2).join(':'),z=items[items.length-1].ref.split(':').slice(0,2).join(':');
 if(on)await stop();await fetch('/api/redo?word='+items.findIndex(w=>w.ref.startsWith(a+':')),{method:'POST'});span=a+'-'+z;await start()}
const kind=v=>v.result?(v.result=='ok'?'ok':v.result=='almost'?'minor':'wrong'):bad(v)?'wrong':'ok';
const bad=v=>v.result?v.result!='ok':!(v.instead=='ɛ: → a:'&&v.far<3)&&v.doubt>M[which()].lines[+document.querySelector('[name=h]:checked').value];
async function show(){last=null;$('heard').textContent='';$('faults').innerHTML='';const d=await(await fetch('/api/text?ref='+encodeURIComponent(ref()))).json();
 if(d.error){$('text').textContent=d.error;items=[];return}items=d.items;let h='';items.forEach((w,i)=>{h+=`<span class="w" id="w${i}" onclick="touch(${i})">${esc(w.text)}</span><span class="p" id="p${i}" title="You stopped here" hidden>وقف</span> `;
 const a=r=>String(r).split(':').slice(0,2).join(':');if(i==items.length-1||a(items[i+1].ref)!=a(w.ref))h+=`<span class="n">﴿${a(w.ref).split(':')[1]}﴾</span> `});$('text').innerHTML=h}
function pick(){span=null;if(KEEP)$('half').value='';const s=S.find(x=>x.n==$('surah').value);$('from').value=1;$('to').value=Math.min(s.verses,20);$('from').max=$('to').max=s.verses;show()}
function draw(s){if(!s||s.error)return;last=s;let f='';items.forEach((w,i)=>{const e=$('w'+i),v=s.words[i];e.className='w '+(v?kind(v):'')+(saidOf[i]=='yes'?' own':saidOf[i]=='no'?' fine':'')+(s.now===i?' now':'')+(v&&v.at&&!on||KEEP?' can':'');const p=$('p'+i);p.hidden=!s.stops.includes(i);p.className='p'+(v&&v.kept?' bad':'');
 if(v&&bad(v))f+=`<li>${hear(i,v)}<bdi class="a">${esc(w.text)}</bdi> ${!v.heard?'was not read':v.kept&&v.doubt<=LINE?'you stopped here but said its ending. Stop without the last vowel':v.instead&&v.far<3?`sounds more like <b dir="ltr">${esc(v.instead)}</b>`:'sounds like something else'}. ${KEEP&&s.ended?ask(i):''}<span class="s">heard <b>${esc(v.heard)||'nothing'}</b>, expected <b>${esc(v.expected)}</b></span></li>`;});
 $('faults').innerHTML=f;$('heard').textContent=s.heard;if(s.now!=null)$('w'+s.now).scrollIntoView({block:'nearest'});
 $('status').textContent=`${s.ended?'Done':M[which()].after?'Listening, the marks come after Stop':'Listening'} · ${s.seconds} s heard · ${s.ms} ms to answer each 320 ms${lost>20?` · ${Math.round(lost)} ms OF SOUND LOST: these marks are not reliable`:''}${s.quiet?' · VERY QUIET: move closer or raise the microphone volume':''}`}
async function pump(){while(on||queue.length){if(queue.length){const n=queue.reduce((a,c)=>a+c.length,0),b=new Int16Array(n);let k=0;for(const c of queue){b.set(c,k);k+=c.length}queue=[];
 try{draw(await(await fetch('/api/feed?rate='+rate,{method:'POST',body:b.buffer})).json())}catch(e){$('status').textContent='The page lost the program: '+e}}else await new Promise(r=>setTimeout(r,40))}}
// The microphone is read directly where the browser can (Chrome and Edge). Through
// an AudioContext, 10 ms pieces were lost once the machine was busy, without a word.
const push=(f)=>{const p=new Int16Array(f.length);for(let i=0;i<f.length;i++)p[i]=Math.max(-1,Math.min(1,f[i]))*32767;queue.push(p)};
async function read(track){const r=new MediaStreamTrackProcessor({track,maxBufferSize:2000}).readable.getReader();reader=r;let began=null,got=0,late=[],usual=null;
 for(;;){const {value:v,done}=await r.read();if(done)break;rate=v.sampleRate;const f=new Float32Array(v.numberOfFrames);v.copyTo(f,{planeIndex:0,format:'f32-planar'});
  // Behind the clock by more than at first, and staying so: pieces are missing.
  // One that is only late comes back by itself.
  if(began===null)began=v.timestamp;late.push((v.timestamp-began)/1000-got);got+=1000*v.numberOfFrames/v.sampleRate;v.close();
  if(late.length>=100){const least=Math.min(...late);if(usual===null)usual=least;lost=Math.max(lost,least-usual);late=[]}if(on)push(f)}}
async function start(){$('go').disabled=true;try{mic=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:true}});
 const r=await(await fetch('/api/start?m='+which()+'&ref='+encodeURIComponent(ref()),{method:'POST'})).json();if(r.error)throw r.error;saidOf={};await show();queue=[];lost=0;rate=16000;reader=ctx=null;
 on=true;if(window.MediaStreamTrackProcessor)read(mic.getAudioTracks()[0]).catch(e=>{if(on)$('status').textContent='The microphone stopped: '+e});
 else{ctx=new AudioContext({latencyHint:'playback'});rate=ctx.sampleRate;node=ctx.createScriptProcessor(4096,1,1);node.onaudioprocess=e=>{if(on)push(e.inputBuffer.getChannelData(0))};ctx.createMediaStreamSource(mic).connect(node);node.connect(ctx.destination)}
 $('drop').hidden=true;$('menu').hidden=true;lock(true);pumping=pump();$('go').textContent='Stop';$('go').className='on';$('status').textContent='Listening'}
 catch(e){on=false;$('status').textContent='Could not start: '+(e.message||e);mic&&mic.getTracks().forEach(t=>t.stop())}$('go').disabled=false}
async function stop(){$('go').disabled=true;if(M[which()].after)$('heard').textContent='The big model is listening to your recitation…';await new Promise(r=>setTimeout(r,250));on=false;await pumping;if(reader)await reader.cancel().catch(()=>{});if(ctx){node.disconnect();await ctx.close()}mic.getTracks().forEach(t=>t.stop());
 draw(await(await fetch('/api/end',{method:'POST'})).json());lock(false);$('go').textContent='Start';$('go').className='';$('go').disabled=false;$('drop').hidden=!KEEP;$('drop').disabled=false;$('drop').textContent='Throw this recording away'}
$('drop').onclick=async()=>{const r=await(await fetch('/api/drop',{method:'POST'})).json();$('drop').textContent=r.dropped?'Thrown away. Undo':'Throw this recording away'};
$('models').innerHTML+=M.map((m,i)=>`<label><input type="radio" name="m" value="${i}" ${i?'':'checked'}>${esc(m.name)}</label>`).join('');
const strict=()=>$('strict').hidden=!!M[which()].simple;strict();
const radios=()=>document.querySelectorAll('[name=m]'),lock=v=>radios().forEach(e=>e.disabled=v);
radios().forEach(e=>e.onchange=async()=>{strict();if(!last)return;lock(true);$('go').disabled=true;$('status').textContent='This model is listening to your recording…';
 try{const s=await(await fetch('/api/as?m='+which(),{method:'POST'})).json();if(s.error)throw s.error;draw(s)}catch(x){$('status').textContent='Could not: '+(x.message||x)}lock(false);$('go').disabled=false});
$('go').onclick=()=>on?stop():start();document.querySelectorAll('[name=h]').forEach(e=>e.onchange=()=>draw(last));$('surah').onchange=pick;$('from').onchange=$('to').onchange=()=>{span=null;if(KEEP)$('half').value='';show()};
if(KEEP){$('halves').hidden=false;$('half').innerHTML='<option value="">Choose</option>'+KEEP.map(h=>`<option value="${h.ref}">${esc(h.name)}</option>`).join('');$('half').onchange=()=>{span=$('half').value||null;show()}}
fetch('/api/surahs').then(r=>r.json()).then(d=>{S=d;$('surah').innerHTML=d.map(s=>`<option value="${s.n}">${s.n}. ${esc(s.opening)}</option>`).join('');$('surah').value=1;pick()});
</script></html>"""


def halves(folder: Path) -> List[dict]:
    """Every half of a hizb, as ``ref`` and ``name``, by the app's own list of
    where they begin. Where the print does not tell, the hizb is left whole."""
    quran = json.loads((folder / "quran-warsh.json").read_text("utf-8"))
    parts = json.loads((folder / "thumns-warsh.json").read_text("utf-8"))
    names = json.loads((folder / "pages-warsh.json").read_text("utf-8"))["names"]
    at = [(s, a) for s, surah in enumerate(quran["surahs"], 1)
          for a, ayah in enumerate(surah, 1) for _ in ayah]
    begins = [(h, half, starts[4 * half]) for h, (exact, starts)
              in enumerate(parts["hizbs"], 1)
              for half in ((0, 1) if exact else (0,))]
    out = []
    for i, (h, half, a) in enumerate(begins):
        b = begins[i + 1][2] if i + 1 < len(begins) else len(at)
        (s, x), (t, y) = at[a], at[b - 1]
        whole = not parts["hizbs"][h - 1][0]
        out.append({"ref": f"{s}:{x}-{t}:{y}", "name":
                    f"Hizb {h}, {'all of it' if whole else ('first', 'second')[half] + ' half'}"
                    f": {names[s - 1][1]} {x} to {names[t - 1][1]} {y}"})
    return out


def handler(models: Sequence[dict], keep: Optional[Path] = None,
            parts: Sequence[dict] = ()):
    """``models``: each its ``model``, ``tokens``, ``name`` and ``lines``. One
    listens; once the recitation is over the others hear the same sound."""
    import ui

    now: Dict[str, object] = {}

    def note(**more) -> None:
        """Keeps what is known of this recitation beside its sound."""
        row = now["note"]
        row.update(more)
        at = keep / f"{row['id']}.json"
        part = at.with_suffix(".part")
        part.write_text(json.dumps(row, ensure_ascii=False, indent=1), "utf-8")
        part.replace(at)

    lock = threading.Lock()
    turn = threading.Lock()                # one request at a time has ``now``

    def begin(which: int, words) -> Recitation:
        m = models[which]
        if m.get("simple"):
            from simple import simple_words

            words = simple_words(words)
        return Recitation(m["model"], m["tokens"], words, whole=True,
                          line=m["lines"][1], simple=bool(m.get("simple")))

    def heard_by(which: int) -> Recitation:
        """The recitation as this model hears it, worked out once."""
        with lock:
            first, all_ = now["it"], now["all"]
            if which not in all_:
                if not first.ended:
                    return first
                it = begin(which, now["words"])
                for wave in first.kept:
                    it.feed(wave)
                it.finish()
                all_[which] = it
            return all_[which]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body, kind="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _ref(self) -> str:
            return (parse_qs(urlparse(self.path).query).get("ref") or [""])[0]

        def _which(self) -> int:
            n = int((parse_qs(urlparse(self.path).query).get("m") or [0])[0])
            return n if 0 <= n < len(models) else 0

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/surahs":
                self._send(ui.surah_list())
            elif path == "/api/text":
                try:
                    self._send({"items": [
                        {"text": w["text"], "ref": w.get("ref")}
                        for w in ui.expected_for(self._ref())]})
                except Exception as exc:
                    self._send({"error": str(exc)})
            elif path == "/api/last.wav":
                import io
                import soundfile as sf

                out = io.BytesIO()
                kept = now["it"].kept if "it" in now else []
                wave = np.concatenate(kept or [np.zeros(1, "f4")])
                part = parse_qs(urlparse(self.path).query)
                if "from" in part:
                    a, b = (int(float(part[k][0]) * RATE)
                            for k in ("from", "to"))
                    wave = wave[max(0, a):b]
                sf.write(out, wave, RATE, format="WAV")
                self._send(out.getvalue(), "audio/wav")
            elif path == "/":
                self._send(PAGE.replace("__KEEP__", json.dumps(
                    list(parts) if keep else None)).replace(
                    "__MODELS__", json.dumps(
                    [{k: m.get(k) for k in ("name", "lines", "simple", "after")}
                     for m in models])).encode("utf-8"), "text/html")
            else:
                self.send_error(404)

        def _at_16k(self, wave: np.ndarray) -> np.ndarray:
            rate = int((parse_qs(urlparse(self.path).query).get("rate")
                        or [RATE])[0])
            if rate == RATE:
                return wave
            if now["to16"] is None:        # it remembers from piece to piece
                import soxr

                now["to16"] = soxr.ResampleStream(rate, RATE, 1,
                                                  dtype="float32")
            return now["to16"].resample_chunk(wave.astype(np.float32))

        def do_POST(self):
            path = urlparse(self.path).path
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            with turn:
                self._post(path, body)

        def _post(self, path: str, body: bytes) -> None:
            try:
                if path == "/api/start":
                    which = self._which()
                    now["words"] = ui.expected_for(self._ref())
                    now["it"] = begin(which, now["words"])
                    now["all"] = {which: now["it"]}
                    now["to16"] = None
                    if keep:
                        now["note"] = {"id": time.strftime("%Y%m%d-%H%M%S"),
                                       "ref": self._ref(), "rate": RATE,
                                       "model": models[which]["name"],
                                       "said": {}}
                        note()
                elif path == "/api/feed":
                    wave = self._at_16k(pcm16_to_float(body))
                    now["it"].feed(wave)
                    if keep:   # as it comes, so that nothing can lose it
                        with open(keep / f"{now['note']['id']}.pcm", "ab") as f:
                            f.write((np.clip(wave, -1, 1) * 32767)
                                    .astype("<i2").tobytes())
                elif path == "/api/end":
                    if now["to16"] is not None:
                        now["it"].feed(now["to16"].resample_chunk(
                            np.zeros(0, np.float32), last=True))
                    now["it"].finish()
                    if keep:
                        note(marked={
                            str(k): {"word": now["words"][k]["text"],
                                     "ref": now["words"][k].get("ref"),
                                     "heard": v["heard"],
                                     "expected": v["expected"]}
                            for k, v in now["it"].done.items()
                            if now["it"].simple
                            and now["it"]._result(v) != "ok"})
                elif path == "/api/say":
                    q = parse_qs(urlparse(self.path).query)
                    row = dict(now["note"]["said"])
                    row.pop(q["word"][0], None)
                    if q.get("is"):
                        row[q["word"][0]] = q["is"][0]
                    note(said=row)
                    self._send({"ok": True})
                    return
                elif path == "/api/redo":
                    # From here on he recites it again, in a new recording.
                    q = parse_qs(urlparse(self.path).query)
                    note(until=int(q["word"][0]))
                    self._send({"ok": True})
                    return
                elif path == "/api/drop":
                    note(dropped=not now["note"].get("dropped"))
                    self._send({"dropped": now["note"]["dropped"]})
                    return
                elif path == "/api/as":
                    self._send(heard_by(self._which()).state())
                    return
                self._send(now["it"].state())
            except Exception as exc:
                self._send({"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, nargs="+")
    parser.add_argument("--lines", nargs="+", default=[],
                        help="for each model, where a beginner's, the normal "
                             "and the strict marks begin, as 6.5/4/-2.5")
    parser.add_argument("--port", type=int, default=8901)
    parser.add_argument("--beginner", action="store_true",
                        help="mark by a beginner's sounds, whatever the model")
    parser.add_argument("--beginner-line", type=float, default=4.0,
                        help="a word is marked if its doubt is over this. At "
                             "4 the small model errs as seldom as the large")
    parser.add_argument("--afterwards", metavar="FOLDER",
                        help="a large model to offer too, which answers once "
                             "the recitation is over; with --beginner")
    parser.add_argument("--tajweed", action="store_true",
                        help="offer the first model once more, by the layer "
                             "that names every sound; with --beginner")
    parser.add_argument("--names", nargs="+", default=[])
    parser.add_argument("--keep", metavar="FOLDER",
                        help="save each recitation there, with what its "
                             "reciter says of the marks")
    parser.add_argument("--quran", default="../warsh/apps/mobile/shared",
                        help="where the app keeps the hizbs, for --keep")
    args = parser.parse_args(argv)

    import torch
    import student
    from train_ctc import Vocab

    torch.set_num_threads(2)
    from whole import LINES

    models = []
    for i, folder in enumerate(map(Path, args.model)):
        vocab = Vocab(json.loads((folder / "vocab.json").read_text("utf-8")))
        step = json.loads((folder / "metrics.json").read_text("utf-8"))["step"]
        models.append({
            "model": student.load(folder), "tokens": vocab.tokens,
            "name": f"step {step:,}",
            "lines": [float(x) for x in args.lines[i].split("/")]
            if i < len(args.lines) else list(LINES["live"])})
        if args.beginner:
            from simple import merger, vocabulary

            m, plain = models[-1], vocabulary(vocab.tokens)
            if getattr(m["model"], "letters", None) is None:
                m["model"] = Merged(m["model"], merger(vocab.tokens, plain))
            m.update(tokens=plain, simple=True, lines=[args.beginner_line] * 3)
        if i < len(args.names):
            models[-1]["name"] = args.names[i]
        if args.beginner and args.tajweed and not i:
            tajweed = {"model": models[0]["model"], "tokens": vocab.tokens,
                       "name": f"Tajweed ({models[0]['name']})",
                       "lines": list(LINES["live"])}
    if args.beginner and args.tajweed:
        models.append(tajweed)
    if args.afterwards:
        from simple import merger, vocabulary

        folder = Path(args.afterwards)
        tokens = models[0]["simple"] and Vocab(json.loads(
            (folder / "vocab.json").read_text("utf-8"))).tokens
        plain = vocabulary(tokens)
        models.append({"model": Afterwards(folder, merger(tokens, plain)),
                       "tokens": plain, "simple": True, "after": True,
                       "name": "Big model (after Stop)",
                       "lines": [args.beginner_line] * 3})
    keep = Path(args.keep) if args.keep else None
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(
        models, keep, halves(Path(args.quran)) if keep else ()))
    print(f"{', '.join(m['name'] for m in models)}: "
          f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
