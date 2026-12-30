"""Recordings with known mistakes: ones to read out, and ones to mark up.

Correct recitation cannot say whether a checkpoint hears a mistake. That takes
recordings where what was *said* is known sound by sound, and there are two
ways to get them: hand the reciter an ayah with a mistake already in it, or
have them mark what they said in a recording they made freely. Both end up the
same: a list of ``ops``, each one sound of the ayah and what was said instead.

    {"ref": "6:1:1", "i": 5, "from": "d", "to": "ð"}

``i`` counts within the word's joined form (its stopping form for the last
word), which is what ``base_words`` gives.
"""

from __future__ import annotations

import json
import random
import threading
from pathlib import Path
from typing import Dict, List, Optional

LETTER = {
    "b": "ب", "t": "ت", "θ": "ث", "ʒ": "ج", "ħ": "ح", "x": "خ", "d": "د",
    "ð": "ذ", "r": "ر", "z": "ز", "s": "س", "ʃ": "ش", "sˤ": "ص", "dˤ": "ض",
    "tˤ": "ط", "ðˤ": "ظ", "ʕ": "ع", "ɣ": "غ", "f": "ف", "q": "ق", "k": "ك",
    "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "j": "ي", "ʔ": "ء"}
HARAKA = {"a": "\u064e", "i": "\u0650", "u": "\u064f"}
HARAKA_NAME = {"a": "fatha (a)", "i": "kasra (i)", "u": "damma (u)"}
SHADDA, IMALA, DAGGER = "\u0651", "\u06ea", "\u0670"

SWAPS = [("d", "ð"), ("ð", "d"), ("θ", "t"), ("s", "sˤ"), ("sˤ", "s"),
         ("q", "k"), ("k", "q"), ("ħ", "h"), ("tˤ", "t"), ("dˤ", "d")]
VOWEL_SWAPS = [("a", "i"), ("a", "u"), ("i", "a"), ("u", "a"), ("i", "u"),
               ("u", "i")]
IMALAS, CORRECT = 3, 5

MORE = ([("letter", ("ð", "d"))] * 8 + [("letter", ("d", "ð"))] * 6
        + [("letter", ("θ", "t"))] * 5 + [("letter", ("t", "θ"))] * 3
        + [("letter", ("q", "k"))] * 3 + [("letter", ("k", "q"))] * 3
        + [("letter", ("dˤ", "d"))] * 3 + [("letter", ("s", "sˤ"))] * 2
        + [("letter", ("sˤ", "s"))] * 2 + [("letter", ("tˤ", "t"))] * 2
        + [("letter", ("ħ", "h"))] * 2 + [("letter", ("h", "ħ"))] * 2
        + [("vowel", x) for x in VOWEL_SWAPS] * 2
        + [("imala", None)] * 10 + [("hafs", None)] * 6
        + [("none", None)] * 6 + [("none", "ð")] * 4 + [("none", "ɛ:")] * 4)
"""The second set. It leans on what the checkpoints were found to repair, and
has correct readings of those same sounds, or catching them would prove
nothing."""

_LOCK = threading.Lock()


def base_words(words: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """The words with the one form that ops are counted in."""
    out = []
    for n, w in enumerate(words):
        last = n == len(words) - 1
        out.append({"ref": w["ref"], "text": w["text"], "tokens":
                    w["forms"]["join", "stop" if last else "join"].split()})
    return out


# ------------------------------------------------------------ making mistakes

def _everywhere_once(word, token: str) -> bool:
    """The sound is said exactly once however the word is joined, so there is
    no doubt which one the prompt means."""
    return all(form.split().count(token) == 1
               for form in word["forms"].values())


def _swap_letter(word, said: str, instead: str):
    for double in (1, 2):
        have = said * double
        letter = LETTER[said]
        if not _everywhere_once(word, have) or word["text"].count(letter) != 1:
            continue
        return (have, instead * double,
                word["text"].replace(letter, LETTER[instead]),
                f"say {LETTER[instead]} instead of {LETTER[said]}")
    return None


def _swap_vowel(word, said: str, instead: str):
    """A haraka in the body of the word: endings go at a stop."""
    text, tokens = word["text"], word["forms"]["join", "join"].split()
    for i in range(1, len(tokens) - 2):
        letter = LETTER.get(tokens[i - 1])
        if (tokens[i] != said or not letter or text.count(letter) != 1
                or not _everywhere_once(word, tokens[i - 1])):
            continue
        at = text.index(letter) + 1
        if text[at:at + 1] != HARAKA[said]:
            continue
        shown = text[:at] + HARAKA[instead] + text[at + 1:]
        return (i, said, instead, shown,
                f"put a {HARAKA_NAME[instead]} on the {letter} "
                f"instead of a {HARAKA_NAME[said]}")
    return None


def _drop_imala(word):
    if not _everywhere_once(word, "ɛ:") or IMALA not in word["text"]:
        return None
    return ("ɛ:", "a:", word["text"].replace(IMALA, ""),
            "read the end with a plain long aa, not the Warsh tilted e")


def _hafs_way(word, tokens: List[str], hafs) -> Optional[tuple]:
    """A word Hafs reads with a hamza where Warsh has a long vowel."""
    if not hafs:
        return None
    text, said = hafs
    for i, token in enumerate(tokens):
        short = token[:-1] if token in ("a:", "i:", "u:") else None
        if short and tokens[:i] + [short, "ʔ"] + tokens[i + 1:] == said:
            return i, token, f"{short} ʔ", text
    return None


def build(word_forms, seed: int = 7, todo=None, ayat=None, skip=(),
          hafs=None, longest: int = 7) -> List[Dict[str, object]]:
    """The prompts. ``word_forms`` takes a ref and gives its words.

    One short ayah each, never the same ayah twice, mixed so that stopping
    part way still leaves some of every kind -- and some with no mistake at
    all, because a checker that flags everything catches everything.
    """
    rng = random.Random(seed)
    ayat = ayat or [(s, a) for s in range(50, 115) for a in range(1, 41)]
    rng.shuffle(ayat)
    todo = todo or ([("letter", x) for x in SWAPS] + [("vowel", x) for x in VOWEL_SWAPS]
            + [("imala", None)] * IMALAS + [("none", None)] * CORRECT)
    made: Dict[int, dict] = {}
    for surah, ayah in ayat:
        if len(made) == len(todo):
            break
        ref = f"{surah}:{ayah}"
        if ref in skip:
            continue
        try:
            words = word_forms(ref)
        except ValueError:
            continue
        if not 3 <= len(words) <= longest:
            continue
        base = base_words(words)
        other = None
        for n, (kind, swap) in enumerate(todo):
            if n in made:
                continue
            found = None
            if kind == "none" and swap and not any(
                    swap in w["tokens"] for w in base):
                continue
            if kind == "hafs" and other is None:
                other = hafs(words)
            if kind == "none":
                found = {"ops": [], "how": "read it correctly", "shown": {}}
            for k, w in enumerate(words):
                if found or k == 0:
                    continue
                tokens = base[k]["tokens"]
                if kind == "hafs":
                    hit = _hafs_way(w, tokens, other[k])
                    if hit is None:
                        continue
                    i, have, to, shown = hit
                    how = "read this word the Hafs way, with the hamza"
                elif kind == "vowel":
                    hit = _swap_vowel(w, *swap)
                    if hit is None or tokens[hit[0]:hit[0] + 1] != [hit[1]]:
                        continue
                    i, have, to, shown, how = hit
                else:
                    hit = (_swap_letter(w, *swap) if kind == "letter"
                           else _drop_imala(w))
                    if hit is None or have_not(tokens, hit[0]):
                        continue
                    have, to, shown, how = hit
                    i = tokens.index(have)
                found = {"ops": [{"ref": w["ref"], "i": i, "from": have,
                                  "to": to}],
                         "how": how, "shown": {w["ref"]: shown}}
            if found:
                made[n] = {"id": f"{ref}/{kind}", "ref": ref, "kind": kind,
                           "words": [{"ref": w["ref"], "text": w["text"]}
                                     for w in base], **found}
                break
    out = [made[n] for n in sorted(made)]
    rng.shuffle(out)
    return out


def have_not(tokens: List[str], token: str) -> bool:
    return tokens.count(token) != 1


def with_ops(expected: List[str], ops: List[dict]) -> List[str]:
    """A word's sounds with its mistakes in them.

    ``expected`` may be another form of the word than the one ``i`` counts in
    -- begun from rest it has two sounds more -- so the nearest such sound is
    the one meant.
    """
    out = list(expected)
    for op in ops:
        at = [i for i, t in enumerate(expected) if t == op["from"]]
        if at:
            out[min(at, key=lambda i: abs(i - op["i"]))] = op["to"]
    return " ".join(out).split()


def listen(drill: dict, words, said: dict, judge, same) -> list:
    """What the model made of a take, word by word, against the prompt."""
    out = []
    for w, m in zip(words, judge(words, said["heard"])):
        ops = [op for op in drill["ops"] if op["ref"] == w["ref"]]
        row = {"text": w["text"], "ref": w["ref"], "asked": bool(ops),
               "main": m["heard"]}
        if ops:
            want = with_ops(m["expected"].split(), ops)
            row["wanted"] = " ".join(want)
            row["main_heard_it"] = same(want, m["heard"].split())
        else:
            row["trouble"] = [m["detail"]] if m["verdict"] != "ok" else []
        out.append(row)
    return out


# ------------------------------------------------------------- what was said

class Notes:
    """What was really said in each recording, beside the recordings."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.path = self.folder / "said.json"

    def load(self) -> Dict[str, dict]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, recording: str, note: dict) -> None:
        with _LOCK:
            notes = self.load()
            notes[recording] = note
            fresh = self.path.with_suffix(".tmp")
            fresh.write_text(json.dumps(notes, ensure_ascii=False, indent=1),
                             encoding="utf-8")
            fresh.replace(self.path)

    def recordings(self) -> List[dict]:
        index = self.folder / "index.jsonl"
        if not index.exists():
            return []
        return [json.loads(line) for line in
                index.read_text(encoding="utf-8").splitlines() if line.strip()]

    def audio(self, recording: str) -> Optional[Path]:
        for row in self.recordings():
            if row["id"] == recording:
                return self.folder / row["audio"]
        return None


def clean_ops(ops, words) -> List[dict]:
    """Only ops that name a real sound of these words."""
    tokens = {w["ref"]: w["tokens"] for w in words}
    out = []
    for op in ops:
        have = tokens.get(op.get("ref"), [])
        i = op.get("i")
        if not isinstance(i, int) or not 0 <= i < len(have):
            raise ValueError(f"no such sound: {op}")
        out.append({"ref": op["ref"], "i": i, "from": have[i],
                    "to": str(op.get("to", ""))})
    return out


# --------------------------------------------------------------------- pages

_HEAD = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Warsh check</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Amiri+Quran&family=Amiri&display=swap">
<style>
 :root { color-scheme: light dark; --line: rgba(128,128,128,.35);
         --dim: rgba(128,128,128,.95); --bad: #dc2626; --ok: #16a34a; }
 * { box-sizing: border-box; }
 body { font: 15px/1.6 system-ui, sans-serif; margin: 0 auto; max-width: 54rem;
        padding: 1.5rem 1rem 5rem; }
 h1 { font-size: 1.2rem; margin: 0 0 .2rem; }
 .dim { color: var(--dim); font-size: .9rem; }
 .card { border: 1px solid var(--line); border-radius: 12px; padding: 1rem;
         margin-top: 1rem; }
 .card.done { border-color: var(--ok); }
 .ar { font-family: 'Amiri Quran', Amiri, serif; font-size: 1.9rem;
       line-height: 2.5; direction: rtl; text-align: center; }
 .ar .bad { color: var(--bad); }
 .ar button { font: inherit; border: 0; background: none; color: inherit;
              cursor: pointer; padding: 0 .3rem; border-radius: 8px; }
 .ar button:hover, .ar button.on { background: rgba(128,128,128,.2); }
 button, select, input { font: inherit; padding: .45rem .8rem;
       border-radius: 8px; border: 1px solid var(--line);
       background: transparent; color: inherit; }
 option { color: #111; background: #fff; }
 button { cursor: pointer; } button:disabled { opacity: .4; cursor: default; }
 .main { background: #2563eb; color: #fff; border-color: #2563eb; }
 .rec { background: var(--bad); color: #fff; border-color: var(--bad); }
 .row { display: flex; gap: .6rem; flex-wrap: wrap; align-items: center;
        margin-top: .8rem; }
 .center { justify-content: center; }
 .how { text-align: center; font-size: 1.15rem; margin: .4rem 0; }
 .chip { font-family: ui-monospace, monospace; }
 .chip.bad { background: var(--bad); color: #fff; border-color: var(--bad); }
 audio { height: 36px; max-width: 100%; }
 .bar { height: 6px; border-radius: 3px; background: var(--line);
        margin: .8rem 0; } .bar i { display: block; height: 100%;
        background: var(--ok); border-radius: 3px; }
 a { color: #3b82f6; } .err { color: var(--bad); }
</style></head><body>
<p class="dim"><a href="/">check</a> &middot; <a href="/annotate">mark my recordings</a>
 &middot; <a href="/record">read mistakes</a>
 &middot; <a href="/judge">true or false</a></p>
<script>
const $ = (i) => document.getElementById(i);
const esc = (t) => String(t == null ? '' : t).replace(/&/g,'&amp;')
  .replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
async function api(path, options) {
  const r = await fetch(path, options), d = await r.json();
  if (d.error) throw new Error(d.error);
  return d;
}
</script>
"""

RECORD_PAGE = _HEAD + r"""
<h1>Read these mistakes out loud</h1>
<p class="dim">Read the whole ayah as it is shown, with the red word said wrong
exactly as written. Everything else should be your best recitation. Some have no
mistake at all. Space bar starts and stops the recording.</p>
<div class="bar"><i id="bar" style="width:0"></i></div>
<div id="now"></div>
<script>
let list = [], at = 0, media = null, blob = null;
async function start() {
  list = (await api('/api/drills')).drills;
  at = list.findIndex((d) => !d.done);
  if (at < 0) at = list.length;
  show();
}
function show() {
  blob = null;
  const done = list.filter((d) => d.done).length;
  $('bar').style.width = (100 * done / list.length) + '%';
  if (at >= list.length) {
    const left = list.filter((d) => !d.done).length;
    $('now').innerHTML = `<div class="card"><p class="how">${left
      ? `End of the list. You skipped ${left}.` : 'All done, thank you.'}</p>
      ${left ? '<div class="row center"><button class="main" onclick="start()">do the skipped ones</button></div>' : ''}</div>`;
    return;
  }
  const d = list[at];
  const words = d.words.map((w) => d.shown[w.ref]
    ? `<span class="bad">${esc(d.shown[w.ref])}</span>` : esc(w.text)).join(' ');
  const real = d.words.filter((w) => d.shown[w.ref]).map((w) => w.text)[0];
  $('now').innerHTML = `<div class="card">
    <div class="dim">${at + 1} of ${list.length} &middot; ${esc(d.ref)}
      &middot; ${done} recorded</div>
    <div class="ar" lang="ar">${words}</div>
    <p class="how">${d.kind === 'none' ? 'No mistake: ' : ''}<b>${esc(d.how)}</b>${
      real ? ` <span class="dim">(really <span lang="ar" dir="rtl">${esc(real)}</span>)</span>` : ''}</p>
    <div class="row center">
      <button id="rec" class="rec" onclick="toggle()">● record</button>
      <button id="save" class="main" onclick="save()" disabled>save and next</button>
      <button onclick="at++; show()">skip</button>
      <button onclick="at = Math.max(0, at - 1); show()">back</button></div>
    <div class="row center" id="play"></div>
    <p class="how err" id="msg"></p></div>`;
}
async function toggle() {
  if (media && media.state === 'recording') { media.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: false, noiseSuppression: false } });
    const parts = []; media = new MediaRecorder(stream);
    media.ondataavailable = (e) => parts.push(e.data);
    media.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      blob = new Blob(parts, { type: media.mimeType });
      $('rec').textContent = '● record again'; $('save').disabled = false;
      $('play').innerHTML = `<audio controls src="${URL.createObjectURL(blob)}"></audio>
        <div id="heard" class="dim" style="width:100%;text-align:center">asking the model…</div>`;
      ask(blob);
    };
    media.start(); $('rec').textContent = '■ stop'; $('save').disabled = true;
  } catch (e) { $('msg').textContent = 'microphone: ' + e.message; }
}
async function ask(take) {
  let html;
  try {
    const d = await api('/api/drill/listen?id=' + encodeURIComponent(list[at].id),
                        { method: 'POST', body: take });
    const asked = d.words.filter((w) => w.asked);
    const trouble = d.words.filter((w) => (w.trouble || []).length);
    const line = (name, w, key) => `<div>${name}: <span class="chip">${
      esc(w[key]) || '(nothing)'}</span> ${w[key + '_heard_it']
      ? '<b style="color:var(--ok)">\u2713 heard your mistake</b>'
      : 'did not hear it'}</div>`;
    html = (list[at].blind && asked.length ? `<p class="dim">The model's answer for the
        red word is hidden, so it cannot sway you. Listen: did you say it as shown?</p>` : '')
      + (list[at].blind ? [] : asked).map((w) => `<p><b>The red word</b><br>asked for:
      <span class="chip">${esc(w.wanted)}</span>${
      line('heard', w, 'main')}</p>`).join('')
      + `<p><b>${asked.length ? 'The other words' : 'The words'}</b><br>${
      trouble.length ? trouble.map((w) => `<span class="ar err" style="font-size:1.4rem">${
        esc(w.text)}</span> ${esc(w.trouble.join('; '))}<br><span class="chip">${
        esc(w.main) || '(nothing)'}</span>`).join('<br>')
        + '<br>Listen to these. If you did slip, record again.'
      : '<span style="color:var(--ok)">\u2713 nothing wrong heard</span>'}</p>`
      + (asked.length && !list[at].blind ? `<p>For the red word, trust your own ear. If you said it as
        asked, save it even when the model did not hear it: that is what we are
        testing.</p>` : '');
  } catch (e) { html = `<span class="err">${esc(e.message)}</span>`; }
  // A newer take may have been made while this one was being read.
  if (take === blob && $('heard')) $('heard').innerHTML = html;
}
async function save() {
  if (!blob) return;
  $('save').disabled = true;
  try {
    await api('/api/drill?id=' + encodeURIComponent(list[at].id),
              { method: 'POST', body: blob });
    list[at].done = true;
    // On to the next one not recorded, not merely the next: after going back
    // for a skipped one, what follows it has been done already.
    do at++; while (at < list.length && list[at].done);
    show();
  } catch (e) { $('msg').textContent = e.message; $('save').disabled = false; }
}
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && $('rec')) { e.preventDefault(); toggle(); }
});
start().catch((e) => { $('now').innerHTML = `<p class="err">${esc(e.message)}</p>`; });
</script></body></html>"""

ANNOTATE_PAGE = _HEAD + r"""
<h1>What did you really say?</h1>
<p class="dim">Listen, click a word you said wrong, click the sound, and choose
what you said instead. Red is a mistake. Then save. Some are filled in from the
notes you wrote; check them before saving.</p>
<div id="list"></div>
<script>
const LETTER = __LETTERS__;
const VOWEL = { 'a': 'a \u2014 fatha', 'i': 'i \u2014 kasra', 'u': 'u \u2014 damma',
  'a:': 'a: \u2014 long aa', 'i:': 'i: \u2014 long ii', 'u:': 'u: \u2014 long uu',
  '\u025b:': '\u025b: \u2014 Warsh tilted e' };
let recs = [], open = {};
function label(t) {
  const half = t.length / 2;
  const one = t.length > 1 && t.slice(0, half) === t.slice(half) ? t.slice(0, half) : t;
  return LETTER[one] ? `${t} ${LETTER[one]}${one !== t ? '\u0651' : ''}` : t;
}
function options(from, to) {
  const all = [...Object.entries(VOWEL),
    ...Object.entries(LETTER).map(([p, l]) => [p, `${p} \u2014 ${l}`]),
    ...Object.entries(LETTER).map(([p, l]) => [p + p, `${p + p} \u2014 ${l}\u0651`])];
  return `<option value="=">said correctly</option>
    <option value="" ${to === '' ? 'selected' : ''}>left it out</option>`
    + all.filter(([p]) => p !== from).map(([p, l]) =>
      `<option value="${p}" ${to === p ? 'selected' : ''}>${l}</option>`).join('');
}
const opAt = (r, ref, i) => r.ops.find((o) => o.ref === ref && o.i === i);
function card(r, n) {
  const w = r.words.find((x) => x.ref === open[r.id]);
  const wrong = new Set(r.ops.map((o) => o.ref));
  return `<div class="card ${r.confirmed ? 'done' : ''}">
    <div class="dim">${n + 1}. ayah ${esc(r.ref)} &middot; ${r.confirmed ? 'saved'
      : r.ops.length ? 'filled in from your note, not saved yet' : 'not marked yet'}
      ${r.note ? `<br>your note: <span dir="auto">${esc(r.note)}</span>` : ''}</div>
    <div class="row"><audio controls preload="none" src="/api/audio?id=${r.id}"></audio></div>
    <div class="ar" lang="ar">${r.words.map((x) => `<button class="${
      wrong.has(x.ref) ? 'bad' : ''} ${x.ref === open[r.id] ? 'on' : ''}"
      onclick="pick('${r.id}','${x.ref}')">${esc(x.text)}</button>`).join(' ')}</div>
    ${w ? `<div class="row center">${w.tokens.map((t, i) => {
      const o = opAt(r, w.ref, i);
      return `<label class="dim" style="text-align:center"><span class="chip">${
        esc(label(t))}</span><br><select class="chip ${o ? 'bad' : ''}"
        onchange="mark('${r.id}','${w.ref}',${i},this.value)">${
        options(t, o ? o.to : null)}</select></label>`; }).join('')}</div>` : ''}
    ${r.ops.length ? `<p class="how">${r.ops.map((o) => {
      const x = r.words.find((y) => y.ref === o.ref);
      return `<span lang="ar" dir="rtl">${esc(x.text)}</span>: said <b>${
        esc(o.to ? label(o.to) : 'nothing')}</b> instead of <b>${esc(label(o.from))}</b>`;
      }).join('<br>')}</p>` : ''}
    <div class="row">
      <button class="main" onclick="save('${r.id}')" ${r.ops.length ? '' : 'disabled'}>save these mistakes</button>
      <button onclick="allRight('${r.id}')">I read it all correctly</button>
      <span id="m${r.id}" class="dim"></span></div></div>`;
}
const find = (id) => recs.find((r) => r.id === id);
function draw() {
  // Redrawing would cut off a clip that is playing, so only its card changes.
  recs.forEach((r, n) => {
    let box = $('c' + r.id);
    if (!box) { box = document.createElement('div'); box.id = 'c' + r.id;
                $('list').appendChild(box); }
    const html = card(r, n);
    if (box._html === html) return;
    const old = box.querySelector('audio');
    box.innerHTML = html; box._html = html;
    if (old) box.querySelector('audio').replaceWith(old);
  });
}
function pick(id, ref) { open[id] = open[id] === ref ? null : ref; draw(); }
function mark(id, ref, i, to) {
  const r = find(id);
  r.ops = r.ops.filter((o) => !(o.ref === ref && o.i === i));
  if (to !== '=') r.ops.push({ ref, i, to,
    from: r.words.find((w) => w.ref === ref).tokens[i] });
  r.confirmed = false; draw();
}
async function send(r) {
  try {
    await api('/api/annotate', { method: 'POST',
      body: JSON.stringify({ id: r.id, ops: r.ops }) });
    r.confirmed = true; open[r.id] = null; draw();
  } catch (e) { $('m' + r.id).textContent = e.message; }
}
const save = (id) => send(find(id));
function allRight(id) { const r = find(id); r.ops = []; send(r); }
api('/api/recordings').then((d) => { recs = d.recordings; draw();
  if (!recs.length) $('list').innerHTML = '<p>No recordings saved yet.</p>'; })
  .catch((e) => { $('list').innerHTML = `<p class="err">${esc(e.message)}</p>`; });
</script></body></html>""".replace("__LETTERS__",
                                   json.dumps(LETTER, ensure_ascii=False))
