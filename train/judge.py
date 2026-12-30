"""Read an ayah right and wrong, see what each model wrote, say if it is true.

For one sound at a time: here ``ð``, which every model has been seen to write
where ``d`` was said. Whether that is only in ``alladhi`` and ``alladhina``,
which hold a quarter of all there are, decides what has to be done about it,
so the ayat come in two groups. Each is read twice, once as it is and once
with the other sound, in an order that mixes them.
"""

from __future__ import annotations

import difflib
import random
from typing import Dict, List, Sequence

import drills
from train_student import heard_at

ALLADHI = ["87:2:1", "87:3:1", "96:4:1", "1:6:2", "104:2:1", "70:26:1"]
OTHER = ["80:12:3", "74:53:3", "81:26:2", "69:45:1", "81:17:2", "77:18:1",
         "75:31:2", "92:9:1", "69:48:2"]


def prompts(word_forms, seed: int = 3) -> List[dict]:
    out = []
    for group, refs in (("alladhi", ALLADHI), ("other", OTHER)):
        for ref in refs:
            ayah = ref.rsplit(":", 1)[0]
            words = word_forms(ayah)
            base = drills.base_words(words)
            k = next(i for i, w in enumerate(words) if w["ref"] == ref)
            hit = drills._swap_letter(words[k], "ð", "d")
            if hit is None:
                raise ValueError(f"no single ð in {ref}")
            have, to, shown, _ = hit
            spot = {"ref": ref, "i": base[k]["tokens"].index(have)}
            for wrong in (False, True):
                out.append({
                    "id": f"{ref}/{'d' if wrong else 'right'}", "ref": ayah,
                    "group": group, "wrong": wrong, "spot": spot,
                    "said": to if wrong else have, "right": have,
                    "words": [{"ref": w["ref"], "text": w["text"]}
                              for w in base],
                    "shown": {ref: shown if wrong else words[k]["text"]},
                    "ops": [{**spot, "from": have, "to": to}] if wrong else []})
    random.Random(seed).shuffle(out)
    return out


def reference(prompt: dict, words) -> List[dict]:
    """Each word as the Qur'an has it, and as it was asked to be said."""
    out = []
    for w in drills.base_words(words):
        ops = [o for o in prompt["ops"] if o["ref"] == w["ref"]]
        out.append({"text": prompt["shown"].get(w["ref"], w["text"]),
                    "quran": w["tokens"],
                    "asked": drills.with_ops(w["tokens"], ops)})
    return out


def marked(want: Sequence[str], got: Sequence[str]) -> List[list]:
    """``[sound, how it differs]`` in order: "" where it does not, "wrong",
    or "missing" for one that was wanted and not written."""
    out = []
    for op, a, b, c, d in difflib.SequenceMatcher(
            None, want, got, autojunk=False).get_opcodes():
        out += [[t, "" if op == "equal" else "wrong"] for t in got[c:d]]
        if op == "delete":
            out += [[t, "missing"] for t in want[a:b]]
    return out


def wrote(prompt: dict, words, heard: str, judge) -> Dict[str, object]:
    """What a model wrote: all of it, word by word against what was asked,
    and for the sound this is about."""
    judged = judge(words, heard)
    whole = {"all": heard, "words": [
        marked(drills.with_ops(w["expected"].split(), [
            o for o in prompt["ops"] if o["ref"] == r["ref"]]),
            [t for t in w["heard"].split() if t != "|"])
        for w, r in zip(judged, words)]}
    word = next(w for w, r in zip(judged, words)
                if r["ref"] == prompt["spot"]["ref"])
    want = drills.with_ops(word["expected"].split(), prompt["ops"])
    at = [i for i, t in enumerate(want) if t == prompt["said"]]
    if not at:
        return {"word": word["heard"], "sound": "", **whole}
    i = min(at, key=lambda i: abs(i - prompt["spot"]["i"]))
    return {"word": word["heard"],
            "sound": heard_at(want, word["heard"].split(), i) or "",
            **whole}


class Small:
    """A phone model, read as the large ones are."""

    def __init__(self, folder: str) -> None:
        import json
        from pathlib import Path

        import student

        self.name = "small " + Path(folder).name.replace("student-", "")
        self.model = student.load(folder)
        self.vocab = json.loads((Path(folder) / "vocab.json").read_text(
            encoding="utf-8"))

    def log_probs(self, wave):
        """What it makes of each 40 ms, ``[frames, sounds]``."""
        import numpy as np
        import torch

        # It may not look ahead, so it is given some quiet to end on.
        quiet = np.random.default_rng(0).standard_normal(12800) * 1e-4
        wave = np.concatenate([wave, quiet]).astype("f4")
        wave = wave[:len(wave) // 640 * 640]
        with torch.no_grad():
            return self.model(torch.from_numpy(wave)[None])[0].log_softmax(
                -1).numpy()

    def read(self, wave) -> str:
        ids = self.log_probs(wave).argmax(-1).tolist()
        return " ".join(self.vocab[t - 1] for k, t in enumerate(ids)
                        if t and (not k or t != ids[k - 1]))


def table(prompts_: Sequence[dict], notes: Dict[str, dict]) -> List[dict]:
    """How often each model was true, for each group, read right and wrong.
    The last take of a prompt is the one that counts."""
    last = {n["drill"]: n for n in notes.values() if n.get("true")}
    count: Dict[tuple, List[int]] = {}
    for p in prompts_:
        for model, ok in last.get(p["id"], {}).get("true", {}).items():
            row = count.setdefault((model, p["group"], p["wrong"]), [0, 0])
            row[0] += bool(ok)
            row[1] += 1
    return [{"model": m, "group": g, "wrong": w, "true": a, "of": b}
            for (m, g, w), (a, b) in sorted(count.items())]


PAGE = drills._HEAD + r"""
<h1>ذ or د: is the model right?</h1>
<p class="dim">Read the ayah as shown. Then for each model: did it write the
sound <b>you really said</b>? If you slipped, record again.
Space bar starts and stops.</p>
<div class="bar"><i id="bar" style="width:0"></i></div>
<div id="now"></div><div id="table"></div>
<script>
let list = [], at = 0, media = null, blob = null, heard = null, marks = {}, refs = [];
const AR = { 'ð': 'ذ', 'ðð': 'ذّ', 'd': 'د', 'dd': 'دّ' };
const big = (s) => s ? `${AR[s] ? `<span lang="ar" style="font-size:1.7rem">${AR[s]}</span> ` : ''}<span class="chip">${esc(s)}</span>` : 'nothing';
async function load() {
  const d = await api('/api/judge'); list = d.prompts; results(d.table);
  at = list.findIndex((p) => !p.done); if (at < 0) at = list.length; show();
}
function results(rows) {
  if (!rows.length) return;
  const models = [...new Set(rows.map((r) => r.model))];
  const cols = [['alladhi', true, 'الذي, read with د'], ['other', true, 'other words, read with د'],
                ['alladhi', false, 'الذي, read right'], ['other', false, 'other words, read right']];
  $('table').innerHTML = `<div class="card"><b>How often each model was true</b>
    <div style="overflow-x:auto"><table style="width:100%;text-align:left"><tr><th>model</th>${
    cols.map((c) => `<th>${c[2]}</th>`).join('')}</tr>${models.map((m) => `<tr><td>${esc(m)}</td>${
    cols.map((c) => { const r = rows.find((x) => x.model === m && x.group === c[0] && x.wrong === c[1]);
      return `<td>${r ? `${r.true} of ${r.of}` : '-'}</td>`; }).join('')}</tr>`).join('')}</table></div></div>`;
}
function show() {
  blob = heard = null; marks = {};
  const done = list.filter((p) => p.done).length;
  $('bar').style.width = (100 * done / list.length) + '%';
  if (at >= list.length) {
    const left = list.length - done;
    $('now').innerHTML = `<div class="card"><p class="how">${left ? `You skipped ${left}.` : 'All done, thank you.'}</p>${
      left ? '<div class="row center"><button class="main" onclick="load()">do the skipped ones</button></div>' : ''}</div>`;
    return;
  }
  const p = list[at];
  $('now').innerHTML = `<div class="card">
    <div class="dim">${at + 1} of ${list.length} &middot; ${esc(p.ref)} &middot; ${done} saved</div>
    <div class="ar" lang="ar">${p.words.map((w) => p.shown[w.ref]
      ? `<span style="color:var(${p.wrong ? '--bad' : '--ok'})">${esc(p.shown[w.ref])}</span>` : esc(w.text)).join(' ')}</div>
    <p class="how">${p.wrong ? 'Say it <b>wrong</b>: د, not ذ' : 'Read it <b>correctly</b>: ذ'}</p>
    <div class="row center"><button id="rec" class="rec" onclick="toggle()">● record</button>
      <button onclick="at++; show()">skip</button>
      <button onclick="at = Math.max(0, at - 1); show()">back</button></div>
    <div class="row center" id="play"></div><div id="heard"></div>
    <p class="how err" id="msg"></p></div>`;
}
async function toggle() {
  if (media && media.state === 'recording') { media.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: false, noiseSuppression: false } });
    const parts = [], mine = at; media = new MediaRecorder(stream);
    media.ondataavailable = (e) => parts.push(e.data);
    media.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      if (mine !== at) return;                  // they went on meanwhile
      blob = new Blob(parts, { type: media.mimeType }); marks = {}; heard = null;
      $('rec').textContent = '● record again';
      $('play').innerHTML = `<audio controls src="${URL.createObjectURL(blob)}"></audio>`;
      $('heard').innerHTML = '<p class="how dim">asking the models…</p>'; ask(blob);
    };
    media.start(); $('rec').textContent = '■ stop';
  } catch (e) { $('msg').textContent = 'microphone: ' + e.message; }
}
async function ask(take) {
  try {
    const d = await api('/api/judge/listen?id=' + encodeURIComponent(list[at].id), { method: 'POST', body: take });
    if (take !== blob) return;                  // a newer take was made
    heard = d.heard; refs = d.reference; draw();
  } catch (e) { if (take === blob) $('heard').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}
const sounds = (row) => row.map(([t, how]) => how === 'missing'
  ? `<s style="color:var(--bad);opacity:.6">${esc(t)}</s>` : how
  ? `<b style="color:var(--bad)">${esc(t)}</b>` : esc(t)).join(' ') || '<span class="dim">nothing</span>';
function whole() {
  const models = Object.entries(heard), wrong = list[at].wrong;
  const cell = 'style="padding:.35rem .6rem;border-top:1px solid var(--line);font-family:ui-monospace,monospace;white-space:nowrap"';
  return `<div style="overflow-x:auto;margin-top:1rem"><table style="width:100%;border-collapse:collapse;text-align:left">
    <tr class="dim"><th>word</th><th style="padding:0 .6rem">Quran</th>${wrong ? '<th style="padding:0 .6rem">you were asked to say</th>' : ''}${
    models.map(([m]) => `<th style="padding:0 .6rem">${esc(m)}</th>`).join('')}</tr>${
    refs.map((w, i) => `<tr><td lang="ar" dir="rtl" style="font-size:1.4rem;border-top:1px solid var(--line)">${esc(w.text)}</td>
      <td ${cell}>${esc(w.quran.join(' '))}</td>${wrong ? `<td ${cell}>${
        w.asked.map((t, k) => t === w.quran[k] ? esc(t) : `<b style="color:var(--ok)">${esc(t)}</b>`).join(' ')}</td>` : ''}${
      models.map(([, h]) => `<td ${cell}>${sounds(h.words[i] || [])}</td>`).join('')}</tr>`).join('')}</table></div>
    <p class="dim">Red: not what you were ${wrong ? 'asked to say' : 'to read'}. Crossed out: not written at all.</p>
    <details><summary class="dim">exactly what each model wrote, start to end</summary>${
      models.map(([m, h]) => `<p><span class="dim">${esc(m)}</span><br><span class="chip">${esc(h.all) || 'nothing'}</span></p>`).join('')}</details>`;
}
function draw() {
  $('heard').innerHTML = whole() + Object.entries(heard).map(([m, h], n) => `<div class="row center"
    style="border-top:1px solid var(--line);padding-top:.7rem"><span class="dim" style="min-width:11rem">${esc(m)}</span>
    <span>wrote ${big(h.sound)} <span class="dim">in ${esc(h.word) || 'nothing'}</span></span>
    <button onclick="mark(${n},true)" ${marks[m] === true ? 'style="background:var(--ok);color:#fff"' : ''}>✓ True</button>
    <button onclick="mark(${n},false)" ${marks[m] === false ? 'style="background:var(--bad);color:#fff"' : ''}>✗ False</button></div>`).join('')
    + `<div class="row center"><button class="main" id="save" onclick="save()" ${
      Object.keys(marks).length < Object.keys(heard).length ? 'disabled' : ''}>save and next</button></div>`;
}
function mark(n, ok) { marks[Object.keys(heard)[n]] = ok; draw(); }
async function save() {
  $('save').disabled = true;
  try {
    const d = await api('/api/judge/save?id=' + encodeURIComponent(list[at].id) + '&true='
      + encodeURIComponent(JSON.stringify(marks)) + '&heard=' + encodeURIComponent(JSON.stringify(
        Object.fromEntries(Object.entries(heard).map(([m, h]) => [m, { word: h.word, sound: h.sound, all: h.all }])))),
      { method: 'POST', body: blob });
    results(d.table); list[at].done = true;
    do at++; while (at < list.length && list[at].done);
    show();
  } catch (e) { $('msg').textContent = e.message; $('save').disabled = false; }
}
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && $('rec')) { e.preventDefault(); toggle(); } });
load().catch((e) => { $('now').innerHTML = `<p class="err">${esc(e.message)}</p>`; });
</script></body></html>"""
