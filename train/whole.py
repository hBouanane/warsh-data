"""Judge a word whole: does it sound like itself, or like a near mistake?

Written down sound by sound and compared with the text, a correct word with
one unclear letter comes out wrong. Here nothing is written down. For each
word the model is asked how likely the sound of it is to be the word, and how
likely to be the same word with one thing wrong: another vowel, a neighbouring
letter, a doubling lost or added. An unclear sound still fits the right word
best, and passes. How much better the mistake must fit is a setting.
"""

from __future__ import annotations

import collections
from typing import Dict, Iterator, List, Sequence, Set, Tuple

import numpy as np

from live import ctc_score, own_part

LETTERS = [("ð", "d"), ("θ", "t"), ("ð", "z"), ("θ", "s"), ("sˤ", "s"),
           ("dˤ", "d"), ("tˤ", "t"), ("ðˤ", "ð"), ("dˤ", "ðˤ"), ("q", "k"),
           ("ħ", "h"), ("ʕ", "ʔ"), ("x", "ħ"), ("ɣ", "x"), ("s", "z")]
"""Letters one is said for the other."""

VOWELS = [("a", "i", "u"), ("a:", "i:", "u:"), ("aˤ:", "i:", "u:"),
          ("ɛ:", "a:")]

HAMZA = {"a:": "a ʔ", "i:": "i ʔ", "u:": "u ʔ"}
"""Hafs says ``yu'minun`` where Warsh draws the vowel out: ``yuuminun``. Two
sounds are other than they should be, and yet it is one thing."""

FAR = 3.0
"""Nats a sound by which free writing may beat the word before it is taken
for something else altogether, not one near mistake."""


ANOTHER = 8.0
"""Nats by which what was written must fit better, more than for one mistake,
when two letters or more are not the word's: ``3adhiim`` for ``aliim``."""


def confusions(tokens: Sequence[str], doubles: bool = True
               ) -> Dict[str, Set[str]]:
    known, out = set(tokens), collections.defaultdict(set)
    pairs = [(x, y) for a, b in LETTERS for x, y in ((a, b), (a * 2, b * 2))]
    pairs += [(x, y) for g in VOWELS for x in g for y in g if x != y]
    if "ŋ" not in known:       # a beginner's: the hum is their only doubling
        pairs += [("n", "ñ"), ("m", "m̃")]
    if doubles:
        pairs += [(t, t * 2) for t in tokens]
    for a, b in pairs:
        if a in known and b in known:
            out[a].add(b)
            out[b].add(a)
    return out


def near(word: Sequence[str], other: Dict[str, Set[str]]
         ) -> Iterator[Tuple[int, str]]:
    """Each one thing that could be wrong with it: where, and what instead."""
    for i, token in enumerate(word):
        for instead in sorted(other.get(token, ())):
            yield i, instead
        if token in HAMZA and i + 1 < len(word):
            yield i, HAMZA[token]


def one_apart(way: Sequence[str], wrote: Sequence[str]):
    """``(was, is)`` when they differ in one sound, ``–`` where there is none."""
    a, b = list(way), list(wrote)
    if abs(len(a) - len(b)) > 1:
        return None
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return (a[i], b[i]) if i < len(a) and a[i + 1:] == b[i + 1:] else None
    if len(a) > len(b):
        return (a[i], "–") if a[i + 1:] == b[i:] else None
    return ("–", b[i]) if a[i:] == b[i + 1:] else None


def letters_apart(way: Sequence[str], wrote: Sequence[str],
                  glides: bool = False) -> int:
    """How many letters are other, added or lost. Vowels, doubling, the bounce
    and the glides, which may be a vowel badly written, do not count. With
    ``glides`` they do, but for ``w`` beside ``u`` and ``j`` beside ``i``:
    without them ``yaa laytanaa`` and ``yaa waylatanaa`` are the same."""
    def bare(ts):
        out = []
        for i, t in enumerate(ts):
            t = {"ñ": "n", "m̃": "m", "w̃": "w", "j̃": "j", "ŋ": "n"}.get(t, t)
            half = len(t) // 2
            t = t[:half] if half and t[:half] == t[half:] else t
            if t in {"w", "j"}:
                v = "u" if t == "w" else "i"
                if (glides and not (i and ts[i - 1][0] == v)
                        and not (i + 1 < len(ts) and ts[i + 1][0] == v)):
                    out.append(t)
                continue
            if t not in {"|", "Q"} and t[0] not in "aiuɛ":
                out.append(t)
        return out

    a, b = bare(way), bare(wrote)
    row = list(range(len(b) + 1))
    for x in a:
        was, row[0] = row[0], row[0] + 1
        for j, y in enumerate(b, 1):
            was, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1,
                                      was + (x != y))
    return row[-1]


def score(probs: np.ndarray, at: Sequence[int], word: dict,
          ids: Dict[str, int], other: Dict[str, Set[str]]) -> dict:
    """``near``: how much better the likeliest near mistake fits, in nats;
    ``far``: the same of anything at all, for each sound of the word;
    ``missed``: for each rule the word has, how much better it fits without.

    ``probs`` are log probabilities, a row a frame; ``at`` the frame of every
    sound written; ``word`` an entry of ``judge_words``, with the ``rule`` of
    ``simple_words`` when a beginner may say it more than one way.
    """
    if not word["sounds"]:
        return {"near": None, "far": None, "instead": "", "missed": {}}
    first = word["sounds"][0]
    heard, expected = word["heard"].split(), word["expected"].split()
    a, b = own_part(heard, expected)
    if b > a:
        first, heard = first + a, heard[a:b]
    if (len(heard) > 1 and heard[0] == "h" and expected
            and expected[0] != "h" and heard[1] == expected[0]):
        # A breath before the word.
        first, heard = first + 1, heard[1:]
    after = first + len(heard)
    lo = at[first - 1] + 1 if first else 0
    hi = at[after] if after < len(at) else len(probs)
    frames = probs[lo:hi]
    stop = ["|"] if heard and heard[-1] == "|" else []
    expected = [t for t in expected if t != "|"]

    def fits(tokens):
        if word.get("rule"):   # whose ways are with and without it
            return ctc_score(frames, [ids[t] for t in tokens + stop])
        return max(ctc_score(frames, [ids[t] for t in ts + stop])
                   for ts in (tokens, [t for t in tokens if t != "Q"]))

    said = [expected]
    if word.get("rule"):
        from simple import ways

        said = [w for w in ways(expected, word["rule"])
                if all(t in ids for t in w)]
    fit = {tuple(w): fits(w) for w in said}
    right = max(fit.values())
    best, change = -np.inf, None
    for way in [max(said, key=lambda w: fit[tuple(w)])]:
        for i, instead in near(way, other):
            wrong = way[:i] + instead.split() + way[i + 1:]
            if wrong in said or any(t not in ids for t in wrong):
                continue
            now = fits(wrong)
            if now > best:
                best, change = now, (way[i], instead)
    if word.get("rule") or min(letters_apart(w, heard) for w in said) == 1:
        # Any other one letter, if that is what was written: ``near`` knows
        # only those that are often confused, and none left out.
        wrote = [t for t in heard if t != "|"]
        # The bounce goes with its letter: ``matraba`` has lost both of
        # ``maqQraba``, and is one letter other. Alone it is no letter.
        bare = lambda ts: [t for t in ts if t != "Q"]
        one = next(filter(None, (one_apart(bare(w), bare(wrote)) for w in
                                 sorted(said, key=lambda w: -fit[tuple(w)]))),
                   None)
        # A bounce where none is due often stands for a vowel hardly said.
        more = wrote.count("Q") > expected.count("Q")
        if (one and bare(wrote) not in map(bare, said)
                and not (more and "–" in one)):
            now = fits(wrote)
            if now > best:
                best, change = now, one
    free = ctc_score(frames, [ids[t] for t in heard])
    # Two letters other are another word: no near mistake, and yet too little
    # for ``FAR``, which is of every sound, the ones that were right as well.
    # (A letter and a vowel, tried the same way, marked right words too.)
    if ((min(letters_apart(w, heard) for w in said) > 1
         or min(letters_apart(w, heard, True) for w in said) > 1)
            and free - ANOTHER > best):
        best, change = free - ANOTHER, ()
    missed = (rules_missed(frames, expected, word["rule"], stop, ids)
              if word.get("rule") else {})
    return {"missed": missed,
            "near": float(best - right) if change is not None else None,
            "far": float(free - right) / max(1, len(expected)),
            "instead": " → ".join(change) if change else ""}


def rules_missed(logs: np.ndarray, expected: Sequence[str], rule: dict,
                 stop: Sequence[str], ids: Dict[str, int]) -> Dict[str, float]:
    """For each rule the word has, by how many nats it fits better without.
    ``logs`` are its frames, of the sounds that have the rules."""
    from simple import RULES, ways

    said = [w for w in ways(expected, rule) if all(t in ids for t in w)]
    fit = {tuple(w): ctc_score(logs, [ids[t] for t in [*w, *stop]])
           for w in said}
    out = {}
    for name in RULES:
        kept = {tuple(w) for w in ways(expected, rule, [name])}
        left = [v for w, v in fit.items() if w not in kept]
        if left:
            out[name] = float(max(left) - max(v for w, v in fit.items()
                                              if w in kept))
    return out


def judge_tags(letter_logs: np.ndarray, tag_logs: np.ndarray,
               words: Sequence[dict], letters: Sequence[str],
               frame: float = 0.04) -> Tuple[List[dict], List[str]]:
    """``judge`` by a layer of bare letters, and whether each rule was kept by
    the one that names the rules (``TAGS``). Both are log probabilities, a row
    a frame; ``words`` are of ``word_forms``, in all of Warsh's sounds.

    ``missed`` has, for each rule the word has, how much likelier it is, in
    nats, that it was not kept somewhere in it."""
    from ctc_align import align
    from simple import TAG, TAGS, letter_words, letters as bare
    from simple import simple_words, ways

    plain = letter_words(simple_words(words))
    out, heard = judge(letter_logs, plain, letters, frame=frame)
    top = letter_logs.argmax(-1).tolist()
    at = [f for f, t in enumerate(top) if t and (not f or t != top[f - 1])]
    ids = {t: i + 1 for i, t in enumerate(letters)}
    p = np.exp(tag_logs)
    for w, full, mine in zip(out, words, plain):
        w["missed"] = {}
        state = next((k for k, f in mine["forms"].items()
                      if f == w["expected"]), None)
        if not w["sounds"] or state is None:
            continue
        first, after = w["sounds"][0], w["sounds"][-1] + 1
        lo = at[first - 1] + 1 if first else 0
        hi = at[after] if after < len(at) else len(letter_logs)
        part, tags = letter_logs[lo:hi], p[lo:hi]
        sounds = [t for t in full["forms"][state].split() if t != "|"]
        want = w["expected"].split()
        stop = [ids["|"]] if w["heard"].split()[-1:] == ["|"] else []
        fits = lambda ts: ctc_score(part, [ids[t] for t in ts] + stop)
        # Going into the next word shows in the letters themselves.
        kept = {tuple(x) for x in ways(want, mine["rule"], ["idgham"])}
        apart = [x for x in ways(want, mine["rule"])
                 if tuple(x) not in kept and all(t in ids for t in x)]
        if apart:
            w["missed"]["idgham"] = max(map(fits, apart)) - max(
                fits(list(x)) for x in kept)
        where = align(part.astype("f8"), [ids[t] for t in want] + stop)
        if where is None:
            continue
        letter, ends = -1, [*where, len(part)]
        for t in sounds:
            rule = TAG.get(t, "plain")
            if t != "Q":
                letter += 1
            a = where[max(letter, 0)]
            z = max(a + 1, ends[max(letter, 0) + 1])
            if t == "Q":
                yes = float(tags[a:z, 1 + TAGS.index("qalqala")].max())
                no = 1 - yes
            else:
                near = tags[max(0, a - 1):min(z, a + 2)]
                row = near[near[:, 1:].sum(1).argmax()]
                if rule == "plain":
                    if bare([t])[0] not in {"r", "rr", "l", "ll", "a:"}:
                        continue
                    rule, yes, no = ("tafkhim", float(row[1]), float(
                        row[1 + TAGS.index("tafkhim")]))
                else:
                    yes = float(row[1 + TAGS.index(rule)])
                    no = float(row[1:].sum()) - yes
            more = float(np.log(max(no, 1e-6)) - np.log(max(yes, 1e-6)))
            w["missed"][rule] = max(more, w["missed"].get(rule, -np.inf))
    return out, heard


def doubt(scored: dict) -> float:
    """One number to draw the line on; the higher, the surer it is wrong."""
    if scored["far"] is None:
        return 1e9                              # not read
    one = -1e9 if scored["near"] is None else scored["near"]
    return max(one, 4 * (scored["far"] - FAR))


def judge(probs: np.ndarray, words: Sequence[dict], tokens: Sequence[str],
          other: Dict[str, Set[str]] = None, frame: float = 0.02
          ) -> Tuple[List[dict], List[str]]:
    """Every word with its scores, and what the model wrote. ``frame`` is how
    many seconds a row of ``probs`` lasts."""
    from verdict import judge_words

    ids = {t: i + 1 for i, t in enumerate(tokens)}
    other = confusions(tokens) if other is None else other
    heard, at, last = [], [], 0
    for f, t in enumerate(probs.argmax(-1).tolist()):
        if t and t != last:
            heard.append(tokens[t - 1])
            at.append(f)
        last = t
    out = []
    judged = judge_words(words, " ".join(heard), [f * frame for f in at])
    if words and words[0].get("rule"):
        from simple import hand_back

        judged = hand_back(judged, words)
    for given, w in zip(words, judged):
        w["rule"] = given.get("rule")
        s = score(probs, at, w, ids, other)
        out.append({**w, **s, "doubt": doubt(s)})
    return out, heard


LINES = {"big": (0.0, -2.4, -5.4), "small": (6.0, 1.2, -2.0),
         "live": (6.5, 4.0, -2.5)}
"""Where ``doubt`` becomes a mark, for a beginner, normally and strictly. Set
on one reciter's recordings, 249 words said right and 55 said wrong: of the
right ones about 0, 6 and 25 are marked by the big model and 3, 12 and 30 by
the small one. "live" is
for the page that marks words as they are said, by step 3,000 of the full run
begun from a pretrained model: 2, 5 and 20 of the right ones marked, and 41,
48 and 51 of the wrong. Of 1,179 right words of two reciters it had not
learned from, it marks 0.3%, 0.8% and 5%."""


def shown(name: str, kind: str, judged: Sequence[dict]) -> dict:
    keep = ("text", "ref", "expected", "heard", "instead", "doubt", "far",
            "missed",
            "verdict", "start", "end")
    return {"name": name, "lines": LINES[kind],
            "words": [{k: w.get(k) for k in keep} for w in judged]}


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whole-word check</title><style>
body{font:16px/1.5 system-ui;max-width:900px;margin:0 auto;padding:20px 16px;background:#fafaf8;color:#222}
h1{font-size:22px;margin:0}h2{font-size:16px;margin:22px 0 6px}.s{color:#666;font-size:14px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0}
select,input,button{font:inherit;padding:7px 10px;border:1px solid #bbb;border-radius:6px;background:#fff}input[type=number]{width:70px}
button{cursor:pointer}#go{background:#17692f;color:#fff;border-color:#17692f;min-width:110px}#go.on{background:#b3261e;border-color:#b3261e}button:disabled{opacity:.5}
.how label{border:1px solid #bbb;border-radius:6px;padding:6px 12px;cursor:pointer;background:#fff}.how input{margin:0 6px 0 0}
.t{font:30px/2.1 "Amiri Quran","Amiri","Scheherazade New","Traditional Arabic",serif;background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 20px}
.w{border-radius:6px;padding:0 3px;border-bottom:3px solid transparent;cursor:pointer}.bad{color:#b3261e;border-color:#b3261e;background:#fdecea}.none{color:#999;border-bottom:3px dashed #bbb}
.old{text-decoration:underline dotted #d99a1c 3px;text-underline-offset:12px}li{margin:4px 0}bdi{font:22px "Amiri","Traditional Arabic",serif}audio{height:36px}</style>
<h1>Whole-word check</h1>
<div class="s">Each word is judged whole: does it sound more like itself, or like the same word with one mistake? Nothing is saved or sent anywhere.</div>
<div class="bar"><label>Surah <select id="surah"></select></label><label>from ayah <input id="from" type="number" min="1" value="1"></label>
<label>to <input id="to" type="number" min="1" value="1"></label><button id="go">Record</button><span id="play"></span><span class="s" id="status" role="status"></span></div>
<div class="bar how"><span>How strict:</span><label><input type="radio" name="h" value="0" checked>Beginner</label><label><input type="radio" name="h" value="1">Normal</label><label><input type="radio" name="h" value="2">Strict</label>
<label><input type="checkbox" id="old">Also show the old way</label></div>
<div class="t" id="text" dir="rtl" lang="ar"></div><div id="out"></div><script>
const $=i=>document.getElementById(i),esc=t=>String(t??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let S=[],rec=null,got=null,asked='',n=0;
const ref=()=>`${$('surah').value}:${$('from').value||1}-${$('surah').value}:${$('to').value||1}`;
const body=(ws,f)=>ws.map((w,i)=>{const a=r=>String(r).split(':').slice(0,2).join(':');return f(w,i)+(i==ws.length-1||a(ws[i+1].ref)!=a(w.ref)?` <span class="s">﴿${a(w.ref).split(':')[1]}﴾</span> `:' ')}).join('');
async function show(){const k=++n;got=null;$('out').innerHTML='';const d=await(await fetch('/api/text?ref='+encodeURIComponent(ref()))).json();if(k!=n)return;
 $('text').innerHTML=d.error?esc(d.error):body(d.items,w=>`<span>${esc(w.text)}</span>`);$('text').hidden=false}
function draw(){if(!got)return;const h=+document.querySelector('[name=h]:checked').value,old=$('old').checked;$('text').hidden=true;
 $('out').innerHTML=got.models.map((m,j)=>{const bad=w=>w.doubt>m.lines[h],read=w=>w.heard;const list=m.words.filter(bad);
 return `<h2>${esc(m.name)}: ${list.length?list.length+' to check':'all right'}</h2><div class="t" dir="rtl" lang="ar">`+body(m.words,(w,i)=>`<span class="w ${!read(w)?'none':bad(w)?'bad':''} ${old&&w.verdict!='ok'?'old':''}" data-j="${j}" data-i="${i}">${esc(w.text)}</span>`)+'</div><ul>'
 +list.map(w=>`<li><bdi>${esc(w.text)}</bdi> ${!read(w)?'was not heard':(w.instead&&w.far<3?`sounds more like <b dir="ltr">${esc(w.instead)}</b>`:'sounds like something else')} <span class="s" dir="ltr">heard ${esc(w.heard)||'nothing'} · expected ${esc(w.expected)} · doubt ${w.doubt>1e6?'–':w.doubt.toFixed(1)} (marked over ${m.lines[h]})</span></li>`).join('')+'</ul>'}).join('')
 +(old?'<div class="s">Dotted underline: what the old letter-by-letter way marks.</div>':'')+'<div class="s">Click a word to hear it.</div>';
 document.querySelectorAll('.w').forEach(e=>e.onclick=()=>{const w=got.models[e.dataset.j].words[e.dataset.i];if(w.end)new Audio(`/api/slice?start=${w.start}&end=${w.end}`).play()})}
async function send(blob,at){$('status').textContent='Listening to it…';$('go').disabled=true;try{const r=await(await fetch('/api/whole?ref='+encodeURIComponent(at),{method:'POST',body:blob})).json();if(r.error)throw r.error;got=r;draw();$('status').textContent=r.seconds+' s'}
 catch(e){$('status').textContent='Could not check it: '+(e.message||e)}$('go').disabled=false}
$('go').onclick=async()=>{if(rec){rec.stop();return}try{const mic=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:true}}),parts=[];
 asked=ref();rec=new MediaRecorder(mic);rec.ondataavailable=e=>parts.push(e.data);rec.onstop=()=>{mic.getTracks().forEach(t=>t.stop());const b=new Blob(parts,{type:rec.mimeType});rec=null;$('go').textContent='Record';$('go').className='';
 $('play').innerHTML=`<audio controls src="${URL.createObjectURL(b)}"></audio>`;send(b,asked)};rec.start();$('text').hidden=false;$('out').innerHTML='';got=null;$('go').textContent='Stop';$('go').className='on';$('status').textContent='Recording…'}
 catch(e){rec=null;$('status').textContent='No microphone: '+(e.message||e)}};
document.querySelectorAll('[name=h],#old').forEach(e=>e.onchange=draw);
$('surah').onchange=()=>{$('from').value=1;$('to').value=1;const s=S.find(x=>x.n==$('surah').value);$('from').max=$('to').max=s.verses;show()};
$('from').onchange=()=>{if(+$('to').value<+$('from').value)$('to').value=$('from').value;show()};$('to').onchange=show;
fetch('/api/surahs').then(r=>r.json()).then(d=>{S=d;$('surah').innerHTML=d.map(s=>`<option value="${s.n}">${s.n}. ${esc(s.opening)}</option>`).join('');$('surah').value=1;$('to').value=7;show()});
</script></html>"""
