"""Ordinary recitations, kept to test the models on.

Everything else recorded here was read with care, an ayah at a time, and the
models did well on it and badly on somebody simply reciting. So: a passage, a
microphone, and afterwards the reciter clicks the words they know they said
wrong. No model listens, or its opinion would creep into the answers.

    python train/natural.py            http://127.0.0.1:8902

Kept in out/natural, which git ignores. Nothing leaves this machine.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

PASSAGES = ["1:1-1:7", "2:1-2:5", "2:16-2:18", "2:49-2:51", "2:55-2:57",
            "3:73-3:75", "4:49-4:51", "77:29-77:34", "83:1-83:6",
            "93:1-93:11", "91:1-91:10", "112:1-112:4", "113:1-113:5",
            "114:1-114:6"]
"""Well known ones, and ones with ظ or imala, which need more examples."""

ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9]{3}")
KINDS = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a"}
_LOCK = threading.Lock()


class Kept:
    """The recordings and what was said of them, one JSON file each."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def add(self, sound: bytes, ref: str, who: str, kind: str) -> dict:
        now = datetime.datetime.now()
        with _LOCK:
            name = now.strftime("%Y%m%d-%H%M%S-%f")[:-3]
            while self._note(name).exists():
                now += datetime.timedelta(milliseconds=1)
                name = now.strftime("%Y%m%d-%H%M%S-%f")[:-3]
            audio = f"{name}.{KINDS.get(kind.split(';')[0], 'webm')}"
            (self.folder / audio).write_bytes(sound)
            return self._write({"id": name, "audio": audio, "ref": ref,
                                "who": who, "wrong": None, "note": ""})

    def mark(self, name: str, wrong: Sequence[str], note: str) -> dict:
        """``wrong``: the words said wrong; empty when all was right."""
        with _LOCK:
            row = self.get(name)
            row.update(wrong=sorted(set(map(str, wrong))), note=str(note))
            return self._write(row)

    def get(self, name: str) -> dict:
        if not ID.fullmatch(name):
            raise ValueError("no such recording")
        return json.loads(self._note(name).read_text("utf-8"))

    def all(self) -> List[dict]:
        return [json.loads(p.read_text("utf-8"))
                for p in sorted(self.folder.glob("*.json"), reverse=True)]

    def _note(self, name: str) -> Path:
        return self.folder / f"{name}.json"

    def _write(self, row: dict) -> dict:
        part = self._note(row["id"]).with_suffix(".part")
        part.write_text(json.dumps(row, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        part.replace(self._note(row["id"]))
        return row


def handler(kept: Kept):
    import ui

    forms = threading.Lock()                # the phonemiser takes one at a time

    def words(ref: str) -> List[Dict[str, str]]:
        with forms:
            return [{"ref": w["ref"], "text": w["text"]}
                    for w in ui.expected_for(ref)]

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, kind: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, make) -> None:
            try:
                out, code = make(), 200
            except Exception as e:
                out, code = {"error": f"{type(e).__name__}: {e}"}, 400
            self._send(json.dumps(out, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", code)

        def _ours(self) -> bool:
            """Not another site's page, writing here behind the reader."""
            origin = self.headers.get("Origin")
            return origin is None or origin == f"http://{self.headers['Host']}"

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/start":
                self._json(lambda: {"surahs": ui.surah_list(),
                                    "passages": PASSAGES,
                                    "kept": kept.all()})
            elif url.path == "/api/text":
                self._json(lambda: words(q["ref"]))
            elif url.path == "/api/audio":
                try:
                    row = kept.get(q["id"])
                    sound = (kept.folder / row["audio"]).read_bytes()
                except (KeyError, ValueError, OSError):
                    self._send(b"", "text/plain", 404)
                    return
                end = row["audio"].rsplit(".", 1)[-1]
                self._send(sound, {"wav": "audio/wav", "ogg": "audio/ogg",
                                   "m4a": "audio/mp4"}.get(end, "audio/webm"))
            else:
                self._send(b"", "text/plain", 404)

        def do_POST(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self._ours():
                self._send(b"", "text/plain", 403)
            elif url.path == "/api/keep":
                def make():
                    if not body:
                        raise ValueError("the recording is empty")
                    words(q["ref"])                       # a real passage
                    return kept.add(body, q["ref"], q.get("who", ""),
                                    self.headers.get("Content-Type", ""))
                self._json(make)
            elif url.path == "/api/mark":
                def make():
                    d = json.loads(body)
                    return kept.mark(d["id"], d["wrong"], d.get("note", ""))
                self._json(make)
            else:
                self._send(b"", "text/plain", 404)

    return Page


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Recite normally</title><style>
body{font:16px/1.5 system-ui;max-width:820px;margin:0 auto;padding:24px 16px 60px;background:#f5f8f7;color:#16302e}
h1{font-size:24px;margin:0}h2{font-size:17px;margin:30px 0 8px}.s{color:#5a706d;font-size:14px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0}
select,input,button{font:inherit;color:inherit;padding:8px 12px;border:1px solid #bcd0cc;border-radius:12px;background:#fff}select{max-width:230px}input[type=number]{width:64px}
button{cursor:pointer}button:disabled{opacity:.5;cursor:default}.main{background:#0f5c56;border-color:#0f5c56;color:#fff}.on{background:#a8322a;border-color:#a8322a}
.t{font:32px/2.1 "Amiri Quran","Amiri","Scheherazade New","Traditional Arabic",serif;background:#fff;border-radius:18px;padding:14px 24px;box-shadow:0 1px 4px #0f5c5622}
.w{border:0;background:none;font:inherit;padding:0 4px;border-radius:8px;cursor:default}.can .w{cursor:pointer}.can .w:hover{background:#e3efec}.w.bad,.can .w.bad{background:#fbe5e2;color:#a8322a}
.a{color:#8aa09c;font-size:18px}audio{height:38px;max-width:100%}#note{flex:1;min-width:200px}
ul{list-style:none;padding:0}li{display:flex;gap:12px;align-items:center;background:#fff;border-radius:12px;padding:8px 14px;margin:6px 0}li span:first-child{flex:1}[hidden]{display:none!important}</style>
<h1>Recite normally</h1><div class="s">Recite the way you usually do. Don't make mistakes on purpose and don't slow down. Recordings stay on this computer.</div>
<div class="bar"><label>Passage <select id="pick"></select></label><label>Surah <select id="surah"></select></label>
<label>ayah <input id="from" type="number" min="1"></label><label>to <input id="to" type="number" min="1"></label></div>
<div class="bar"><label>Who is reciting <input id="who" value="me" maxlength="30" size="10"></label></div>
<div class="t" id="text" dir="rtl" lang="ar"></div>
<div class="bar"><button id="go" class="main">Record</button><span class="s" id="status" role="status"></span></div>
<div id="after" hidden><div class="bar"><audio id="play" controls></audio></div>
<div>Listen back and click each word you said wrong. If you aren't sure about a word, write it in the note.</div>
<div class="bar"><input id="note" placeholder="Note (optional), e.g. word 3: I said ذ instead of ظ"></div>
<div class="bar"><button id="right" class="main">I said it all correctly</button><button id="save" class="main" hidden></button><button id="later">Decide later</button></div></div>
<h2>Saved <span class="s" id="count"></span></h2><ul id="list"></ul><script>
const $=i=>document.getElementById(i),esc=t=>String(t??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let S=[],P=[],K=[],W=[],rec=null,mic=null,now=null,bad=new Set(),turn=0,clock=0,dirty=false;
const ref=()=>`${$('surah').value}:${$('from').value||1}-${$('surah').value}:${$('to').value||1}`;
const name=r=>{const[a,b]=r.split('-').map(x=>x.split(':'));const s=S.find(x=>x.n==a[0]);return `${a[0]}. ${s?s.opening:''} · ${a[1]}–${b[1]}`};
const say=t=>$('status').textContent=t;
async function ask(path,o){const r=await(await fetch(path,o)).json();if(r.error)throw Error(r.error);return r}
function draw(){let out='';W.forEach((w,i)=>{const v=w.ref.split(':')[1];out+=`<button class="w ${bad.has(w.ref)?'bad':''}" data-r="${w.ref}" ${now?'':'disabled style="color:inherit;opacity:1"'} aria-pressed="${bad.has(w.ref)}">${esc(w.text)}</button> `;
 if(i==W.length-1||W[i+1].ref.split(':')[1]!=v)out+=`<span class="a">﴿${v}﴾</span> `});$('text').innerHTML=out;$('text').classList.toggle('can',!!now);
 $('after').hidden=!now;$('right').hidden=bad.size>0;$('save').hidden=!bad.size;$('save').textContent=`Save: ${bad.size} word${bad.size>1?'s':''} wrong`;
 document.querySelectorAll('.w').forEach(e=>e.onclick=()=>{const r=e.dataset.r;bad.has(r)?bad.delete(r):bad.add(r);dirty=true;draw()})}
function lock(v){['pick','surah','from','to','who'].forEach(i=>$(i).disabled=v)}
async function show(r){const k=++turn;$('go').disabled=true;say('Loading the text…');try{const w=await ask('/api/text?ref='+encodeURIComponent(r));if(k!=turn)return false;W=w;draw();say('');$('go').disabled=false;return true}
 catch(e){if(k==turn){W=[];$('text').textContent='';say('No such passage')}return false}}
function set(r){const[a,b]=r.split('-').map(x=>x.split(':'));$('surah').value=a[0];$('from').value=a[1];$('to').value=b[1];$('from').max=$('to').max=(S.find(x=>x.n==a[0])||{}).verses||300}
function close(){now=null;bad=new Set();dirty=false;$('note').value='';$('play').pause();$('play').removeAttribute('src');lock(false);$('go').textContent='Record';draw()}
function list(){$('count').textContent=K.length?`· ${K.length}, ${K.filter(k=>k.wrong===null).length} to mark`:'· none yet';$('list').innerHTML=K.map(k=>`<li><span>${esc(name(k.ref))} <span class="s">${esc(k.who)}</span></span><span class="s">${k.wrong===null?'to mark':k.wrong.length?k.wrong.length+' wrong':'all correct'}</span><button data-id="${k.id}">${k.wrong===null?'Mark':'Change'}</button></li>`).join('');
 document.querySelectorAll('#list button').forEach(e=>e.onclick=()=>open_(K.find(k=>k.id==e.dataset.id)))}
async function open_(k){if(rec||(dirty&&!confirm('Leave the marks you have not saved?')))return;now=null;bad=new Set();set(k.ref);lock(true);if(!await show(k.ref)){lock(false);return}now=k;bad=new Set(k.wrong||[]);dirty=false;$('note').value=k.note||'';$('play').src='/api/audio?id='+k.id;$('go').textContent='New recording';draw();scrollTo({top:0,behavior:'smooth'})}
async function start(){if(now){if(dirty&&!confirm('Leave the marks you have not saved?'))return;close();return}
 $('go').disabled=true;try{mic=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:true}});const parts=[],at=ref(),who=$('who').value.trim();
 rec=new MediaRecorder(mic,{audioBitsPerSecond:128000});rec.ondataavailable=e=>parts.push(e.data);rec.onstop=()=>keep(new Blob(parts,{type:rec.mimeType}),at,who);rec.start();lock(true);const t=Date.now();say('Recording');clock=setInterval(()=>say('Recording · '+Math.round((Date.now()-t)/1000)+' s'),500);$('go').textContent='Stop';$('go').classList.add('on')}
 catch(e){rec=null;mic&&mic.getTracks().forEach(t=>t.stop());say('No microphone: '+(e.message||e))}$('go').disabled=false}
async function keep(blob,at,who){clearInterval(clock);mic.getTracks().forEach(t=>t.stop());$('go').disabled=true;$('go').classList.remove('on');say('Saving…');
 for(;;){try{const k=await ask(`/api/keep?ref=${encodeURIComponent(at)}&who=${encodeURIComponent(who)}`,{method:'POST',headers:{'Content-Type':blob.type},body:blob});rec=null;K.unshift(k);list();await open_(k);say('Saved');break}
 catch(e){if(!confirm('It was not saved: '+(e.message||e)+'\nTry again? Cancel throws the recording away.')){rec=null;close();say('Not saved');break}}}$('go').disabled=false}
async function mark(){try{const k=await ask('/api/mark',{method:'POST',body:JSON.stringify({id:now.id,wrong:[...bad],note:$('note').value})});K=K.map(x=>x.id==k.id?k:x);list();close();say('Saved. Thank you!');const i=P.indexOf(k.ref),n=P.find((p,j)=>j>i&&!K.some(x=>x.ref==p));if(i>=0&&n){$('pick').value=n;set(n);await show(n)}}
 catch(e){say('Not saved: '+(e.message||e))}}
$('go').onclick=()=>rec?rec.stop():start();$('right').onclick=$('save').onclick=mark;$('later').onclick=()=>{if(!dirty||confirm('Leave the marks you have not saved?'))close()};$('note').oninput=()=>dirty=true;
$('pick').onchange=()=>{if($('pick').value){set($('pick').value);show(ref())}};
$('surah').onchange=()=>{const s=S.find(x=>x.n==$('surah').value);set(`${s.n}:1-${s.n}:${Math.min(5,s.verses)}`);$('pick').value='';show(ref())};
$('from').onchange=()=>{if(+$('to').value<+$('from').value)$('to').value=$('from').value;$('pick').value='';show(ref())};$('to').onchange=()=>{if(+$('to').value<+$('from').value)$('from').value=$('to').value;$('pick').value='';show(ref())};
$('who').onchange=()=>localStorage.who=$('who').value;if(localStorage.who)$('who').value=localStorage.who;
onbeforeunload=e=>{if(rec||dirty)e.preventDefault()};
ask('/api/start').then(d=>{S=d.surahs;P=d.passages;K=d.kept;$('surah').innerHTML=S.map(s=>`<option value="${s.n}">${s.n}. ${esc(s.opening)}</option>`).join('');$('pick').innerHTML='<option value="">Choose my own</option>'+P.map(p=>`<option value="${p}">${esc(name(p))}</option>`).join('');const p=P.find(p=>!K.some(k=>k.ref==p))||P[0];$('pick').value=p;set(p);list();show(p)}).catch(e=>say('Could not load: '+e.message));
</script></html>"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", default="out/natural")
    parser.add_argument("--port", type=int, default=8902)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 handler(Kept(Path(args.folder))))
    print(f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
