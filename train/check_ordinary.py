"""Thirty recordings of ordinary people, to say whether what we took them to
have recited is what they did.

    python -X utf8 train/check_ordinary.py --items out/tlog-try/check.json \
        --audio out/tlog-try/flac --port 8903

The answers are kept beside the items, in ``answers.json``.
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Check ordinary recordings</title><style>
body{font:16px/1.5 system-ui;max-width:760px;margin:0 auto;padding:20px 16px;background:#fafaf8;color:#222}
h1{font-size:22px;margin:0}.s{color:#666;font-size:14px}.c{background:#fff;border:1px solid #ddd;border-radius:12px;padding:16px 18px;margin:16px 0}.c.done{border-color:#0f6b62}
.t{font:28px/2 "Amiri Quran","Amiri","Scheherazade New","Traditional Arabic",serif;margin:8px 0}.m{border-bottom:3px solid #b3261e}audio{width:100%}
.q{margin:8px 0;font-weight:600}bdi.a{font:22px "Amiri","Traditional Arabic",serif}.b{display:flex;flex-wrap:wrap;gap:8px}
button{font:inherit;padding:8px 14px;border:1px solid #bbb;border-radius:8px;background:#fff;cursor:pointer}button[aria-pressed=true]{background:#0f6b62;color:#fff;border-color:#0f6b62}
#n{position:sticky;top:0;background:#fafaf8;padding:8px 0}</style>
<h1>Check ordinary recordings</h1><div class="s">Listen, then say whether the text is what the person recited. Some recordings begin or end in the middle of a word; that is fine.</div>
<div id="n" role="status"></div><div id="l"></div><script>
const esc=t=>String(t??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));let I=[],A={};
const Q={label:[['yes','Yes, all of it'],['slip','They made a mistake'],['no','No, other words'],['unsure','Cannot tell']],
teacher:[['yes','Yes, a mistake'],['no','No, they said it right'],['other','Another mistake'],['unsure','Cannot tell']],
dropped:[['yes','Right to drop it'],['no','No, it is good recitation'],['unsure','Cannot tell']]};
const choices=x=>{const k=x.words.filter(w=>w.kind);if(x.by!='teacher'||k.length<2)return Q[x.by].map(([a,t])=>[a,esc(t)]);
return [['yes',k.length==2?'Yes, both':'Yes, all of them'],...k.map((w,i)=>['only:'+i,`Wrong: <bdi class="a">${esc(w.text)}</bdi>`]),['no','No, all said right'],['other','Another mistake'],['unsure','Cannot tell']]};
function count(){document.getElementById('n').textContent=`${I.filter(x=>A[x.id]).length} of ${I.length} answered`}
const on=(id,a)=>{const v=A[id]||'';return a.startsWith('only:')&&v.startsWith('only:')?v.slice(5).split(',').includes(a.slice(5)):v==a};
async function say(id,a,e){
if(a.startsWith('only:')){const n=a.slice(5),v=A[id]||'',h=new Set(v.startsWith('only:')?v.slice(5).split(','):[]);h.has(n)?h.delete(n):h.add(n);if(!h.size)return;a='only:'+[...h].sort().join(',')}
const r=await fetch('/answer',{method:'POST',body:JSON.stringify({id,a})});if(!r.ok){document.getElementById('n').textContent='Not saved: the page has lost its program';return}
A[id]=a;const c=e.closest('.c');c.classList.add('done');c.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',on(id,b.dataset.a)));count()}
fetch('/items').then(r=>r.json()).then(d=>{I=d.items;A=d.answers;document.getElementById('l').innerHTML=I.map((x,i)=>`<div class="c ${A[x.id]?'done':''}"><div class="s">${i+1} · ${esc(x.where)}</div><audio controls preload="none" src="/audio/${x.id}"></audio>
${x.words.length?`<div class="t" dir="rtl" lang="ar">${x.words.map(w=>`<span class="${w.kind?'m':''}">${esc(w.text)}</span>`).join(' ')}</div>`:''}
<div class="q">${x.by=='label'?'Is this what they recited?':x.by=='teacher'?`Is there really a mistake in ${x.words.filter(w=>w.kind).map(w=>`<bdi class="a">${esc(w.text)}</bdi>`).join(' and ')}?`:'Is this one useless?'}</div>
${x.by=='teacher'?`<div class="s" dir="ltr">${x.words.filter(w=>w.kind).map(w=>`the model heard <b>${esc(w.heard)}</b>, the text is <b>${esc(w.expected)}</b>`).join('<br>')}</div>`:x.by=='dropped'?`<div class="s" dir="ltr">the model heard ${esc(x.heard)||'nothing'}</div>`:''}
<div class="b" style="margin-top:8px">${choices(x).map(([a,t])=>`<button data-a="${a}" aria-pressed="${on(x.id,a)}" onclick="say('${x.id}','${a}',this)">${t}</button>`).join('')}</div></div>`).join('');count()})
</script></html>"""


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--port", type=int, default=8903)
    args = parser.parse_args(argv)
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    names, kept = {x["id"] for x in items}, Path(args.items).with_name(
        "answers.json")
    answers = (json.loads(kept.read_text(encoding="utf-8"))
               if kept.exists() else {})

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def give(self, data: bytes, kind: str, code: int = 200) -> None:
            size = len(data)
            # Without ranges a browser cannot go back in what it plays.
            part = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if part and code == 200 and int(part[1]) < size:
                a, b = int(part[1]), min(int(part[2] or size - 1), size - 1)
                data, code = data[a:b + 1], 206
            self.send_response(code)
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            name = self.path.rsplit("/", 1)[-1]
            if self.path == "/":
                self.give(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/items":
                self.give(json.dumps({"items": items, "answers": answers},
                                     ensure_ascii=False).encode(),
                          "application/json")
            elif self.path.startswith("/audio/") and name in names:
                self.give((Path(args.audio) / f"{name}.flac").read_bytes(),
                          "audio/flac")
            else:
                self.give(b"not here", "text/plain", 404)

        def do_POST(self):
            got = json.loads(self.rfile.read(
                int(self.headers["Content-Length"])))
            if got.get("id") not in names:
                return self.give(b"not one of them", "text/plain", 400)
            answers[got["id"]] = str(got["a"])[:20]
            kept.write_text(json.dumps(answers), encoding="utf-8")
            self.give(b"{}", "application/json")

    print(f"http://localhost:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Page).serve_forever()


if __name__ == "__main__":
    main()
