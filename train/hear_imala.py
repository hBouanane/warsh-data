"""A page to hear how each reciter says the long vowel where Warsh leans it.

    python train/hear_imala.py            # then http://localhost:8904

The words lie in ``out/imala/words.json``. What is written there is not shown,
so that it does not lead the ear. Answers go to ``out/imala/answers.json``.
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path[:0] = ["train", "src"]
from predict import arabic_for  # noqa: E402

OUT = Path("out/imala")
WORDS = json.loads((OUT / "words.json").read_text(encoding="utf-8"))
SAID = OUT / "answers.json"
ANSWERS = ("imala", "aa", "unsure")

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Imala by reciter</title><style>
body{font:16px/1.5 system-ui;max-width:760px;margin:0 auto;padding:24px 16px 60px;background:#f5f8f7;color:#16302e}
h1{font-size:24px;margin:0}h2{font-size:18px;margin:32px 0 8px}.s{color:#5a706d}
article{background:#fff;border-radius:18px;padding:12px 18px;margin:10px 0;box-shadow:0 1px 4px #0f5c5622}
.t{font:26px/2 "Amiri Quran","Amiri","Traditional Arabic",serif;direction:rtl}
.k{font-size:18px}.k b{color:#0f5c56;font-size:22px;padding:0 4px}
.b{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}button{font:inherit;color:inherit;padding:8px 14px;border:1px solid #bcd0cc;border-radius:12px;background:#fff;cursor:pointer}
.b i{flex:1}button.on{background:#0f5c56;border-color:#0f5c56;color:#fff}</style>
<h1>Imala by reciter</h1><p class="s">Play the word. At the <b>◯</b>, do you hear imala or a plain aa? Some places are plain on purpose. <span id="n"></span></p><main></main>
<script>
const W=__WORDS__,A=__SAID__,m=document.querySelector("main"),au=new Audio();let html="",r="",rest=false;
for(const w of W){if(!w.first&&!rest){rest=true;html+="<h2>The other reciters (optional)</h2>"}
if(w.reciter!=r){r=w.reciter;html+=`<h2>${r.replaceAll("-"," ")}</h2>`}
html+=`<article id="${w.id}"><div class="t">${w.text||""}</div><div class="k">${w.before.join(" ")}<b>◯</b>${w.after.join(" ")}</div><div class="b"><button data-p="word">▶ Word</button><button data-p="clip">▶ Whole clip</button><i></i><button data-a="imala">Imala</button><button data-a="aa">Plain aa</button><button data-a="unsure">Not sure</button></div></article>`}
m.innerHTML=html;
function show(){for(const e of m.querySelectorAll("[data-a]"))e.classList.toggle("on",A[e.closest("article").id]==e.dataset.a);
const f=W.filter(w=>w.first);n.textContent=`${f.filter(w=>A[w.id]).length} of ${f.length} done in the first five reciters.`}
m.onclick=async e=>{const b=e.target.closest("button");if(!b)return;const id=b.closest("article").id;
if(b.dataset.p){au.src=`/${id}-${b.dataset.p}.wav`;au.play();return}
const q=await fetch("/say",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id,said:b.dataset.a})});if(q.ok){A[id]=b.dataset.a;show()}else alert("That was not saved.")};
show()</script></html>"""


def said() -> dict:
    return json.loads(SAID.read_text(encoding="utf-8")) if SAID.exists() else {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            words = [{**{k: v for k, v in w.items() if k not in ("written", "kind")},
                      "text": arabic_for({"surah_number": w["surah"],
                                          "ref_start": w["ref"][0],
                                          "ref_end": w["ref"][1]})} for w in WORDS]
            page = (PAGE.replace("__WORDS__", json.dumps(words, ensure_ascii=False))
                    .replace("__SAID__", json.dumps(said())))
            return self.send(200, page.encode(), "text/html; charset=utf-8")
        if self.path == "/made" and (OUT / "made.html").exists():
            return self.send(200, (OUT / "made.html").read_bytes(),
                             "text/html; charset=utf-8")
        name = self.path[1:]
        if re.fullmatch(r"[a-z0-9-]+-(word|clip)\.wav", name) and (OUT / name).exists():
            return self.send(200, (OUT / name).read_bytes(), "audio/wav")
        self.send(404, b"not here", "text/plain")

    def do_POST(self):
        got = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        if got.get("id") not in {w["id"] for w in WORDS} or got.get("said") not in ANSWERS:
            return self.send(400, b"no", "text/plain")
        now = {**said(), got["id"]: got["said"]}
        part = SAID.with_suffix(".part")
        part.write_text(json.dumps(now, indent=1), encoding="utf-8")
        part.replace(SAID)
        self.send(200, b"{}", "application/json")


if __name__ == "__main__":
    print("http://localhost:8904", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8904), Handler).serve_forever()
