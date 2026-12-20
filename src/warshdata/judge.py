"""Go through a list of clips answering one yes/no question about each.

Built because a detector was wrong. A silence measure flagged 229 clips as
having a stop the segmenter missed; listening to eight of them showed none
did. An acoustic heuristic can say *look here*, but only a person can say
what is actually in the audio -- and the only way to find out at scale is to
make the listening fast enough to do a few hundred times.

So: one clip at a time, three keys, saved after every answer. The audio
streams rather than being embedded, because 286 clips as data URIs is a
hundred-megabyte page that no browser enjoys.

    warsh-data judge out/basmala-check.jsonl \\
        --question "Is the basmala recited in this clip?" \\
        --out out/basmala-verdicts.jsonl
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

__all__ = ["serve"]


class Prefetcher:
    """Pull every clip's audio ahead of the listener, in list order.

    Each clip here is the opening of a different recording, so every one
    costs a whole shard -- the shard cache never hits, and on demand each
    clip is a twenty-megabyte wait. Fetching ahead turns that into a wait
    only for the first.

    Only the clip's own bytes are kept; the shard is discarded. 286 clips of
    FLAC is about a hundred megabytes, where holding the shards would be six
    gigabytes.
    """

    def __init__(self, clips, source, workers: int = 6,
                 disk: Optional[Path] = None) -> None:
        self.clips = clips
        self.source = source
        self.workers = workers
        # Kept on disk as well as in memory. Judging a few hundred clips is
        # more than one sitting, and every clip here is a different
        # recording -- so without this, restarting the server re-downloads
        # about six gigabytes to serve a hundred megabytes of audio.
        self.disk = Path(disk) if disk else None
        if self.disk:
            self.disk.mkdir(parents=True, exist_ok=True)
        self.cache: Dict[str, bytes] = {}
        self.failed: set = set()
        self._lock = threading.Lock()
        self._started = False

    @property
    def ready(self) -> int:
        return len(self.cache)

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        import concurrent.futures as futures

        def one(clip):
            sid = clip["segment_id"]
            if sid in self.cache:
                return
            saved = self._from_disk(sid)
            if saved is not None:
                with self._lock:
                    self.cache[sid] = saved
                return
            try:
                data = self.source(clip["source_id"], sid)
            except Exception:
                data = None
            with self._lock:
                if data:
                    self.cache[sid] = data
                    self._to_disk(sid, data)
                else:
                    self.failed.add(sid)

        with futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(one, self.clips))

    def _path(self, segment_id: str) -> Optional[Path]:
        return self.disk / f"{segment_id}.flac" if self.disk else None

    def _from_disk(self, segment_id: str) -> Optional[bytes]:
        path = self._path(segment_id)
        if path and path.exists():
            try:
                return path.read_bytes()
            except Exception:
                return None
        return None

    def _to_disk(self, segment_id: str, data: bytes) -> None:
        path = self._path(segment_id)
        if not path:
            return
        try:
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)        # so a crash never leaves a half file
        except Exception:
            pass

    def get(self, source_id: str, segment_id: str) -> Optional[bytes]:
        """From the cache when it is there, otherwise fetched now.

        A listener who jumps ahead should not wait for the queue to reach
        them, so a miss is served directly rather than queued.
        """
        hit = self.cache.get(segment_id) or self._from_disk(segment_id)
        if hit is not None:
            self.cache.setdefault(segment_id, hit)
            return hit
        data = self.source(source_id, segment_id)
        if data:
            with self._lock:
                self.cache[segment_id] = data
                self._to_disk(segment_id, data)
        return data


def _handler(clips: List[Dict[str, Any]], question: str, out_path: Path,
             source, prefetcher=None):
    lock = threading.Lock()
    verdicts: Dict[str, Dict[str, Any]] = {}
    if out_path.exists():
        # Resume: a few hundred clips is more than one sitting.
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                verdicts[row["segment_id"]] = row

    def flush():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "".join(json.dumps(v, ensure_ascii=False) + "\n"
                    for v in verdicts.values()), encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, code=200):
            self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(200, PAGE.replace("__QUESTION__", question)
                           .encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/progress":
                self._json({"ready": prefetcher.ready if prefetcher else 0,
                            "total": len(clips),
                            "failed": len(prefetcher.failed) if prefetcher else 0})
            elif path == "/api/clips":
                self._json({"question": question,
                            "clips": [{**c, "verdict": verdicts.get(
                                c["segment_id"], {}).get("verdict")}
                                for c in clips]})
            elif path.startswith("/api/clip/"):
                segment_id = unquote(path[len("/api/clip/"):])
                row = next((c for c in clips if c["segment_id"] == segment_id), None)
                if row is None:
                    self._send(404, b"no such clip", "text/plain")
                    return
                data = (prefetcher.get(row["source_id"], segment_id)
                        if prefetcher else source(row["source_id"], segment_id))
                if not data:
                    self._send(404, b"no audio", "text/plain")
                    return
                self._send(200, data, "audio/flac")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/verdict":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                row = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._json({"error": "bad json"}, 400)
                return
            if not row.get("segment_id"):
                self._json({"error": "no segment_id"}, 400)
                return
            with lock:
                if row.get("verdict") is None and not row.get("waqf"):
                    verdicts.pop(row["segment_id"], None)
                else:
                    verdicts[row["segment_id"]] = row
                flush()
            self._json({"saved": len(verdicts)})

    return Handler


def serve(clips: List[Dict[str, Any]], question: str, out_path: Path,
          source, port: int = 8810, workers: int = 6,
          disk: Optional[Path] = None) -> None:
    prefetcher = Prefetcher(clips, source, workers, disk)
    prefetcher.start()
    print(f"{len(clips)} clips to judge (fetching ahead in the background)")
    print(f"question: {question}")
    print(f"answers:  {out_path}")
    print("")
    print(f"  http://127.0.0.1:{port}")
    print("")
    print("Keys: 1 yes, 2 no, 3 unsure, space replay, arrows to move.")
    server = ThreadingHTTPServer(
        ("127.0.0.1", port),
        _handler(clips, question, Path(out_path), source, prefetcher))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Answers are saved as you go.")
    finally:
        server.server_close()


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Judge clips</title><style>
 :root{color-scheme:light dark;--line:rgba(128,128,128,.3);--dim:rgba(128,128,128,.95);
       --yes:#16a34a;--no:#dc2626;--maybe:#d97706;}
 *{box-sizing:border-box}
 body{font:15px/1.6 system-ui,sans-serif;margin:0 auto;max-width:50rem;padding:1.5rem 1rem 6rem}
 h1{font-size:1.1rem;margin:0 0 .2rem}
 .q{color:var(--dim);margin:0 0 1rem}
 .prog{height:5px;background:var(--line);border-radius:3px;overflow:hidden;margin-bottom:1rem}
 .prog i{display:block;height:100%;background:#2563eb;width:0}
 .card{border:1px solid var(--line);border-radius:10px;padding:1rem}
 .id{font:600 .85rem ui-monospace,monospace}
 .meta{color:var(--dim);font-size:.82rem;margin:.2rem 0 .6rem}
 .ar{font-size:1.5rem;line-height:2.2;margin:.4rem 0}
 .at{background:#fde68a;color:#78350f;border-radius:.25rem;padding:0 .2rem;
     box-shadow:0 0 0 2px #fde68a}
 audio{width:100%;height:36px;margin:.4rem 0}
 .btns{display:flex;gap:.5rem;margin-top:.8rem;flex-wrap:wrap}
 button{font:inherit;padding:.5rem 1.1rem;border-radius:8px;border:1px solid var(--line);
        background:transparent;color:inherit;cursor:pointer}
 button kbd{font:inherit;opacity:.55;margin-left:.3rem}
 button.yes.on{background:var(--yes);border-color:var(--yes);color:#fff}
 button.no.on{background:var(--no);border-color:var(--no);color:#fff}
 button.maybe.on{background:var(--maybe);border-color:var(--maybe);color:#fff}
 button.waqf.on{background:#7c3aed;border-color:#7c3aed;color:#fff}
 button.waqf{margin-left:auto}
 .nav{display:flex;gap:.5rem;align-items:center;margin-top:1rem}
 .count{color:var(--dim);font-size:.85rem;margin-left:auto;font-variant-numeric:tabular-nums}
 .done{color:var(--yes)}
</style></head><body>
<h1>__QUESTION__</h1>
<p class="q" id="tally"></p>
<p class="q" id="fetch"></p>
<div class="prog"><i id="bar"></i></div>
<div id="card"></div>
<div class="nav">
  <button onclick="move(-1)">&larr; back</button>
  <button onclick="move(1)">next &rarr;</button>
  <button onclick="jumpUnanswered()">next unanswered</button>
  <span class="count" id="pos"></span>
</div>
<script>
let clips=[], i=0;
const $=(x)=>document.getElementById(x);

async function boot(){
  const d=await (await fetch('/api/clips')).json();
  clips=d.clips; document.title=d.question;
  i=Math.max(0, clips.findIndex(c=>c.verdict==null));
  draw();
}
function tally(){
  const n=(v)=>clips.filter(c=>c.verdict===v).length;
  const done=clips.filter(c=>c.verdict!=null).length;
  $('tally').innerHTML=`<b>${n('yes')}</b> yes · <b>${n('no')}</b> no ·
    <b>${n('unsure')}</b> unsure · ${clips.length-done} left`;
  $('bar').style.width=(100*done/clips.length)+'%';
  $('pos').textContent=`${i+1} / ${clips.length}`;
}
// Named `highlight`, not `mark`: `mark` is already the verdict-recording
// function, the later definition won, and rendering a clip therefore called
// the saver with the clip object -- printing [object Promise] where the
// ayah should be, and posting a verdict nobody gave.
function highlight(c){
  // Highlight the word the question is about. Being told "there is a stop
  // inside this clip" and having to find it by ear in thirty seconds of
  // recitation is a much harder question than being shown where to listen.
  if(!c.stop_at_word || !c.stop_at_word.length) return c.label;
  const at = new Set(c.stop_at_word);
  return c.label.split(' ').map((w,i) =>
    at.has(i) ? `<span class="at">${w}</span>` : w).join(' ');
}
function warm(){
  for(let k=i+1;k<Math.min(i+4,clips.length);k++){
    const a=new Audio(); a.preload='auto';
    a.src='/api/clip/'+encodeURIComponent(clips[k].segment_id);
  }
}
async function progress(){
  try{
    const p=await (await fetch('/api/progress')).json();
    $('fetch').textContent = p.ready>=p.total ? 'all audio ready'
      : `fetching ahead: ${p.ready}/${p.total}`;
    if(p.ready<p.total) setTimeout(progress, 2000);
  }catch(e){}
}
function draw(){
  const c=clips[i]; if(!c) return;
  $('card').innerHTML=`<div class="card">
    <div class="id">${c.segment_id}</div>
    <div class="meta">${(c.duration_seconds||0).toFixed(1)}s${c.note?' · '+c.note:''}</div>
    ${c.label?`<div class="ar" dir="rtl" lang="ar">${highlight(c)}</div>`:''}
    <audio id="au" controls autoplay src="/api/clip/${encodeURIComponent(c.segment_id)}"></audio>
    <div class="btns">
      <button class="yes ${c.verdict==='yes'?'on':''}" onclick="mark('yes')">yes<kbd>1</kbd></button>
      <button class="no ${c.verdict==='no'?'on':''}" onclick="mark('no')">no<kbd>2</kbd></button>
      <button class="maybe ${c.verdict==='unsure'?'on':''}" onclick="mark('unsure')">unsure<kbd>3</kbd></button>
      <button class="waqf ${c.waqf?'on':''}" onclick="toggleWaqf()">has waqf inside<kbd>w</kbd></button>
    </div></div>`;
  tally();
  warm();
}
async function toggleWaqf(){
  const c=clips[i];
  c.waqf = !c.waqf;
  await save(c);
  draw();
}
async function save(c){
  await fetch('/api/verdict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({segment_id:c.segment_id, verdict:c.verdict, waqf:!!c.waqf,
                         reciter_slug:c.reciter_slug, note:c.note||''})});
}
async function mark(v){
  const c=clips[i];
  c.verdict = c.verdict===v ? null : v;
  await save(c);
  if(c.verdict!=null && i<clips.length-1){ i++; draw(); } else { draw(); }
}
function move(d){ i=Math.min(clips.length-1, Math.max(0, i+d)); draw(); }
function jumpUnanswered(){
  const n=clips.findIndex((c,k)=>k>i && c.verdict==null);
  if(n>=0){ i=n; draw(); }
}
document.addEventListener('keydown',(e)=>{
  if(e.target.tagName==='INPUT') return;
  if(e.key==='1') mark('yes');
  else if(e.key==='2') mark('no');
  else if(e.key==='3') mark('unsure');
  else if(e.key==='w'||e.key==='W') toggleWaqf();
  else if(e.key===' '){ e.preventDefault(); const a=$('au'); if(a){a.currentTime=0;a.play();} }
  else if(e.key==='ArrowRight') move(1);
  else if(e.key==='ArrowLeft') move(-1);
});
boot();
progress();
</script></body></html>
"""
