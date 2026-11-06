"""The HTTP side of ``explore``: a page, a few JSON endpoints, and clips.

Kept apart from the querying in :mod:`explore` so the selection logic can be
tested without a socket.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from .explore import KINDS, Corpus

__all__ = ["serve", "PAGE"]


class _ClipSource:
    """Audio for one segment, from a local pull or from the hub.

    Shards are cached once read: they are tens of megabytes because the audio
    is in them, and a reviewer plays several segments of the same recording in
    a row.  Without the cache each of those costs the whole shard again.
    """

    def __init__(self, repo_id: str, local_root: Optional[Path],
                 token: Optional[str] = None, max_cached: int = 4) -> None:
        self.repo_id = repo_id
        self.local_root = Path(local_root) if local_root else None
        self.token = token
        self.max_cached = max_cached
        self._cache: Dict[str, Dict[str, bytes]] = {}
        self._order: list = []
        self._lock = threading.Lock()
        self._fs = None

    def _shard(self, source_id: str) -> Dict[str, bytes]:
        with self._lock:
            if source_id in self._cache:
                return self._cache[source_id]

        clips: Dict[str, bytes] = {}
        local = (self.local_root / "data" / f"{source_id}.parquet"
                 if self.local_root else None)
        try:
            import pyarrow.parquet as pq

            if local is not None and local.exists():
                table = pq.ParquetFile(local).read(columns=["segment_id", "audio"])
            else:
                from huggingface_hub import HfFileSystem

                from .hub import _open_projected

                if self._fs is None:
                    self._fs = HfFileSystem(token=self.token)
                table = _open_projected(
                    self._fs, f"datasets/{self.repo_id}/data/{source_id}.parquet"
                ).read(columns=["segment_id", "audio"])
            for sid, blob in zip(table.column("segment_id").to_pylist(),
                                 table.column("audio").to_pylist()):
                if isinstance(blob, dict) and blob.get("bytes"):
                    clips[sid] = blob["bytes"]
        except Exception as exc:
            print(f"  clip fetch failed for {source_id}: {exc}", flush=True)
            return {}

        with self._lock:
            self._cache[source_id] = clips
            self._order.append(source_id)
            while len(self._order) > self.max_cached:
                self._cache.pop(self._order.pop(0), None)
        return clips

    def get(self, source_id: str, segment_id: str) -> Optional[bytes]:
        return self._shard(source_id).get(segment_id)

    def is_local(self, source_id: str) -> bool:
        return bool(self.local_root
                    and (self.local_root / "data" / f"{source_id}.parquet").exists())


def _handler(corpus: Corpus, clips: _ClipSource, corrections_path: Path):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:        # one line per clip, not per asset
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, code: int = 200) -> None:
            self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:                     # noqa: N802
            url = urlparse(self.path)
            q = parse_qs(url.query)
            one = lambda k, d=None: (q.get(k) or [d])[0]

            if url.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/api/reciters":
                self._json({"reciters": corpus.reciters(), "kinds": KINDS,
                            "local": clips.local_root is not None})
            elif url.path == "/api/segments":
                try:
                    rows = corpus.select(
                        kind=one("kind", "long"),
                        reciter=one("reciter") or None,
                        min_seconds=float(one("min", 0) or 0),
                        max_seconds=(float(one("max")) if one("max") else None),
                        limit=min(200, int(one("limit", 40) or 40)),
                        query=one("q", "") or "",
                        max_match=(float(one("maxmatch")) if one("maxmatch")
                                   else None),
                    )
                except (KeyError, ValueError) as exc:
                    self._json({"error": str(exc)}, 400)
                    return
                for row in rows:
                    row["cached"] = clips.is_local(row["source_id"])
                self._json({"segments": rows})
            elif url.path.startswith("/api/clip/"):
                segment_id = url.path[len("/api/clip/"):]
                row = corpus.by_id.get(segment_id)
                if row is None:
                    self._send(404, b"no such segment", "text/plain")
                    return
                print(f"  clip {segment_id}", flush=True)
                data = clips.get(row["source_id"], segment_id)
                if not data:
                    self._send(404, b"no audio", "text/plain")
                    return
                self._send(200, data, "audio/flac")
            elif url.path == "/api/corrections":
                text = (corrections_path.read_text(encoding="utf-8")
                        if corrections_path.exists() else "")
                self._json({"lines": [l for l in text.splitlines() if l.strip()]})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:                    # noqa: N802
            url = urlparse(self.path)
            if url.path != "/api/corrections":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._json({"error": "bad json"}, 400)
                return

            # Rewritten whole each time rather than appended: a reviewer
            # changes their mind, and an append-only file would keep both the
            # retracted decision and its replacement with no way to tell which
            # came last.
            items = payload.get("corrections")
            if not isinstance(items, list):
                self._json({"error": "expected {corrections: [...]}"}, 400)
                return
            with lock:
                corrections_path.parent.mkdir(parents=True, exist_ok=True)
                corrections_path.write_text(
                    "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in items),
                    encoding="utf-8")
            print(f"  saved {len(items)} correction(s) to {corrections_path}",
                  flush=True)
            self._json({"saved": len(items), "path": str(corrections_path)})

    return Handler


def serve(manifest: Path, repo_id: str, port: int = 8800,
          local_root: Optional[Path] = None,
          corrections_path: Optional[Path] = None,
          token: Optional[str] = None) -> None:
    corpus = Corpus.load(Path(manifest))
    clips = _ClipSource(repo_id, local_root, token)
    path = Path(corrections_path or "corrections.jsonl")

    print(f"Loaded {len(corpus.rows)} segments, "
          f"{len(corpus.by_reciter)} reciters from {manifest}")
    print(f"Audio: {'local ' + str(local_root) if local_root else 'hub ' + repo_id}"
          + ("" if local_root else "  (slow -- `warsh-data pull` a reciter first)"))
    print(f"Corrections: {path}")
    print("")
    print(f"  http://127.0.0.1:{port}")
    print("")
    print("Ctrl-C to stop.")

    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 _handler(corpus, clips, path))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Warsh corpus browser</title>
<style>
  :root {
    color-scheme: light dark;
    --line: rgba(128,128,128,.3);
    --dim: rgba(128,128,128,.9);
    --warn: #b45309;
  }
  * { box-sizing: border-box; }
  body { font: 14px/1.55 system-ui, sans-serif; margin: 0; display: flex;
         min-height: 100vh; }
  aside { width: 17rem; flex: 0 0 17rem; border-right: 1px solid var(--line);
          padding: 1rem .75rem; overflow-y: auto; height: 100vh;
          position: sticky; top: 0; }
  main { flex: 1; padding: 1rem 1.25rem 6rem; min-width: 0; }
  h1 { font-size: 1rem; margin: 0 0 .75rem; }
  .rec { display: block; width: 100%; text-align: left; font: inherit;
         background: transparent; color: inherit; border: 0; cursor: pointer;
         padding: .4rem .5rem; border-radius: 6px; }
  .rec:hover { background: rgba(128,128,128,.14); }
  .rec.on { background: rgba(128,128,128,.25); font-weight: 600; }
  .rec small { display: block; color: var(--dim); font-size: .72rem;
               font-variant-numeric: tabular-nums; font-weight: 400; }
  .bad { color: var(--warn); font-weight: 600; }
  .tabs { display: flex; gap: .4rem; flex-wrap: wrap; margin-bottom: .5rem; }
  .tabs button, .filters input, .filters button {
      font: inherit; font-size: .82rem; padding: .25rem .7rem; border-radius: 6px;
      border: 1px solid var(--line); background: transparent; color: inherit;
      cursor: pointer; }
  .tabs button.on { background: #2563eb; border-color: #2563eb; color: #fff; }
  .filters { display: flex; gap: .4rem; align-items: center; flex-wrap: wrap;
             margin-bottom: .75rem; }
  .filters input { width: 5.5rem; cursor: text; }
  .filters input.q { width: 12rem; }
  .why { color: var(--dim); font-size: .82rem; margin: 0 0 .75rem; }
  .seg { border-top: 1px solid var(--line); padding: .8rem 0; }
  .seg h3 { margin: 0 0 .2rem; font: 600 .85rem ui-monospace, monospace;
            display: flex; gap: .6rem; align-items: baseline; }
  .seg h3 span.n { color: var(--dim); font-weight: 400; }
  .meta { color: var(--dim); font-size: .8rem; margin: 0 0 .5rem;
          font-variant-numeric: tabular-nums; }
  audio { width: 100%; height: 32px; margin-bottom: .45rem; }
  .txt { display: flex; gap: .7rem; align-items: baseline; margin: .3rem 0; }
  .txt b { flex: 0 0 3.2rem; font: 500 .7rem system-ui; text-transform: uppercase;
           letter-spacing: .05em; color: var(--dim); }
  .ar { font-size: 1.3rem; line-height: 2; flex: 1; }
  .nil { color: var(--dim); font-style: italic; }
  .acts { display: flex; gap: .4rem; align-items: center; margin-top: .5rem;
          flex-wrap: wrap; }
  .acts button { font: inherit; font-size: .78rem; padding: .18rem .6rem;
                 border: 1px solid var(--line); border-radius: 5px;
                 background: transparent; color: inherit; cursor: pointer; }
  .acts button.on { background: var(--warn); border-color: var(--warn); color: #fff; }
  .state { font-size: .76rem; color: var(--dim); }
  #tray { position: fixed; right: 1rem; bottom: 1rem; background: Canvas;
          border: 1px solid var(--line); border-radius: 8px; padding: .6rem .8rem;
          box-shadow: 0 6px 24px rgba(0,0,0,.2); font-size: .82rem; }
  #tray[hidden] { display: none; }
  #tray button { font: inherit; padding: .25rem .7rem; border-radius: 5px;
                 border: 1px solid currentColor; background: transparent;
                 color: inherit; cursor: pointer; }
  .empty { color: var(--dim); padding: 2rem 0; }
</style>
</head>
<body>
<aside>
  <h1>Reciters</h1>
  <button class="rec on" data-slug="">All reciters<small id="all-sub"></small></button>
  <div id="recs"></div>
</aside>
<main>
  <div class="tabs" id="tabs"></div>
  <p class="why" id="why"></p>
  <div class="filters">
    <label>min <input id="min" type="number" step="1" placeholder="s"></label>
    <label>max <input id="max" type="number" step="1" placeholder="s"></label>
    <label>match ≤ <input id="maxmatch" type="number" step="0.05"
           min="0" max="1" placeholder="1.0"></label>
    <input id="q" class="q" type="search" placeholder="search text or id">
    <label>show <input id="limit" type="number" value="40" step="10"></label>
    <button id="go">apply</button>
  </div>
  <div id="list"><p class="empty">Loading…</p></div>
</main>
<div id="tray" hidden>
  <span id="tray-n">0</span> correction(s)
  <button id="save">save corrections.jsonl</button>
  <span id="saved" class="state"></span>
</div>
<script>
const S = { reciter: '', kind: 'long', kinds: {}, picked: new Map() };
const $ = (id) => document.getElementById(id);

async function boot() {
  const r = await (await fetch('/api/reciters')).json();
  S.kinds = r.kinds;
  $('tabs').innerHTML = Object.entries(r.kinds)
    .map(([k, label]) => `<button data-kind="${k}">${k}</button>`).join('');
  $('all-sub').textContent =
    r.reciters.reduce((a, x) => a + x.segments, 0) + ' segments';
  $('recs').innerHTML = r.reciters.map((x) => `
    <button class="rec" data-slug="${x.slug}">${x.slug}
      <small>${x.segments} seg · ${x.hours}h ·
      <span class="${x.holes ? 'bad' : ''}">${x.holes} holes</span> ·
      ${x.poor} poor</small></button>`).join('');
  setKind('long');
  load();
}

function setKind(kind) {
  S.kind = kind;
  for (const b of $('tabs').children) b.classList.toggle('on', b.dataset.kind === kind);
  $('why').textContent = S.kinds[kind] || '';
}

document.addEventListener('click', (e) => {
  const tab = e.target.closest('#tabs button');
  if (tab) {
    setKind(tab.dataset.kind);
    // Opening "worst" with no ceiling shows the top of a sorted list, which
    // for a clean reciter is ordinary good data. Start where problems are.
    if (tab.dataset.kind === 'worst' && !$('maxmatch').value) {
      $('maxmatch').value = '0.8';
    }
    load();
    return;
  }
  const rec = e.target.closest('.rec');
  if (rec) {
    S.reciter = rec.dataset.slug;
    document.querySelectorAll('.rec').forEach((b) => b.classList.toggle('on', b === rec));
    load();
    return;
  }
  const act = e.target.closest('.acts button');
  if (act) { choose(act); return; }
  if (e.target.id === 'go') load();
  if (e.target.id === 'save') save();
});
$('q').addEventListener('keydown', (e) => { if (e.key === 'Enter') load(); });

async function load() {
  $('list').innerHTML = '<p class="empty">Loading…</p>';
  const p = new URLSearchParams({ kind: S.kind, limit: $('limit').value || 40 });
  if (S.reciter) p.set('reciter', S.reciter);
  if ($('min').value) p.set('min', $('min').value);
  if ($('max').value) p.set('max', $('max').value);
  if ($('q').value.trim()) p.set('q', $('q').value.trim());
  if ($('maxmatch').value) p.set('maxmatch', $('maxmatch').value);

  const r = await (await fetch('/api/segments?' + p)).json();
  if (r.error) { $('list').innerHTML = `<p class="empty">${r.error}</p>`; return; }
  if (!r.segments.length) {
    $('list').innerHTML = '<p class="empty">Nothing matches.</p>'; return;
  }
  $('list').innerHTML = r.segments.map(row).join('');
}

function fmt(s) {
  if (s == null) return '?';
  const m = Math.floor(s / 60);
  return m ? `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}` : s.toFixed(1) + 's';
}

function ar(kind, v) {
  return `<div class="txt"><b>${kind}</b>` +
    (v ? `<span class="ar" dir="rtl" lang="ar">${v}</span>`
       : '<span class="nil">none</span>') + '</div>';
}

function row(s, i) {
  const facts = [fmt(s.duration_seconds)];
  if (!s.asr) facts.push('not transcribed');
  else if (!s.label) facts.push('no label');
  else if (s.align_distance != null)
    facts.push('match ' + (1 - s.align_distance).toFixed(3));
  if (s.ayah_start) facts.push('ayah ' + s.ayah_start +
    (s.ayah_end && s.ayah_end !== s.ayah_start ? '-' + s.ayah_end : ''));
  if (!s.cached) facts.push('from hub');

  return `<div class="seg">
    <h3><span class="n">${i + 1}</span>${s.segment_id}</h3>
    <p class="meta">${facts.join('  ·  ')}</p>
    <audio controls preload="none" src="/api/clip/${encodeURIComponent(s.segment_id)}"></audio>
    ${ar('heard', s.asr)}${ar('label', s.label)}
    <div class="acts" data-id="${s.segment_id}" data-start="${s.start_seconds}"
         data-end="${s.end_seconds}" data-prev="${s.previous || ''}">
      <button data-act="drop">drop</button>
      ${s.previous ? '<button data-act="merge">merge into previous</button>' : ''}
      <button data-act="split">split here</button>
      <span class="state"></span>
    </div></div>`;
}

function choose(button) {
  const box = button.closest('.acts');
  const id = box.dataset.id, act = button.dataset.act;
  const orig = { orig_start_seconds: Number(box.dataset.start),
                 orig_end_seconds: Number(box.dataset.end) };
  const had = S.picked.get(id);

  if (had && had.action === act) {
    S.picked.delete(id);
  } else if (act === 'drop') {
    S.picked.set(id, { segment_id: id, action: 'drop',
                       note: 'reviewed by ear', ...orig });
  } else if (act === 'merge') {
    S.picked.set(id, { segment_id: box.dataset.prev, action: 'merge',
                       with: [id], note: 'tail of the previous phrase' });
  } else {
    const a = box.closest('.seg').querySelector('audio');
    if (!a || a.currentTime <= 0.05) {
      box.querySelector('.state').textContent = 'play to the cut point first';
      return;
    }
    S.picked.set(id, { segment_id: id, action: 'split',
      at_seconds: [Number((Number(box.dataset.start) + a.currentTime).toFixed(3))],
      note: 'waqf the segmenter missed', ...orig });
  }

  box.querySelectorAll('button').forEach((b) => b.classList.remove('on'));
  const now = S.picked.get(id);
  const mine = now && now.action === act;
  if (mine) button.classList.add('on');
  box.querySelector('.state').textContent = !mine ? ''
    : now.action === 'split' ? 'cut at ' + now.at_seconds[0].toFixed(2) + 's'
    : now.action === 'merge' ? 'into ' + now.segment_id.split('__').pop()
    : 'will be dropped';
  draw();
}

function draw() {
  $('tray').hidden = S.picked.size === 0;
  $('tray-n').textContent = S.picked.size;
  $('saved').textContent = '';
}

async function save() {
  const r = await (await fetch('/api/corrections', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ corrections: [...S.picked.values()] }),
  })).json();
  $('saved').textContent = r.error ? r.error : 'saved to ' + r.path;
}

boot();
</script>
</body>
</html>
"""
