"""Live dashboard for a run: python dash.py --run runs/<name> [--port 8200]

Standard library only; binds 127.0.0.1. Serves dash.html and a small JSON API:
  GET  /api/status            status.json plus picks, injected picks, pause state
  GET  /api/events?since=n    events from line n on: {"events": [...], "next": m}. Old runs: one per
                              judged candidate. Two-tier runs (evolve_fast.py): {"type": "gen", top: [40]}
                              per generation and {"type": "audit", items: [...]} per audit.
  GET  /run/<path>            a file inside the run directory (nothing outside it)
  POST /api/pick   {"id": ..} append to picks.jsonl
  POST /api/unpick {"id": ..} remove from picks.jsonl (refused once the loop has injected it)
  POST /api/pause, /api/resume   create / remove the run's `pause` file
POSTs must carry Content-Type: application/json, and every request must name 127.0.0.1 or
localhost as its Host, so that another web page open in the same browser cannot steer a run.
Runs made before the dashboard existed (no status.json / events.jsonl) are shown from
config.json, generations.csv and judgments.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
PAGE = HERE / "dash.html"
ID_RE = re.compile(r"^g\d{2,}_\d{3,}$")
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


class Run:
    """Reads one run directory; caches events incrementally (only complete lines)."""

    def __init__(self, path: Path):
        self.dir = Path(path).resolve()
        self.lock = threading.Lock()
        self._events: list[dict] = []
        self._offset = 0
        self._src = None

    # ---- events ----
    def events(self) -> list[dict]:
        with self.lock:
            ev = self.dir / "events.jsonl"
            if ev.exists():
                if self._src != "events":
                    self._src, self._events, self._offset = "events", [], 0
                size = ev.stat().st_size
                if size < self._offset:  # rewritten (a resume): start over
                    self._events, self._offset = [], 0
                if size > self._offset:
                    with open(ev, "rb") as f:
                        f.seek(self._offset)
                        chunk = f.read(size - self._offset)
                    end = chunk.rfind(b"\n") + 1
                    for line in chunk[:end].splitlines():
                        if line.strip():
                            try:
                                self._events.append(json.loads(line))
                            except json.JSONDecodeError:
                                pass
                    self._offset += end
                return self._events
            if self._src != "legacy":
                self._src, self._events = "legacy", self._legacy_events()
            return self._events

    def _legacy_events(self) -> list[dict]:
        out = []
        for r in read_jsonl(self.dir / "judgments.jsonl"):
            ref = next(iter(sorted((self.dir / f"gen_{r['gen']:02d}").glob(f"rank*_{r['id']}_reference.png"))), None)
            views = {}
            for v in r.get("scores", {}):
                p = next(iter(sorted((self.dir / f"gen_{r['gen']:02d}").glob(f"rank*_{r['id']}_{v}.png"))), None)
                if p:
                    views[v] = str(p.relative_to(self.dir))
            rel = str(ref.relative_to(self.dir)) if ref else None
            probs = r.get("probs") or {"default question": r.get("scores", {})}
            out.append({"id": r["id"], "gen": r["gen"], "parents": r.get("parents", []),
                        "pick_parents": r.get("pick_parents", []), "from_pick": r.get("from_pick", False),
                        "elite": r.get("elite", False), "fitness": r["fitness"], "scores": r.get("scores", {}),
                        "probs": probs, "images": {"thumb": rel, "reference": rel, "views": views},
                        "desc": r.get("desc") or " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                                         for k, v in r.get("params", {}).items())})
        return out

    def known_ids(self) -> set[str]:
        """Candidates the page can show: per-candidate events (old runs) and the top lists of
        per-generation events (two-tier runs)."""
        ids = set()
        for e in self.events():
            if e.get("type") == "gen":
                ids.update(t["id"] for t in e.get("top", []))
            elif "id" in e:
                ids.add(e["id"])
        return ids

    # ---- status ----
    def status(self) -> dict:
        st_path = self.dir / "status.json"
        st = None
        if st_path.exists():
            try:
                st = json.loads(st_path.read_text())
            except json.JSONDecodeError:
                st = None
        if st is None:
            st = self._legacy_status()
        st["picks"] = self.picks()
        st["injected"] = {i: e["gen"] for e in read_jsonl(self.dir / "picks_injected.jsonl") for i in e["ids"]}
        st["paused_flag"] = (self.dir / "pause").exists()
        st["now"] = time.time()
        st["n_events"] = len(self.events())
        return st

    def _legacy_status(self) -> dict:
        cfg = {}
        if (self.dir / "config.json").exists():
            cfg = json.loads((self.dir / "config.json").read_text())
        rows = []
        if (self.dir / "generations.csv").exists():
            with open(self.dir / "generations.csv") as f:
                rows = list(csv.DictReader(f))
        hist = [{"gen": int(r["gen"]), "best": float(r["best"]), "median": float(r["median"]),
                 "picks": int(r.get("picks") or 0)} for r in rows]
        gens, pop = cfg.get("gens", len(hist)), cfg.get("pop", 0)
        ev = self.events()
        last_gen = max((e["gen"] for e in ev), default=0)
        done = len(hist) >= gens
        vn = list(ev[0]["scores"]) if ev else []
        return {"run": self.dir.name, "domain": cfg.get("domain", "boids"), "judge": cfg.get("judge", "?"),
                "target": cfg.get("target") or "default question", "decoys": cfg.get("decoys", []),
                "also": cfg.get("also", []), "questions": [], "view_names": vn, "gens": gens, "pop": pop,
                "gen": last_gen, "cand": sum(1 for e in ev if e["gen"] == last_gen), "current": None,
                "phase": "done" if done else "unknown", "history": hist,
                "elapsed": float(rows[-1]["elapsed"]) if rows else 0.0, "eta": None, "updated": None,
                "legacy": True}

    # ---- picks ----
    def picks(self) -> list[str]:
        ids = []
        for p in read_jsonl(self.dir / "picks.jsonl"):
            if p.get("id") and p["id"] not in ids:
                ids.append(p["id"])
        return ids

    def pick(self, cid: str) -> tuple[int, dict]:
        if not ID_RE.match(cid or "") or cid not in self.known_ids():
            return 404, {"error": f"no judged candidate {cid!r}"}
        with self.lock:
            if cid in self.picks():
                return 200, {"ok": True, "note": "already picked"}
            with open(self.dir / "picks.jsonl", "a") as f:
                f.write(json.dumps({"id": cid, "time": time.time()}) + "\n")
        return 200, {"ok": True}

    def unpick(self, cid: str) -> tuple[int, dict]:
        if not ID_RE.match(cid or ""):
            return 404, {"error": f"no judged candidate {cid!r}"}
        inj = {i: e["gen"] for e in read_jsonl(self.dir / "picks_injected.jsonl") for i in e["ids"]}
        if cid in inj:
            return 409, {"error": f"{cid} was already injected into g{inj[cid]:02d}; a used pick cannot be undone"}
        with self.lock:
            rows = [p for p in read_jsonl(self.dir / "picks.jsonl") if p.get("id") != cid]
            tmp = self.dir / "picks.jsonl.tmp"
            tmp.write_text("".join(json.dumps(p) + "\n" for p in rows))
            os.replace(tmp, self.dir / "picks.jsonl")
        return 200, {"ok": True}

    def file(self, rel: str) -> Path | None:
        """A file inside the run directory, or None (outside, missing, or not a file)."""
        try:
            p = (self.dir / unquote(rel)).resolve()
        except (OSError, ValueError):
            return None
        if not p.is_relative_to(self.dir) or not p.is_file():
            return None
        return p


def make_handler(run: Run):
    class Handler(BaseHTTPRequestHandler):
        server_version = "evolution-dash"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _json(self, code: int, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path, ctype: str | None = None, cache: bool = True):
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _host_ok(self) -> bool:
            """Only requests addressed to this machine by name (no DNS rebinding)."""
            host = (self.headers.get("Host") or "").strip().lower()
            name = host[1:].split("]")[0] if host.startswith("[") else host.split(":")[0]
            return name in ALLOWED_HOSTS

        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "bad host"})
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._file(PAGE, "text/html; charset=utf-8", cache=False)
            if u.path == "/api/status":
                return self._json(200, run.status())
            if u.path == "/api/events":
                try:
                    since = max(0, int(parse_qs(u.query).get("since", ["0"])[0]))
                except ValueError:
                    since = 0
                ev = run.events()
                return self._json(200, {"events": ev[since:], "next": len(ev)})
            if u.path.startswith("/run/"):
                p = run.file(u.path[len("/run/"):])
                if p is None:
                    return self._json(404, {"error": "not found"})
                return self._file(p)
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return self._json(403, {"error": "bad host"})
            # A JSON content type makes a browser ask before a cross-site POST, which this server never allows.
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return self._json(415, {"error": "send application/json"})
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            if n > 10_000:
                return self._json(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": "bad json"})
            if u.path == "/api/pick":
                return self._json(*run.pick(str(body.get("id", ""))))
            if u.path == "/api/unpick":
                return self._json(*run.unpick(str(body.get("id", ""))))
            if u.path == "/api/pause":
                (run.dir / "pause").write_text(str(time.time()))
                return self._json(200, {"ok": True, "paused": True})
            if u.path == "/api/resume":
                (run.dir / "pause").unlink(missing_ok=True)
                return self._json(200, {"ok": True, "paused": False})
            return self._json(404, {"error": "not found"})

    return Handler


def serve(run_dir: Path, port: int = 8200) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Run(run_dir)))
    srv.daemon_threads = True
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8200)
    a = ap.parse_args()
    if not a.run.is_dir():
        a.run.mkdir(parents=True, exist_ok=True)  # the run may not have started yet
    srv = serve(a.run, a.port)
    print(f"dashboard for {a.run} on http://127.0.0.1:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
