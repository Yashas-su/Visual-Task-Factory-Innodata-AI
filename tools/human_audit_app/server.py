#!/usr/bin/env python3
"""Local human-audit web app (stdlib only). Usage:

    python tools/human_audit_app/server.py --data data/quick --items audit/items.json --auditor alice [--port 8765]

Verdicts (agree / disagree / unsure + note) are written to ``audit/<auditor>.json`` after every click.
Seed ``audit/items.json`` first with ``python scripts/seed_human_audit.py --data data/quick``.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent


def make_handler(data: Path, items: list[dict], out: Path):
    state = json.loads(out.read_text()) if out.exists() else {}
    ids = {i["task_id"] for i in items}

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/items":
                return self._send(200, json.dumps({"items": items, "state": state}).encode())
            if self.path.startswith("/img/"):
                p = (data / self.path[5:]).resolve()
                if data.resolve() in p.parents and p.exists():
                    return self._send(200, p.read_bytes(), mimetypes.guess_type(str(p))[0] or "image/png")
            self._send(404, b"{}")

        def do_POST(self):
            if self.path != "/api/save":
                return self._send(404, b"{}")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if body.get("task_id") not in ids or body.get("verdict") not in ("agree", "disagree", "unsure"):
                return self._send(400, b'{"error":"bad request"}')
            state[body["task_id"]] = {"verdict": body["verdict"], "note": str(body.get("note", ""))[:2000], "ts": time.time()}
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(state, indent=1))
            self._send(200, json.dumps({"saved": len(state)}).encode())

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    data, items = Path(a.data), json.loads(Path(a.items).read_text())
    out = Path(a.items).parent / f"{a.auditor}.json"
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(data, items, out))
    print(f"Audit app for {a.auditor}: http://127.0.0.1:{a.port}  (saving to {out})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
