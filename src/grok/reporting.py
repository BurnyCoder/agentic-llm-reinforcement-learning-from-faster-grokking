"""Loopback-only monitor for the newest session log. No logs are written into the static site.

Run with PYTHONPATH=src and python -m grok.reporting from the project root.
Reference https://docs.python.org/3.12/library/http.server.html#http.server.BaseHTTPRequestHandler
"""

import argparse
import gzip
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LOGS = ROOT / "logs"
ASSETS = {
    "/": "index.html",
    "/index.html": "index.html",
    "/style.css": "style.css",
    "/app.js": "app.js",
    "/scoring.html": "scoring.html",
    "/data.json": "data.json",
}
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".json": "application/json"}


def _latest(logs: Path) -> Path | None:
    """Choose one session by modification time. Never follow links to unrelated files."""
    if not logs.is_dir() or logs.is_symlink() or logs.is_junction():
        return None
    files = (p for p in logs.glob("*.jsonl") if not p.is_symlink() and p.is_file())
    return max(files, default=None, key=lambda p: (p.stat().st_mtime_ns, p.name))


def _records(path: Path) -> list[dict]:
    """Decode lines separately so a malformed line cannot hide a valid later observation."""
    records = []
    with path.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line.decode("utf-8-sig"))
                if isinstance(row, dict) and isinstance(row.get("event"), str):
                    # Reject non-finite floats from failed trials. Browsers require strict JSON.
                    json.dumps(row, allow_nan=False)
                    records.append(row)
            except (ValueError, RecursionError):
                # The last record can be partial. The next poll will read the completed line.
                continue
    return records


def latest_events(logs: Path = LOGS) -> list[dict]:
    """Expose the current session to local readers without ever combining different sessions."""
    path = _latest(logs)
    return _records(path) if path else []


def make_server(port: int = 8765, logs: Path = LOGS) -> ThreadingHTTPServer:
    """Bind the allowlisted UI to IPv4 loopback. Keep the directory out of HTTP request parameters."""

    class Monitor(BaseHTTPRequestHandler):
        """Serve the public dashboard and a separate, local-only stream of private data."""

        def _local(self) -> bool:
            """Reject remote Host and Origin values even when traffic reaches the loopback socket."""
            addresses = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
            host = self.headers.get("Host", "")
            return (
                host in addresses
                and self.headers.get("Origin") in (None, f"http://{host}")
                and self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin")
            )

        def _send(self, body: bytes, kind: str) -> None:
            """Block cross-origin embedding and external resources. Scoring uses inline illustration code."""
            self.send_response(200)
            # Compress the large, frequently polled JSON for clients offering plain gzip.
            # https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Accept-Encoding
            if kind == TYPES[".json"]:
                self.send_header("Vary","Accept-Encoding")
                offered = self.headers.get("Accept-Encoding","").lower().split(",")
                if "gzip" in (codec.strip() for codec in offered):
                    body = gzip.compress(body,compresslevel=2,mtime=0)
                    self.send_header("Content-Encoding","gzip")
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            policy = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
            policy += "; img-src 'self' data:"
            if self.path.split("?")[0] == "/scoring.html":
                policy += "; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
            self.send_header("Content-Security-Policy", policy)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            """Only the fixed events path can read a log. The public data file never includes raw logs."""
            if not self._local():
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            try:
                if path == "/events":
                    payload = json.dumps(latest_events(logs), allow_nan=False).encode()
                    self._send(payload, TYPES[".json"])
                    return
                if path not in ASSETS:
                    self.send_error(404)
                    return
                item = DOCS / ASSETS[path]
                if item.is_symlink() or not item.is_file():
                    self.send_error(404)
                    return
                self._send(item.read_bytes(), TYPES[item.suffix])
            except (BrokenPipeError, ConnectionResetError):
                return
            except OSError:
                self.send_error(503, "Session or asset unavailable")

        def log_message(self, format, *args):
            """Keep poll traffic and request parameters out of experiment logs."""

    return ThreadingHTTPServer(("127.0.0.1", port), Monitor)


def main() -> None:
    """Start the local browser endpoint without an upload step or remote network listener."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--logs", type=Path, default=LOGS, help="Local directory of session JSONL files")
    args = parser.parse_args()
    with make_server(args.port, args.logs) as server:
        print(f"Local monitor http://127.0.0.1:{server.server_port}/ · press Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
