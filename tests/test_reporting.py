"""Model-free publication and privacy checks. All live requests use a temporary loopback server."""

import gzip
import json
import os
from http.client import HTTPConnection
from threading import Thread

import pytest

from grok.reporting import DOCS, latest_events, make_server


def test_static_release_has_only_reviewed_measurements():
    """Public releases have an allowlist, including when private traces exist on disk."""
    data = json.loads((DOCS / "data.json").read_text(encoding="utf-8"))
    assert set(data) == {"events", "completed"}
    assert all(1 <= i <= 52 for i in data["completed"])
    fields = {"time", "experiment", "event", "train", "validation", "seconds", "loss",
              "elapsed", "update", "reward", "status", "phase", "peak_mib",
              "attempt", "sample", "budget", "spread"}
    for row in data["events"]:
        assert row["event"] in {"snapshot", "outcome"}
        assert set(row) <= fields
        assert 1 <= row["experiment"] <= 52
        if row.get("phase") == "calibration":
            assert row["event"] == "snapshot" and "reward" not in row
            assert 0 <= row["attempt"] <= 1 and 1 <= row["sample"] <= 3


def test_latest_file_preserves_every_valid_record(tmp_path):
    """A writer may still be appending UTF-8 bytes when the browser polls."""
    assert latest_events(tmp_path) == []
    older = tmp_path / "z.jsonl"
    older.write_text('{"event":"old","experiment":2}\n')
    os.utime(older, (1, 1))
    current = tmp_path / "a.jsonl"
    prompt = {"event": "prompt", "experiment": 1, "messages": ["π" * 10000]}
    current.write_bytes(
        json.dumps(prompt, ensure_ascii=False).encode()
        + b'\ninvalid\n[]\n{"event":"snapshot","loss":NaN}\n{"event":"resp'
    )
    assert latest_events(tmp_path) == [prompt]
    with current.open("ab") as stream:
        stream.write(b'onse","experiment":1,"content":"ok"}\n')
    assert latest_events(tmp_path)[-1]["content"] == "ok"


def test_skip_link_outside_logs(tmp_path):
    """A log link must never turn the monitor into a file reader."""
    logs = tmp_path / "logs"
    logs.mkdir()
    private = tmp_path / "private"
    private.write_text('{"event":"private","experiment":3}\n')
    try:
        (logs / "latest.jsonl").symlink_to(private)
    except OSError:
        pytest.skip("This OS user cannot create symbolic links")
    assert latest_events(logs) == []


def test_server_is_local_and_has_no_directory_listing(tmp_path):
    """The CLI serves only the study UI and a same-origin, uncached event feed."""
    example = {"time": "2027-01-01T10:00:00Z", "event": "prompt", "experiment": 1,
               "messages": ["PRIVATE_TEXT"]}
    (tmp_path / "latest.jsonl").write_text(json.dumps(example) + "\n")
    with make_server(port=0, logs=tmp_path) as server:
        assert server.server_address[0] == "127.0.0.1"
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(path, **headers):
            # The dashboard can include a full training trace while the local GPU is busy.
            client = HTTPConnection(*server.server_address, timeout=20)
            try:
                client.request("GET", path, headers=headers)
                response = client.getresponse()
                return response.status, response.headers, response.read()
            finally:
                client.close()

        try:
            code, headers, body = request("/events")
            assert code == 200 and json.loads(body) == [example]
            assert headers["Cache-Control"] == "no-store"
            assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
            assert "Access-Control-Allow-Origin" not in headers
            for path in ("/", "/index.html", "/app.js", "/style.css", "/scoring.html"):
                status, _, page = request(path)
                assert status == 200 and b"PRIVATE_TEXT" not in page
            for path in ("/data.json", "/events"):
                status, headers, payload = request(path, **{"Accept-Encoding":"gzip, deflate"})
                assert status == 200 and headers["Content-Encoding"] == "gzip"
                decoded = gzip.decompress(payload)
                if path == "/data.json":
                    assert decoded == (DOCS / "data.json").read_bytes()
                    assert b"PRIVATE_TEXT" not in decoded
                else:
                    assert json.loads(decoded) == [example]
            assert request("/events", **{"Accept-Encoding":"gzip;q=0"})[1]["Content-Encoding"] is None
            for path in ("/.env", "/logs/latest.jsonl", "/../.env", "/unknown", "/%2E%2E/.env"):
                assert request(path)[0] == 404
            assert request("/events", Host="example.org")[0] == 403
            assert request("/events", Origin="https://example.org")[0] == 403
            assert request("/events", **{"Sec-Fetch-Site": "cross-site"})[0] == 403
        finally:
            server.shutdown()
            worker.join(timeout=3)
