"""Round-trip test for deploy/export_index.py -> deploy/import_index.py using a
fake source client and a tiny in-process fake OpenSearch HTTP server."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

_DEPLOY = Path(__file__).resolve().parents[2] / "deploy"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _DEPLOY / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeSource:
    def __init__(self, docs):
        self.docs = docs
        self.indices = self
        self._info = {"settings": {"index": {
            "number_of_shards": "1", "number_of_replicas": "1", "uuid": "x", "knn": "true",
            "analysis": {"analyzer": {"scientific_english": {"type": "custom", "tokenizer": "standard"}}}}},
            "mappings": {"properties": {"text": {"type": "text", "analyzer": "scientific_english"}}}}

    def get(self, index):
        return {index: self._info}

    def count(self, index):
        return {"count": len(self.docs)}


class _FakeOpenSearch(BaseHTTPRequestHandler):
    store: dict = {"index": None, "docs": {}, "created": None}

    def log_message(self, *a):  # silence
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        self._send(200 if self.store["index"] else 404, {})

    def do_PUT(self):
        n = int(self.headers.get("Content-Length", 0))
        self.store["created"] = json.loads(self.rfile.read(n))
        self.store["index"] = self.path.strip("/")
        self._send(200, {"acknowledged": True})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n).decode()
        if self.path.endswith("/_bulk"):
            lines = [json.loads(x) for x in raw.strip().split("\n")]
            for action, src in zip(lines[::2], lines[1::2]):
                self.store["docs"][action["index"]["_id"]] = src
            self._send(200, {"errors": False, "items": []})
        else:
            self._send(200, {})

    def do_GET(self):
        self._send(200, {"count": len(self.store["docs"])})


@pytest.mark.unit
def test_export_then_import_round_trip(tmp_path, monkeypatch) -> None:
    pytest.importorskip("opensearchpy")
    from opensearchpy import helpers

    docs = [{"_id": f"c{i}", "_source": {"text": f"chunk {i}", "embedding": [0.1, 0.2]}} for i in range(250)]
    monkeypatch.setattr(helpers, "scan", lambda client, **kw: iter(docs))

    exp, imp = _load("export_index"), _load("import_index")
    bundle = str(tmp_path / "idx.jsonl.gz")
    assert exp.export_index(_FakeSource(docs), "querymesh-papers", bundle) == 250

    _FakeOpenSearch.store = {"index": None, "docs": {}, "created": None}
    server = HTTPServer(("127.0.0.1", 0), _FakeOpenSearch)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        assert imp.import_file(bundle, base=base, batch=100) == 250
    finally:
        server.shutdown()

    created = _FakeOpenSearch.store["created"]["settings"]["index"]
    assert "analysis" in created                      # custom analyzer survives
    assert created["number_of_replicas"] == 0         # single node
    assert "uuid" not in created                      # runtime-only settings dropped
    assert _FakeOpenSearch.store["docs"]["c7"]["embedding"] == [0.1, 0.2]


@pytest.mark.unit
def test_reindex_discovers_ids_from_pdf_names(tmp_path) -> None:
    mod = _load("reindex_pdfs")
    for name in ("2012.10055v2.pdf", "1904.07904v1.pdf", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert mod.discover_ids(str(tmp_path)) == ["1904.07904v1", "2012.10055v2"]
