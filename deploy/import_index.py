#!/usr/bin/env python3
"""Import a file made by export_index.py into OpenSearch. Standard library
only, so it runs directly on the server's Python (no pip needed):

  python3 deploy/import_index.py querymesh-index.jsonl.gz
  python3 deploy/import_index.py querymesh-index.jsonl.gz --recreate   # replace existing

Defaults to http://localhost:9200 (the server publishes OpenSearch on
loopback only).
"""
import argparse
import gzip
import json
import urllib.error
import urllib.request


def call(url, method, body=None, content_type="application/json"):
    data = body.encode("utf-8") if isinstance(body, str) else body
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url} failed: HTTP {e.code} {e.read().decode()[:500]}")


def bulk(base, index, docs):
    lines = []
    for d in docs:
        lines.append(json.dumps({"index": {"_index": index, "_id": d["_id"]}}))
        lines.append(json.dumps(d["_source"]))
    res = call(f"{base}/_bulk", "POST", "\n".join(lines) + "\n", "application/x-ndjson")
    if res.get("errors"):
        bad = [i for i in res["items"] if i["index"].get("error")][:3]
        raise SystemExit(f"bulk errors, e.g.: {json.dumps(bad)[:600]}")


def import_file(path, base="http://localhost:9200", index=None, recreate=False, batch=100):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())["_meta"]
        index = index or meta["index"]
        exists = True
        try:
            urllib.request.urlopen(urllib.request.Request(f"{base}/{index}", method="HEAD"), timeout=30)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            exists = False
        if exists:
            if not recreate:
                raise SystemExit(f"index {index} already exists; re-run with --recreate to replace it")
            call(f"{base}/{index}", "DELETE")
        call(f"{base}/{index}", "PUT",
             json.dumps({"settings": {"index": meta["settings"]}, "mappings": meta["mappings"]}))
        n, buf = 0, []
        for line in f:
            buf.append(json.loads(line))
            if len(buf) >= batch:
                bulk(base, index, buf); n += len(buf); buf = []
        if buf:
            bulk(base, index, buf); n += len(buf)
    call(f"{base}/{index}/_refresh", "POST")
    count = call(f"{base}/{index}/_count", "GET")["count"]
    print(f"imported={n} index_count={count} expected={meta['doc_count']}")
    if count != meta["doc_count"]:
        raise SystemExit("COUNT MISMATCH")
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--url", default="http://localhost:9200")
    ap.add_argument("--index")
    ap.add_argument("--recreate", action="store_true")
    a = ap.parse_args()
    import_file(a.file, a.url, a.index, a.recreate)
