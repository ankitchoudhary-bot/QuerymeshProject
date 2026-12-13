#!/usr/bin/env python
"""Export an OpenSearch index (settings, mapping, every document with its
embedding) into ONE compressed file you can carry to the server.

Run on your PC, against the cluster you ingested into:

  pip install opensearch-py
  python deploy/export_index.py --url https://localhost:9200 \
      --user admin --password '<local password>' --index querymesh-papers \
      --out querymesh-index.jsonl.gz

Format: line 1 = {"_meta": {index, settings, mappings, doc_count}}, then one
{"_id":..., "_source":...} object per line. Settings keep the custom
`analysis` block (e.g. the scientific_english analyzer) -- without it the
mapping cannot be recreated.
"""
import argparse
import gzip
import json

KEEP_SETTINGS = ("analysis", "knn", "knn.algo_param.ef_search", "number_of_shards")


def clean_settings(index_settings: dict) -> dict:
    kept = {k: v for k, v in index_settings.items() if k in KEEP_SETTINGS}
    kept["number_of_replicas"] = 0  # single-node server
    return kept


def export_index(client, index: str, out_path: str) -> int:
    from opensearchpy import helpers

    info = client.indices.get(index=index)[index]
    meta = {
        "index": index,
        "settings": clean_settings(info.get("settings", {}).get("index", {})),
        "mappings": info["mappings"],
        "doc_count": client.count(index=index)["count"],
    }
    n = 0
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}) + "\n")
        for hit in helpers.scan(client, index=index, size=200):
            f.write(json.dumps({"_id": hit["_id"], "_source": hit["_source"]}) + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--user")
    ap.add_argument("--password")
    ap.add_argument("--index", default="querymesh-papers")
    ap.add_argument("--out", default="querymesh-index.jsonl.gz")
    a = ap.parse_args()

    from opensearchpy import OpenSearch

    client = OpenSearch(
        hosts=[a.url],
        http_auth=(a.user, a.password) if a.user else None,
        use_ssl=a.url.startswith("https"),
        verify_certs=False,
        ssl_show_warn=False,
        timeout=60,
    )
    n = export_index(client, a.index, a.out)
    print(f"exported {n} documents -> {a.out}")


if __name__ == "__main__":
    main()
