#!/usr/bin/env python
"""Copy an OpenSearch index (settings + mapping + documents) from one cluster
to another -- e.g. your local https/security-enabled cluster -> the EC2 one
through an SSH tunnel. Ingestion (Docling + vision model) is too heavy to
re-run on the server, so build the index locally and copy it.

  pip install opensearch-py
  ssh -N -L 19200:127.0.0.1:9200 ubuntu@<ec2-ip> &      # tunnel to the EC2 OpenSearch
  python deploy/copy_index.py \
      --source-url https://localhost:9200 --source-user admin --source-pass '...' \
      --dest-url http://localhost:19200 --index querymesh-papers

(Untested against a live cluster -- try on a small index first.)
"""
import argparse

from opensearchpy import OpenSearch, helpers


def client(url, user=None, password=None):
    return OpenSearch(
        hosts=[url],
        http_auth=(user, password) if user else None,
        use_ssl=url.startswith("https"),
        verify_certs=False,
        ssl_show_warn=False,
        timeout=60,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-url", required=True)
    ap.add_argument("--source-user")
    ap.add_argument("--source-pass")
    ap.add_argument("--dest-url", required=True)
    ap.add_argument("--dest-user")
    ap.add_argument("--dest-pass")
    ap.add_argument("--index", default="querymesh-papers")
    a = ap.parse_args()

    src = client(a.source_url, a.source_user, a.source_pass)
    dst = client(a.dest_url, a.dest_user, a.dest_pass)

    info = src.indices.get(index=a.index)[a.index]
    settings = info.get("settings", {}).get("index", {})
    keep = {k: v for k, v in settings.items()
            if k in ("number_of_shards", "number_of_replicas", "knn", "knn.algo_param.ef_search")}
    keep["number_of_replicas"] = 0  # single node
    if dst.indices.exists(index=a.index):
        raise SystemExit(f"{a.index} already exists on destination; delete it first.")
    dst.indices.create(index=a.index, body={"settings": {"index": keep}, "mappings": info["mappings"]})

    actions = ({"_index": a.index, "_id": h["_id"], "_source": h["_source"]}
               for h in helpers.scan(src, index=a.index))
    ok, errors = helpers.bulk(dst, actions, chunk_size=200, raise_on_error=False)
    dst.indices.refresh(index=a.index)
    print(f"copied={ok} errors={len(errors)} dest_count={dst.count(index=a.index)['count']} "
          f"source_count={src.count(index=a.index)['count']}")


if __name__ == "__main__":
    main()
