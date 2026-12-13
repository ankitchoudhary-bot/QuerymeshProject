"""Load test for the QueryMesh API.

  pip install locust
  export TOKEN=...   # see DEPLOYMENT.md, "Issue a token"
  locust -f loadtest/locustfile.py --host https://<your-domain> \
         --headless -u 5 -r 1 -t 3m --csv results

Use a SMALL user count: every uncached request makes real LLM calls (money).
Queries below are distinct so the Redis cache does not hide real latency;
re-run once with the same queries to measure the cached path separately.
"""
import itertools
import os

from locust import HttpUser, between, task

QUERIES = [
    "What are the limitations of retrieval-augmented generation?",
    "How is speaker diarization evaluated?",
    "What datasets are used to train diarization models?",
    "How does reciprocal rank fusion combine rankings?",
    "What are common failure modes of dense retrieval?",
    "How do cross-encoders differ from bi-encoders?",
]
_cycle = itertools.cycle(QUERIES)


class QueryMeshUser(HttpUser):
    wait_time = between(2, 5)

    @task
    def ask(self):
        self.client.post(
            "/api/v1/query",
            json={"query": next(_cycle), "max_retries": 1},
            headers={"Authorization": f"Bearer {os.environ['TOKEN']}"},
            timeout=120,
            name="/api/v1/query",
        )

    @task(1)
    def ready(self):
        self.client.get("/api/v1/ready", name="/api/v1/ready")
