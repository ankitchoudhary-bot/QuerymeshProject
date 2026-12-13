# Deploying QueryMesh on AWS (single EC2 + Docker Compose)

```
Internet --HTTPS--> Caddy --> /api/*  -> FastAPI (JWT, rate-limited by app limits)
                          \-> /       -> Gradio UI (queue-limited)
                     private network: OpenSearch (1 node), Redis
                     external APIs:   hosted LLM, Jina embeddings, (Langfuse)
```

## 0. Fix before you deploy (found while reviewing the repo)

1. **Rotate and remove the OpenSearch admin password in `run.py`.** It sits in
   comments in a *committed* file (`git grep V7#kP9` hits commit 15e0815). Delete
   `run.py`, change that password anywhere it is reused, and if the GitHub repo is
   public rewrite history (`git filter-repo --path run.py --invert-paths`) or make
   the repo private. `run.py` is now in `.gitignore`.
2. **Stop tracking bulk files:** `git rm -r --cached build data/pdfs data/docling_debug venv-packages.txt`
   (~380 tracked files are build output and data). `api.py` in the repo root is an
   unrelated toy "Research Paper API"; delete it. The real API is `querymesh/api`.
3. **Commit your working-tree changes** (Dockerfile, compose, `.gitignore`, MCP/vision
   files were modified but uncommitted) so the server builds what you tested.
4. **15 existing tests fail** (identical before and after this kit): `test_ui`,
   `test_streaming`, `test_graph_workflow`, `test_agents` (citation), `test_mcp_servers`,
   `test_api::test_valid_query...`, `test_auth_api::test_query_with_valid_token...`.
   They look like stale test doubles after `CitationAgent.build_citations` started
   returning a result object with `.answer` / `.citations`; the MCP `citation_server`
   may need the same update. Fix these before you claim tests/CI, and treat one
   real end-to-end query on the server (step 6) as the acceptance test.

## 1. What this kit changes in the code

| File | Change | Why |
|---|---|---|
| `querymesh/llm/openai_compat.py` (new) + `factory.py`, `settings.py` | `LLM_PROVIDER=openai_compatible` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`) | Only Ollama/Fake existed; Ollama is not practical on a CPU EC2 box |
| `querymesh/indexing/opensearch.py` | TLS now follows the URL scheme (`http://` -> no TLS) | `build_client` forced `use_ssl=True`, which breaks the compose OpenSearch (plain HTTP) |
| `querymesh/ui/gradio_app.py` | Binds via `GRADIO_SERVER_NAME`; request queue limits | Container networking; stop a public demo from running up the LLM bill |
| `docker-compose.prod.yml`, `deploy/Caddyfile`, `.env.example` | Prod stack: UI + API + OpenSearch + Redis + Caddy (auto-HTTPS) | Only 80/443 are public |
| `deploy/bootstrap_ec2.sh`, `deploy/copy_index.py`, `loadtest/locustfile.py` | Server setup, index copy, load test | |
| `tests/unit/test_llm_openai_compat.py` | 9 tests (all pass) | |

Existing `test_opensearch.py` and the new tests pass (22/22). Not tested here: Docker
builds, Caddy, a live OpenSearch/LLM (no Docker or network services in my sandbox).

## 2. AWS setup

1. Account hygiene: MFA, an IAM admin user (not root), and a **Budget alert (~$10)**.
2. Launch EC2: region `ap-south-1`, Ubuntu 24.04, **t3.large (8 GB)**, 30 GB gp3.
   Security group: inbound 80 and 443 from anywhere; 22 from **your IP only**.
3. Allocate an **Elastic IP** and associate it. Your hostname is
   `<elastic-ip>.sslip.io` (or point your own domain's A record at it).
4. SSH in, then:
   ```bash
   git clone https://github.com/ankitchoudhary-bot/QuerymeshProject.git && cd QuerymeshProject
   sudo bash deploy/bootstrap_ec2.sh && exit      # log back in for the docker group
   ```
5. Configure:
   ```bash
   cp .env.example .env && nano .env     # DOMAIN, LLM_*, JINA_API_KEY, JWT_SECRET_KEY (openssl rand -hex 32)
   chmod 600 .env
   ```
   **Set a monthly spend cap on the LLM provider key.** A public LLM endpoint is the
   one way this deployment can cost real money fast.
6. Start: `docker compose -f docker-compose.prod.yml up -d --build`
   and watch `docker compose -f docker-compose.prod.yml ps` until all are healthy.

## 3. Copy your index to the server

Ingestion (Docling, vision model) is too heavy for the instance, so build the index
locally and copy it:

```bash
# on your laptop (the local cluster you used for run.py: https://localhost:9200)
pip install opensearch-py
ssh -N -L 19200:127.0.0.1:9200 ubuntu@<elastic-ip> &
python deploy/copy_index.py --source-url https://localhost:9200 \
    --source-user admin --source-pass '<local password>' \
    --dest-url http://localhost:19200 --index querymesh-papers
```
It prints source/dest counts; they must match. Also copy the figure images the UI
shows: `scp -r data/images ubuntu@<elastic-ip>:~/QuerymeshProject/data/` (then
`docker compose -f docker-compose.prod.yml restart ui`).
The embeddings in the index must come from the same `JINA_EMBEDDING_MODEL` you
configure on the server.

## 4. Smoke tests

```bash
curl https://<domain>/api/v1/health            # {"status":"ok"}
curl https://<domain>/api/v1/ready             # graph_compiled: true
# Issue a token (JWT_SECRET_KEY must be set):
TOKEN=$(docker compose -f docker-compose.prod.yml exec -T api python -c \
 "from querymesh.auth.jwt_provider import issue_dev_token as t; print(t('demo',['query:submit'],expires_in_seconds=86400))")
curl -s https://<domain>/api/v1/query -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query":"What are the limitations of RAG?"}'
```
Then open `https://<domain>/` and ask a question in the UI. **This end-to-end query is
your acceptance test**: check the answer *and* that citations are returned (see 0.4).

## 5. Load test (gives you the resume numbers)

```bash
pip install locust && export TOKEN=...
locust -f loadtest/locustfile.py --host https://<domain> --headless -u 5 -r 1 -t 3m --csv results
```
Keep users low (every uncached request is real LLM spend). Report p50/p95 and error
rate from `results_stats.csv`, and measure cached vs uncached separately.

## 6. Day-2

* Logs: `docker compose -f docker-compose.prod.yml logs -f api ui`.
* Update: `git pull && docker compose -f docker-compose.prod.yml up -d --build`.
* Save money: `aws ec2 stop-instances` when you are not interviewing (Elastic IP
  keeps the address; an idle Elastic IP and the volume still cost a little).
* Not protected by this kit: per-IP rate limiting on the UI (Gradio queue limits
  only), backups of the OpenSearch volume (it can be rebuilt with `copy_index.py`),
  and Airflow (not deployed; keep ingestion local).

## 7. Resume bullet (fill in your own measured numbers)

> Deployed on AWS EC2 (Docker Compose, Caddy HTTPS, JWT-secured API); load-tested at
> [N] concurrent users with p50/p95 latency of [X]/[Y] ms and [Z]% errors.
