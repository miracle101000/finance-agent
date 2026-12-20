# UK Regtech Finance Agent

**What it is:** a local-first compliance analyst over UK Companies House data. Compliance teams, regtech builders, and researchers ask plain-English questions — *"how many active companies are in London?"*, *"what does section 1.15 require?"* — and get answers grounded in a 5.7M-row company warehouse plus VLM-indexed regulatory PDFs, with sources cited. Everything runs on your own hardware: no API keys, no token costs, full privacy.

**How it works:** VLM-indexed PDFs in Qdrant + a DuckDB warehouse, exposed through an MCP server and driven by a LangGraph agent on a local Ollama model. Fully observable (LangSmith) and containerized.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-1.20.4-DC244C?style=for-the-badge&logo=qdrant&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen3%3A14b-000000?style=for-the-badge&logo=ollama&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.0.1-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.7-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-FF6B4A?style=for-the-badge&logo=langgraph&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-2.4-000000?style=for-the-badge&logo=modelcontextprotocol&logoColor=white)
![LangSmith](https://img.shields.io/badge/LangSmith-evals-1C3C3C?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-memory-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Hugging%20Face](https://img.shields.io/badge/Embeddings-bge--small-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

## Architecture

```mermaid
flowchart LR
    U[User] --> G[graph.py<br>LangGraph agent]
    ST[LangGraph Studio<br>langgraph dev] --> G
    G -->|ChatOllama| O[Ollama<br>qwen3:14b]
    G -->|stdio or<br>streamable-http| M[mcp_server.py<br>MCPServer]
    M -->|inspect / SQL| D[(DuckDB<br>5.7M entities)]
    M -->|semantic search| Q[(Qdrant<br>627 chunks)]
    PDF[PDFs] --> I[index_pdfs.py<br>docling VLM] --> Q
    CSV[Companies House<br>snapshot CSVs] --> B[build_warehouse.py] --> D
    G -.->|checkpoints +<br>long-term memory| S[(SQLite<br>saver + store)]
    G -.->|traces + evals| L[LangSmith<br>AWS US]
```

| Layer | Tech | Notes |
|---|---|---|
| LLM | `qwen3:14b` via Ollama | Proper tool_calls; runs native (Metal GPU) |
| Agent | LangChain `create_agent` + LangGraph | `inject_memory_and_recover` middleware rescues bare-JSON calls |
| UI | `langgraph dev` → LangGraph Studio | chat, streaming, tool-call + state inspection |
| Memory | `AsyncSqliteSaver` + `AsyncSqliteStore` → `data/agent_checkpoints.sqlite` | checkpoints per `thread_id`; `remember` tool writes durable per-user facts |
| Tools | `MCPServer` (mcp 2.x), thin `ClientSession` in graph.py | stdio for dev, `streamable-http` in containers |
| Warehouse | DuckDB `companies_house_entities` | 5,695,206 rows, read-only, SELECT-guarded + `enable_external_access=false` |
| Vector DB | Qdrant (Docker, named volume) | 627 chunks, **hybrid** dense bge-small + BM25 sparse, RRF fusion |
| Indexing | docling VLM pipeline (granite_docling) | + HybridChunker, fastembed, uuid5 point IDs |
| Observability | LangSmith | auto-tracing via env vars; `aevaluate` harness |

## Repo layout

```
├── docker-compose.yml        # qdrant + mcp-server (+ agent profile)
├── Dockerfile                # app image (server or agent via entrypoint)
├── langgraph.json            # `langgraph dev` graph spec → Studio UI
├── requirements.txt          # pinned app deps
├── scripts/
│   ├── build_warehouse.py    # CSV snapshot → DuckDB warehouse (CH_CSV_GLOB override)
│   ├── bootstrap_sample_data.py  # tiny sample CSV + PDFs — runnable without real data
│   ├── indexing.py           # shared pipeline: convert/chunk/embed/upsert + gate
│   ├── index_pdfs.py         # fresh index → live collection (thin wrapper)
│   ├── sync_index.py         # re-indexing pipeline — incremental + blue-green
│   ├── migrate_hybrid.py     # dense-only collection → dense+BM25 hybrid (no re-VLM)
│   ├── eval_agent.py         # LangSmith eval harness (21 cases + 3 evaluators)
│   └── explore_csv.py        # CSV exploration
├── tests/test_sql_guard.py   # SQL guard unit tests (write/DDL/file-access blocked)
├── src/
│   ├── agent/graph.py        # LangGraph agent, thin mcp 2.x client, memory, chat loop
│   ├── agent/api.py          # FastAPI wrapper — /chat, /chat/stream, uploads
│   ├── agent/uploads.py      # PDF upload pipeline — validate/extract/index + gate
│   └── mcp_server/mcp_server.py  # MCPServer — 4 tools (3 canonical + uploads)
└── data/
    ├── pdfs/                 # source PDFs for indexing
    ├── companies_house/      # source CSV snapshot
    ├── processed/uk_regtech.duckdb
    └── agent_checkpoints.sqlite
```

## Quickstart

Prereqs: Docker Desktop, Ollama (`ollama pull qwen3:14b`), Python 3.14 venv with `pip install -r requirements.txt`.

```bash
# 1. Infra — Qdrant + MCP server (HTTP :8000)
docker compose up -d

# 2. Index PDFs → Qdrant (one-time, ~20 min VLM pass)
.venv/bin/python scripts/index_pdfs.py

# keep the index fresh (change detection + deletion, no re-VLM):
.venv/bin/python scripts/sync_index.py            # incremental: new/changed/deleted
.venv/bin/python scripts/sync_index.py --rebuild  # blue-green: gated alias swap

# --- no real data? bootstrap a tiny sample instead of steps 1-2 ---
.venv/bin/python scripts/bootstrap_sample_data.py
CH_CSV_GLOB='data/companies_house/sample-companies.csv' .venv/bin/python scripts/build_warehouse.py
# (point indexing.py's DEFAULT_PDFS at the generated sample PDFs)

# 3. Run the agent — host-side, tools over HTTP
MCP_HTTP_URL=http://localhost:8000/mcp .venv/bin/python src/agent/graph.py "your question"

# …or default stdio mode (spawns the server per session)
.venv/bin/python src/agent/graph.py "your question"
# (AGENT_THREAD_ID=<name> picks a separate conversation thread —
#  fresh threads prevent checkpointed history serving stale answers)

# …or fully containerized
docker compose --profile cli run --rm agent "your question"

# …or as an HTTP service (FastAPI + SSE streaming)
.venv/bin/python src/agent/api.py        # serves :8080
curl -X POST :8080/chat -d '{"question":"...","thread_id":"u1"}' \
     -H 'Content-Type: application/json'
# POST /chat/stream streams tool start/end + model tokens over SSE

# document uploads (multipart):
curl -X POST :8080/chat/upload -F "file=@doc.pdf" -F "question=summarize this"
curl -X POST :8080/chat/upload -F "file=@doc.pdf"     # no question → ack + offers
curl -X POST :8080/ingest      -F "file=@doc.pdf"     # permanent add, relevance-gated

# 4. Chat UI — dev server + hosted Studio frontend
pip install "langgraph-cli[inmem]"
.venv/bin/langgraph dev --no-browser --port 2024
# then open: https://aws.smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

Interactive chat: run `graph.py` with no args → prompt loop, empty line quits. Memory persists per `thread_id` ("cli" by default).

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `LANGCHAIN_API_KEY` | — | LangSmith key (service or personal) |
| `LANGCHAIN_ENDPOINT` | — | `https://aws.api.smith.langchain.com` (region-locked!) |
| `LANGCHAIN_PROJECT` | — | trace project name (`finance-agent`) |
| `LANGCHAIN_TRACING_V2` | `false` | `true` enables tracing |
| `MCP_TRANSPORT` | `stdio` | `streamable-http` for server mode |
| `MCP_HTTP_URL` | — | agent connects over HTTP when set, e.g. `http://localhost:8000/mcp` |
| `MCP_HOST` / `MCP_PORT` | `127.0.0.1` / `8000` | server bind |
| `QDRANT_URL` | `http://localhost:6333` | `http://qdrant:6333` inside compose |
| `DUCKDB_PATH` | `data/processed/uk_regtech.duckdb` | warehouse location |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | set to `http://host.docker.internal:11434` in-container |
| `AGENT_USER_ID` | `local-user` | namespaces long-term memory (`("memories", user_id)`) |
| `AGENT_THREAD_ID` | `cli` | conversation thread — a fresh id starts clean history (demos, tests) |
| `JUDGE_MODEL` | `qwen3:14b` | eval judge model — set a different local model to reduce self-grading bias |
| `CH_CSV_GLOB` | real CH snapshot glob | `build_warehouse.py` source override (used by `bootstrap_sample_data.py` flow) |

Copy `.env` with the `LANGCHAIN_*` block — tracing activates automatically once the key is set.

## Evals

```bash
.venv/bin/python scripts/eval_agent.py
```

Creates/uses the `finance-agent-golden` dataset (21 cases, dedupe-aware) and runs `aevaluate` with three evaluators: `right_tool` (expected MCP tool called), `answer_contains` (required facts in answer), `judge_faithful` (an LLM grades whether the answer is supported by tool outputs — judged against tool-call args + results). Judge defaults to qwen3:14b; set `JUDGE_MODEL` to a different local model to avoid self-grading bias. Each run becomes an experiment in LangSmith, comparable side-by-side on the dataset view.

![LangSmith experiment results — tool selection perfect, judge catching real retrieval + faithfulness misses](docs/langsmith-eval-results.png)

*Earlier 6-case experiment `finance-agent-eval-c0a22752` (screenshot): perfect tool selection, two red cells — the "section 1.15" retrieval miss and a faithfulness flag on a padded answer. The 21-case re-run after the hybrid + `section_refs` fixes keeps `right_tool` at 21/21.*

## Implementation notes / gotchas

- **`index_pdfs.py` monkeypatch**: granite_docling emits degenerate bboxes (`t==b` zero-area and `l>r` inverted) that crash `ImageRef.from_pil`/`crop` — upstream bug [docling#2763](https://github.com/docling-project/docling/issues/2763), fix PR still open. The script patches `Image.crop` + `ImageRef.from_pil` to tolerate them; remove when upstream ships.
- **Point IDs are `uuid5`** — deterministic, so re-indexing upserts rather than duplicates (this is what makes `sync_index.py` safe to re-run).
- **`inject_memory_and_recover` middleware**: does two jobs per model call — injects stored user facts (`store.asearch` over `("memories", user_id)`) into the system message, and rescues bare-JSON tool calls (a qwen2.5-coder quirk, kept as safety net).
- **mcp 2.x, no adapter**: `FastMCP` was removed in mcp 2.x → server uses `MCPServer` (`run(transport=..., host=..., port=...)` for HTTP). `langchain-mcp-adapters` pins `mcp<2` so `graph.py` uses a thin `ClientSession` wrapper instead — persistent session per process, JSON-schema → pydantic `args_schema` per tool. This also unblocks `langgraph dev` (`langgraph-api` requires `mcp>=2.3`).
- **Checkpointer/session lifecycle**: use `AsyncSqliteSaver.from_conn_string(...)` as a context manager — an unclosed aiosqlite connection orphans a non-daemon thread and hangs interpreter shutdown. Same for the MCP session: `close_mcp_session()` in `main()`'s `finally` — an unclosed `AsyncExitStack` leaves anyio tasks pending and `asyncio.run` never returns.
- **SQL guard is layered, not a sandbox**: keyword blacklist (writes/DDL) + `read_only=True` + `enable_external_access=false` (blocks `read_csv`/`glob`/`EXPORT` file functions at the engine). Fine for a personal local tool; a hostile multi-tenant deployment would want a real query parser/allowlist.
- **LangSmith keys are region-locked**: org on `aws.smith.langchain.com` → keys only work against `aws.api.smith.langchain.com`. 403 ≠ bad key — check the endpoint first.

## Production path (what a funded build would swap)

Same architecture — money changes *who owns each box*, not the agent core:

| Your stack | Company build | Why |
|---|---|---|
| Ollama + qwen3:14b | Claude/GPT via API (or vLLM on GPU nodes if self-hosting) | Tool-call quality + no GPU babysitting |
| DuckDB file | Postgres/Snowflake/BigQuery (+ dbt for transforms) | Concurrent users, row-level security |
| Docker-compose Qdrant | Qdrant Cloud / Pinecone (or managed Elastic) | HA, backups, no volume babysitting |
| docling on your M-chip | LlamaParse / Azure Document Intelligence / Reducto — GPU workers behind a queue | Throughput + no monkeypatching someone else's bug |
| `index_pdfs.py` script | `sync_index.py` (incremental + blue-green + gate) → then Airflow/Dagster DAG on a schedule | Manifest-tracked changes, gated swaps, scheduled runs |
| SQLite memory | Postgres checkpointer + Redis cache | Multi-replica, real TTL |
| `graph.py` + CLI | `api.py` (FastAPI + SSE, built) → then agent-chat-ui / React frontend | Real users |
| `AGENT_USER_ID` env | JWT auth → `sub` claim namespaces memory + tenant-scoped vector namespaces | Security, GDPR delete |
| eval script run by hand | CI gate: `aevaluate` on PR, scores must not regress | The eval harness is already the industry pattern — just enforced |
| `langgraph dev` | LangGraph Platform (hosted deployment) or plain K8s | `langgraph.json` is already production-shaped |
| LangSmith Cloud | same | Already the enterprise choice |

## Known limitations

- ~~Lexical lookups miss~~ **fixed in two rounds**: dense+BM25 hybrid (RRF fusion, `migrate_hybrid.py`) improved recall broadly, but the 21-case re-eval showed "section 1.15" *still* missed — BM25 tokenizes "1.15" into terms shared with "1.1"/"7.1"/financial figures. Final fix: `section_refs` keyword field indexed per chunk + hard filter when a query cites a numbered section (`mcp_server.py`). The eval→fix→re-eval loop caught what the first fix couldn't.
- **14B model pads answers** — occasional unsupported details on mixed questions (`judge_faithful` catches them).
- **Uploads are quarantined by design** — user PDFs index into `user_uploads`, never the canonical collection; retrieval marks them "USER UPLOAD"; doc text is treated as untrusted data (prompt-injection surface), and the `/ingest` relevance gate is heuristic — canonical promotion would be a human-review step in production. Validation covers magic bytes, size/page caps, and uuid filenames (no path traversal).
- **No real auth on the MCP HTTP endpoint** — it's a local tool.
- **`langgraph dev` memory is separate** — the platform supplies its own in-memory store; `remember` facts saved via the CLI's SQLite store don't appear in Studio sessions (and vice versa).
- **Chainlit was dropped** — it pins `mcp<2.0.0` (conflicts with the 2.x migration) and its static-asset serving crashes on Python 3.14 regardless.
- **`indexed_vectors_count: 0`** in Qdrant is normal — HNSW builds above 10k points.
