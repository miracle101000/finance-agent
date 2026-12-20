# UK Regtech Finance Agent

A local-first agentic stack over UK Companies House data: VLM-indexed PDFs in Qdrant + a 5.7M-row DuckDB warehouse, exposed through an MCP server and driven by a LangGraph agent on a local Ollama model. Fully observable (LangSmith) and containerized.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-1.20.4-DC244C?style=for-the-badge&logo=qdrant&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen3%3A14b-000000?style=for-the-badge&logo=ollama&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.0.1-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![LangChain](https://img.shields.io/badge/LangChain-1.7-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-FF6B4A?style=for-the-badge&logo=langgraph&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-1.30-000000?style=for-the-badge&logo=modelcontextprotocol&logoColor=white)
![LangSmith](https://img.shields.io/badge/LangSmith-evals-1C3C3C?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-memory-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Hugging%20Face](https://img.shields.io/badge/Embeddings-bge--small-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

## Architecture

```mermaid
flowchart LR
    U[User] --> G[graph.py<br>LangGraph agent]
    G -->|ChatOllama| O[Ollama<br>qwen3:14b]
    G -->|stdio or<br>streamable-http| M[mcp_server.py<br>FastMCP]
    M -->|inspect / SQL| D[(DuckDB<br>5.7M entities)]
    M -->|semantic search| Q[(Qdrant<br>627 chunks)]
    PDF[PDFs] --> I[index_pdfs.py<br>docling VLM] --> Q
    CSV[Companies House<br>snapshot CSVs] --> B[build_warehouse.py] --> D
    G -.->|AsyncSqliteSaver| S[(SQLite<br>memory)]
    G -.->|traces + evals| L[LangSmith<br>AWS US]
```

| Layer | Tech | Notes |
|---|---|---|
| LLM | `qwen3:14b` via Ollama | Proper tool_calls; runs native (Metal GPU) |
| Agent | LangChain `create_agent` + LangGraph | `recover_tool_call` middleware rescues bare-JSON calls |
| Memory | `AsyncSqliteSaver` → `data/agent_checkpoints.sqlite` | Survives restarts; `thread_id` = conversation |
| Tools | FastMCP server | stdio for dev, `streamable-http` in containers |
| Warehouse | DuckDB `companies_house_entities` | 5,695,206 rows, read-only, SELECT-guarded |
| Vector DB | Qdrant (Docker, named volume) | 627 chunks, bge-small-en-v1.5 (384-d, cosine) |
| Indexing | docling VLM pipeline (granite_docling) | + HybridChunker, fastembed, uuid5 point IDs |
| Observability | LangSmith | auto-tracing via env vars; `aevaluate` harness |

## Repo layout

```
├── docker-compose.yml        # qdrant + mcp-server (+ agent profile)
├── Dockerfile                # app image (server or agent via entrypoint)
├── requirements.txt          # pinned app deps
├── scripts/
│   ├── build_warehouse.py    # CSV snapshot → DuckDB warehouse
│   ├── index_pdfs.py         # docling VLM → chunks → Qdrant (+workarounds, see below)
│   ├── eval_agent.py         # LangSmith eval harness (dataset + 3 evaluators)
│   └── explore_csv.py        # CSV exploration
├── src/
│   ├── agent/graph.py        # LangGraph agent, MCP client, checkpointer, chat loop
│   └── mcp_server/mcp_server.py  # FastMCP server — 3 tools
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

# 3. Run the agent — host-side, tools over HTTP
MCP_HTTP_URL=http://localhost:8000/mcp .venv/bin/python src/agent/graph.py "your question"

# …or default stdio mode (spawns the server per session)
.venv/bin/python src/agent/graph.py "your question"

# …or fully containerized
docker compose --profile cli run --rm agent "your question"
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

Copy `.env` with the `LANGCHAIN_*` block — tracing activates automatically once the key is set.

## Evals

```bash
.venv/bin/python scripts/eval_agent.py
```

Creates/uses the `finance-agent-golden` dataset (6 cases) and runs `aevaluate` with three evaluators: `right_tool` (expected MCP tool called), `answer_contains` (required facts in answer), `judge_faithful` (qwen3:14b grades whether the answer is supported by tool outputs — judged against tool-call args + results). Each run becomes an experiment in LangSmith, comparable side-by-side on the dataset view.

![LangSmith experiment results — right_tool 6/6, judge_faithful catching real retrieval + faithfulness misses](docs/langsmith-eval-results.png)

*Experiment `finance-agent-eval-c0a22752`: tool selection is perfect; the two red cells are real findings — a lexical-lookup retrieval miss on "section 1.15" and a faithfulness flag on a padded mixed answer.*

## Implementation notes / gotchas

- **`index_pdfs.py` monkeypatch**: granite_docling emits degenerate bboxes (`t==b` zero-area and `l>r` inverted) that crash `ImageRef.from_pil`/`crop` — upstream bug [docling#2763](https://github.com/docling-project/docling/issues/2763), fix PR still open. The script patches `Image.crop` + `ImageRef.from_pil` to tolerate them; remove when upstream ships.
- **`if __name__ == "__main__"` is required** in `index_pdfs.py`: `upload_collection(parallel=2)` spawns workers on macOS that re-import `__main__` — unguarded code re-ran the whole 20-min conversion per worker.
- **Point IDs are `uuid5`** — deterministic, so re-indexing upserts rather than duplicates.
- **`recover_tool_call` middleware**: qwen2.5-coder emitted tool calls as bare JSON content; the middleware converts them into real `tool_calls`. Unneeded on qwen3 but kept as a safety net.
- **Checkpointer lifecycle**: use `AsyncSqliteSaver.from_conn_string(...)` as a context manager — an unclosed aiosqlite connection orphans a non-daemon thread and hangs interpreter shutdown.
- **SQL guard is not a sandbox**: keyword blacklist blocks writes/DDL but DuckDB file functions (`read_csv`, `glob`, `EXPORT`) are still callable inside SELECT. `read_only=True` protects the DB, not the filesystem. Personal-use acceptable.
- **LangSmith keys are region-locked**: org on `aws.smith.langchain.com` → keys only work against `aws.api.smith.langchain.com`. 403 ≠ bad key — check the endpoint first.

## Known limitations

- **Lexical lookups miss** — "section 1.15"-style queries don't surface well under bge-small semantic search (evals caught this reproducibly).
- **14B model pads answers** — occasional unsupported details on mixed questions (`judge_faithful` catches them).
- **No real auth on the MCP HTTP endpoint** — it's a local tool.
- **`indexed_vectors_count: 0`** in Qdrant is normal — HNSW builds above 10k points.
