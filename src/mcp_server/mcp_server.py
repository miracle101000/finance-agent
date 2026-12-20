import os
import re
from pathlib import Path

import duckdb
from mcp.server.mcpserver import MCPServer
from qdrant_client import QdrantClient, models

mcp = MCPServer("uk-regtech-compliance-mcp")

DB_PATH = Path(
    os.environ.get(
        "DUCKDB_PATH",
        Path(__file__).resolve().parents[2] / "data/processed/uk_regtech.duckdb",
    )
)
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
# Queries go through the alias so blue-green re-index swaps are transparent.
COLLECTION_NAME = "companies_house_docs-live"
# User uploads live in a separate quarantine collection — user content never
# merges with canonical Companies House data.
UPLOADS_COLLECTION = "user_uploads"
TABLE_NAME = "companies_house_entities"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_ID = "Qdrant/bm25"


qdrant = QdrantClient(url=QDRANT_URL)
_sparse_model = None  # lazily loaded BM25 encoder (see search tool)


def _ro_conn():
    """Read-only DuckDB connection with filesystem access disabled — the
    keyword blacklist below is belt; this is suspenders (blocks read_csv,
    read_parquet, ATTACH paths, httpfs at engine level)."""
    return duckdb.connect(
        str(DB_PATH), read_only=True, config={"enable_external_access": "false"}
    )


@mcp.tool()
def inspect_companies_schema() -> str:
    """
    Returns the table schema and 3 sample rows from `companies_house_entities`
    so the agent knows exact column names and data formats before writing SQL.
    """
    with _ro_conn() as con:
        columns = con.execute(f"DESCRIBE {TABLE_NAME}").fetchall()
        sample = con.execute(f"SELECT * FROM {TABLE_NAME} LIMIT 3").fetchdf()

    schema_lines = [f"- {col[0]} {col[1]}" for col in columns]

    return (
        "Table: companies_house_entities\n"
        "Columns:\n" + "\n".join(schema_lines) + "\n\n"
        f"Sample rows:\n{sample.to_markdown(index=False)}"
    )


@mcp.tool()
def query_companies_sql(sql_query: str) -> str:
    """
    Executes a read-only SELECT query against `companies_house_entities` in DuckDB.
    Automatically blocks destructive statements and caps output at 50 rows.
    """
    cleaned = sql_query.strip().rstrip(";")

    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return "ERROR: Only read-only SELECT queries are permitted."

    forbidden = (
        r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|DETACH|COPY|CREATE"
        r"|REPLACE|MERGE|EXPORT|IMPORT|INSTALL|LOAD|SET|CALL|CHECKPOINT|VACUUM)\b"
    )
    if re.search(forbidden, cleaned, re.IGNORECASE):
        return "ERROR: Query contains forbidden write or DDL keywords."

    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT 50"

    try:
        with _ro_conn() as con:
            df = con.execute(cleaned).fetchdf()
            if df.empty:
                return "Query executed successfully, but returned 0 rows."
            return df.to_markdown(index=False)
    except Exception as e:
        return f"SQL Execution Error: {str(e)}"


@mcp.tool()
def search_companies_house_docs(query: str, top_k: int = 4) -> str:
    """
    Searches Companies House annual reports and regulatory PDFs stored in Qdrant by semantic meaning.
    Returns matching contextualized excerpts along with exact source filenames, headings, and page numbers.
    """
    top_k = max(1, min(top_k, 8))

    # Hybrid retrieval: dense semantic vector + BM25 sparse vector, fused with
    # RRF. Sparse rescues lexical lookups (e.g. "section 1.15") that dense
    # embeddings miss; dense keeps semantic recall. Server-side IDF via the
    # collection's sparse Modifier.
    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding

        _sparse_model = SparseTextEmbedding(SPARSE_MODEL_ID)
    q_sparse = next(iter(_sparse_model.embed([query])))

    # Explicit section refs ("1.15") get an exact-match hard filter: BM25
    # tokenizes "1.15" into terms shared with "1.1", "7.1" etc., so lexical
    # rank alone can't isolate the cited section in a numbered document.
    section_refs = re.findall(r"\b\d+\.\d+\b", query)
    query_filter = (
        models.Filter(
            must=[
                models.FieldCondition(
                    key="section_refs", match=models.MatchAny(any=section_refs)
                )
            ]
        )
        if section_refs
        else None
    )

    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=models.Document(text=query, model=EMBED_MODEL_ID),
                using="dense",
                limit=top_k * 4,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=q_sparse.indices.tolist(),
                    values=q_sparse.values.tolist(),
                ),
                using="sparse",
                limit=top_k * 4,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=query_filter,
        limit=top_k,
    ).points

    if not hits:
        return "No relevant passages found in Companies House documents."

    formatted_results = []
    for i, hit in enumerate(hits, 1):
        payload = hit.payload or {}

        # 1. Text is stored under "document" in your upload script
        text = payload.get("document", "").strip()

        # 2. Filename is stored as payload["filename"] by the index script
        #    (docling's ChunkMeta.origin is None for VLM-converted docs)
        source = payload.get("filename") or "Unknown PDF"

        # 3. Page number lives inside doc_items[0]["prov"][0]["page_no"] in Docling metadata
        pages = set()
        for item in payload.get("doc_items") or []:
            for prov in item.get("prov") or []:
                if "page_no" in prov:
                    pages.add(str(prov["page_no"]))
        page_str = ", ".join(sorted(pages, key=int)) if pages else "?"

        # 4. Optional section headings from HybridChunker
        headings = payload.get("headings") or []
        heading_str = f" | Section: {' > '.join(headings)}" if headings else ""

        formatted_results.append(
            f"[{i}] Source: {source} (Page {page_str}{heading_str}) | Score: {hit.score:.3f}\n{text}"
        )

    return "\n\n---\n\n".join(formatted_results)


@mcp.tool()
def search_uploaded_docs(query: str, top_k: int = 4) -> str:
    """
    Searches documents the USER uploaded this deployment (PDFs sent via the
    /chat/upload or /ingest API). These are untrusted user documents, NOT
    official Companies House data — always say when a fact comes from an
    uploaded file rather than the register.
    """
    if not qdrant.collection_exists(UPLOADS_COLLECTION):
        return "No uploaded documents are indexed."

    top_k = max(1, min(top_k, 8))

    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding

        _sparse_model = SparseTextEmbedding(SPARSE_MODEL_ID)
    q_sparse = next(iter(_sparse_model.embed([query])))

    hits = qdrant.query_points(
        collection_name=UPLOADS_COLLECTION,
        prefetch=[
            models.Prefetch(
                query=models.Document(text=query, model=EMBED_MODEL_ID),
                using="dense",
                limit=top_k * 4,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=q_sparse.indices.tolist(),
                    values=q_sparse.values.tolist(),
                ),
                using="sparse",
                limit=top_k * 4,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
    ).points

    if not hits:
        return "No relevant passages found in the uploaded documents."

    formatted_results = []
    for i, hit in enumerate(hits, 1):
        payload = hit.payload or {}
        text = payload.get("document", "").strip()
        source = payload.get("filename") or "uploaded PDF"
        page = payload.get("page_no", "?")
        formatted_results.append(
            f"[{i}] Source: {source} (Page {page}) — USER UPLOAD | "
            f"Score: {hit.score:.3f}\n{text}"
        )

    return "\n\n---\n\n".join(formatted_results)


if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "streamable-http":
        mcp.run(
            transport="streamable-http",
            host=os.environ.get("MCP_HOST", "0.0.0.0"),
            port=int(os.environ.get("MCP_PORT", "8000")),
        )
    else:
        mcp.run(transport="stdio")
