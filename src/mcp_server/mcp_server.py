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
COLLECTION_NAME = "companies_house_docs"
TABLE_NAME = "companies_house_entities"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"


qdrant = QdrantClient(url=QDRANT_URL)


@mcp.tool()
def inspect_companies_schema() -> str:
    """
    Returns the table schema and 3 sample rows from `companies_house_entities`
    so the agent knows exact column names and data formats before writing SQL.
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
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

    forbidden = r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|COPY|CREATE)\b"
    if re.search(forbidden, cleaned, re.IGNORECASE):
        return "ERROR: Query contains forbidden write or DDL keywords."

    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT 50"

    try:
        with duckdb.connect(database=str(DB_PATH), read_only=True) as con:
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

    # Uses Qdrant's built-in fastembed integration—matching how you uploaded with models.Document
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=models.Document(text=query, model=EMBED_MODEL_ID),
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
