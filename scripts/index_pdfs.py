"""Index Companies House PDFs into Qdrant via Docling VLM conversion + fastembed.

Full (re)index into the live collection — fine for first-time setup. For
keeping an existing index fresh, prefer sync_index.py (incremental / gated).
"""

from indexing import (
    DEFAULT_PDFS,
    build_converter,
    chunk_results,
    embed_upsert,
    ensure_alias,
)


def main():
    from qdrant_client import QdrantClient

    client = QdrantClient(url="http://localhost:6333")
    target = ensure_alias(client)

    results = build_converter().convert_all(source=DEFAULT_PDFS)
    texts, metas = chunk_results(results)
    n = embed_upsert(client, target, texts, metas)
    print(f"indexed {n} chunks into '{target}' (dense+sparse)")


if __name__ == "__main__":
    main()
