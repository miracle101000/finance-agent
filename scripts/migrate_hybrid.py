"""Migrate companies_house_docs to hybrid (dense + BM25 sparse) retrieval.

Re-embeds text from each point's payload — no VLM re-run needed (~seconds).
Dense vectors are recomputed with bge-small for consistency; sparse uses
fastembed's Qdrant/bm25 (term-frequency vectors; Qdrant applies IDF at query
time via Modifier.IDF). Point IDs and payloads are preserved.

Run: .venv/bin/python scripts/migrate_hybrid.py
"""

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

QDRANT_URL = "http://localhost:6333"
COLLECTION = "companies_house_docs"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"

client = QdrantClient(url=QDRANT_URL)
dense = TextEmbedding(DENSE_MODEL)
sparse = SparseTextEmbedding(SPARSE_MODEL)

# 1. Read every point (id + payload) from the old dense-only collection.
points, _ = client.scroll(
    collection_name=COLLECTION, limit=10_000, with_payload=True, with_vectors=False
)
texts = [(p.payload or {}).get("document", "") for p in points]
print(f"read {len(points)} points")

# 2. Recreate the collection with named dense + sparse vectors.
client.delete_collection(COLLECTION)
client.create_collection(
    collection_name=COLLECTION,
    vectors_config={
        "dense": models.VectorParams(
            size=client.get_embedding_size(DENSE_MODEL),
            distance=models.Distance.COSINE,
        )
    },
    sparse_vectors_config={
        "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
    },
)

# 3. Re-embed and upsert — same IDs and payloads, plus both vector kinds.
dense_vecs = list(dense.embed(texts))
sparse_vecs = list(sparse.embed(texts))
client.upsert(
    collection_name=COLLECTION,
    points=[
        models.PointStruct(
            id=p.id,
            vector={
                "dense": d.tolist(),
                "sparse": models.SparseVector(
                    indices=s.indices.tolist(), values=s.values.tolist()
                ),
            },
            payload=p.payload,
        )
        for p, d, s in zip(points, dense_vecs, sparse_vecs)
    ],
)
print(f"migrated {len(points)} points to hybrid collection")
