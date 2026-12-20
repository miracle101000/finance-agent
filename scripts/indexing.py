"""Shared indexing pipeline: PDF -> docling VLM -> chunks -> dense+sparse -> Qdrant.

Used by index_pdfs.py (fresh index) and sync_index.py (incremental / blue-green).
The MCP server queries through LIVE_ALIAS so blue-green swaps are transparent.
"""

import re
import uuid

COLLECTION_NAME = "companies_house_docs"
LIVE_ALIAS = "companies_house_docs-live"
DENSE_MODEL_ID = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_ID = "Qdrant/bm25"
MAX_TOKENS = 384

DEFAULT_PDFS = [
    "data/pdfs/HC477-companies-house-print.pdf",
    "data/pdfs/HC1408-companies_house_annual_report_and_accounts_2024_to_2025__large_print_.pdf",
]


def build_converter():
    """Docling VLM converter (granite_docling on MLX), with the bbox crash workaround."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import VlmConvertOptions, VlmPipelineOptions
    from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline

    # Workaround for docling#2763 (fix pending in docling-core#454): the VLM can
    # emit degenerate bboxes (l>=r or t>=b) whose int() crop is zero-area or
    # inverted, crashing Image.crop() / cv2.cvtColor. Normalize those to an
    # empty crop and return None from from_pil, so the picture item is kept
    # without an image.
    from docling_core.types.doc.common.reference import ImageRef
    from PIL import Image as PILImage

    _orig_from_pil = ImageRef.from_pil
    _orig_crop = PILImage.Image.crop

    def _from_pil_skip_empty(cls, image, dpi):
        if image.width == 0 or image.height == 0:
            return None
        return _orig_from_pil(image=image, dpi=dpi)

    def _crop_skip_empty(self, box, *args, **kwargs):
        if box is not None and (box[2] < box[0] or box[3] < box[1]):
            box = (0, 0, 0, 0)
        return _orig_crop(self, box, *args, **kwargs)

    ImageRef.from_pil = classmethod(_from_pil_skip_empty)
    PILImage.Image.crop = _crop_skip_empty

    vlm_options = VlmConvertOptions.from_preset(
        "granite_docling", engine_options=MlxVlmEngineOptions()
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=VlmPipelineOptions(
                    vlm_options=vlm_options, generate_picture_images=False
                ),
            )
        }
    )


def chunk_results(results):
    """DoclingDocuments -> (contextualized texts, metadata dicts)."""
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )
    from transformers import AutoTokenizer

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(DENSE_MODEL_ID),
        max_tokens=MAX_TOKENS,
    )
    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    texts, metas = [], []
    for res in results:
        for c in chunker.chunk(dl_doc=res.document):
            texts.append(chunker.contextualize(c))
            meta = c.meta.export_json_dict()
            meta["filename"] = res.input.file.name
            metas.append(meta)
    return texts, metas


# Explicit numbered-section references ("1.15", "7.1") — lexical search can't
# separate "1.15 Financial instruments" from "1.1 Basis of accounting" because
# BM25 tokenizes them into shared terms. Indexed verbatim as keywords so a
# query citing a section gets an exact-match hard filter.
SECTION_RE = re.compile(r"\b\d+\.\d+\b")


def extract_section_refs(text, meta=None):
    refs = set(SECTION_RE.findall(text))
    for h in (meta or {}).get("headings") or []:
        refs.update(SECTION_RE.findall(h))
    return sorted(refs)


def ensure_collection(client, name):
    """Create the hybrid (dense + sparse) collection if missing."""
    from qdrant_client import models

    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config={
                "dense": models.VectorParams(
                    size=client.get_embedding_size(DENSE_MODEL_ID),
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )


def embed_upsert(client, collection, texts, metas):
    """Embed chunk texts (dense + BM25 sparse) and upsert with deterministic ids.

    ID = uuid5(filename-chunk_index-text_prefix), so re-indexing the same file
    overwrites instead of duplicating — the idempotency property that makes
    scheduled re-indexing and retries safe.
    """
    from fastembed import SparseTextEmbedding, TextEmbedding
    from qdrant_client import models

    dense = TextEmbedding(DENSE_MODEL_ID)
    sparse = SparseTextEmbedding(SPARSE_MODEL_ID)
    vectors = [
        {
            "dense": d.tolist(),
            "sparse": models.SparseVector(
                indices=s.indices.tolist(), values=s.values.tolist()
            ),
        }
        for d, s in zip(dense.embed(texts), sparse.embed(texts))
    ]
    payloads = [
        {"document": t, **m, "section_refs": extract_section_refs(t, m)}
        for t, m in zip(texts, metas)
    ]
    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{m['filename']}-{i}-{t[:50]}"))
        for i, (t, m) in enumerate(zip(texts, metas))
    ]
    client.upsert(
        collection_name=collection,
        points=[
            models.PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads)
        ],
    )
    return len(ids)


def delete_by_filename(client, collection, filename):
    """Drop every chunk sourced from a file — for changed/removed documents."""
    from qdrant_client import models

    client.delete(
        collection_name=collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="filename", match=models.MatchValue(value=filename)
                    )
                ]
            )
        ),
    )


def resolve_alias(client, alias=LIVE_ALIAS):
    """Collection the live alias currently points at, or None."""
    for a in client.get_aliases().aliases:
        if a.alias_name == alias:
            return a.collection_name
    return None


def ensure_alias(client, alias=LIVE_ALIAS):
    """Point the live alias at COLLECTION_NAME if it doesn't exist yet."""
    from qdrant_client import models

    if resolve_alias(client, alias) is None:
        ensure_collection(client, COLLECTION_NAME)
        client.update_collection_aliases(
            change_aliases_operations=[
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=COLLECTION_NAME, alias_name=alias
                    )
                )
            ]
        )
    return resolve_alias(client, alias)


def next_version_name(client, base=COLLECTION_NAME):
    """companies_house_docs, -v2, -v3... -> next free versioned collection name."""
    existing = {c.name for c in client.get_collections().collections}
    n = 2
    while f"{base}-v{n}" in existing:
        n += 1
    return f"{base}-v{n}"


def section_filter(query):
    """Hard keyword filter when the query cites a numbered section."""
    from qdrant_client import models

    refs = SECTION_RE.findall(query)
    if not refs:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="section_refs", match=models.MatchAny(any=refs)
            )
        ]
    )


def backfill_section_refs(client, collection):
    """Add section_refs to existing points — no re-embedding needed."""
    offset = None
    n = 0
    while True:
        pts, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=True
        )
        if not pts:
            break
        for p in pts:
            doc = (p.payload or {}).get("document", "")
            meta = {k: v for k, v in (p.payload or {}).items() if k != "document"}
            client.set_payload(
                collection,
                {"section_refs": extract_section_refs(doc, meta)},
                points=[p.id],
            )
            n += 1
        if offset is None:
            break
    print(f"backfilled section_refs on {n} points")


def hybrid_query(client, collection, query, top_k=5):
    """Same dense+sparse RRF query the MCP search tool runs."""
    from fastembed import SparseTextEmbedding, TextEmbedding
    from qdrant_client import models

    dense = list(TextEmbedding(DENSE_MODEL_ID).embed([query]))[0].tolist()
    sp = list(SparseTextEmbedding(SPARSE_MODEL_ID).embed([query]))[0]
    sparse = models.SparseVector(
        indices=sp.indices.tolist(), values=sp.values.tolist()
    )
    res = client.query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=top_k * 4),
            models.Prefetch(query=sparse, using="sparse", limit=top_k * 4),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=section_filter(query),
        limit=top_k,
        with_payload=True,
    )
    return res.points


# Retrieval smoke gate: (query, substring that must appear in some hit's text).
# Runs against a candidate collection BEFORE the alias flips — the regression
# gate for re-indexing. Deterministic, no LLM needed.
GATE_CASES = [
    ("what does section 1.15 say?", "1.15"),
    ("companies house annual report", None),  # must return at least one hit
]


def run_gate(client, collection, cases=GATE_CASES):
    """True if every gate case passes against the candidate collection."""
    ok = True
    for query, marker in cases:
        hits = hybrid_query(client, collection, query)
        if not hits:
            print(f"  GATE FAIL: '{query}' -> no hits")
            ok = False
            continue
        if marker and not any(
            marker.lower() in (h.payload or {}).get("document", "").lower()
            for h in hits
        ):
            print(f"  GATE FAIL: '{query}' -> no hit contains '{marker}'")
            ok = False
        else:
            print(f"  gate pass: '{query}' ({len(hits)} hits)")
    return ok
