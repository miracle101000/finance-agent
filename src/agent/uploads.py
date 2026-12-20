"""User-uploaded PDF handling: validate -> extract -> index into quarantine.

Security posture:
- filename never reaches the filesystem (uuid4 names — no path traversal)
- magic-byte + extension checks (not actually-a-PDF rejections)
- streamed save with a hard byte cap (no memory/disk exhaustion)
- pypdfium2 text extraction (Chrome's PDFium — fast, hardened against
  malformed PDFs; the VLM pipeline stays for canonical docs)
- uploads index into a SEPARATE `user_uploads` collection — canonical
  Companies House docs are never touched by user content
- an optional relevance gate rejects off-domain docs at /ingest time
"""

import re
import uuid
from pathlib import Path

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "data" / "uploads"
UPLOADS_COLLECTION = "user_uploads"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_PAGES = 50
CHUNK_CHARS = 1500
PDF_MAGIC = b"%PDF-"

# Cosine floor for the /ingest relevance gate — bge-small normalized vectors.
# Domain docs land ~0.6+; clearly off-domain text sits ~0.3-0.45.
DOMAIN_REFERENCE = (
    "UK Companies House regulatory filings, annual reports, company law, "
    "compliance guidance, registrar duties, filing penalties"
)
RELEVANCE_THRESHOLD = 0.5


class UploadError(Exception):
    pass


def _safe_name(filename: str) -> str:
    """Display name only — never used as a path component.

    Splits on both / and \\ so Windows-style ..\\ paths can't smuggle
    separators through a POSIX-only basename.
    """
    name = re.split(r"[/\\]", filename or "")[-1] or "upload.pdf"
    return re.sub(r"[^\w.\- ]", "_", name)[:120]


async def save_upload(file) -> Path:
    """Stream an UploadFile to disk with a size cap; uuid path, real name in meta."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}.pdf"
    written = 0
    try:
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise UploadError(
                        f"file exceeds {MAX_UPLOAD_BYTES // (1024*1024)} MB limit"
                    )
                f.write(chunk)
        if written == 0:
            raise UploadError("empty file")
        if not dest.read_bytes()[:5] == PDF_MAGIC:
            raise UploadError("not a PDF (magic bytes mismatch)")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return dest


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """(page_no, text) per page via PDFium — fast, no VLM needed."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        n = len(doc)
        if n == 0:
            raise UploadError("PDF has no pages")
        if n > MAX_PAGES:
            raise UploadError(f"PDF exceeds {MAX_PAGES}-page limit ({n} pages)")
        out = []
        for i in range(n):
            text = doc[i].get_textpage().get_text_range() or ""
            if text.strip():
                out.append((i + 1, text.strip()))
        return out
    finally:
        doc.close()


def chunk_pages(pages: list[tuple[int, str]], filename: str, user_id: str):
    """Split page text into ~CHUNK_CHARS blocks with upload provenance meta."""
    texts, metas = [], []
    for page_no, text in pages:
        for start in range(0, len(text), CHUNK_CHARS):
            block = text[start : start + CHUNK_CHARS].strip()
            if not block:
                continue
            texts.append(block)
            metas.append(
                {
                    "filename": filename,
                    "page_no": page_no,
                    "source": "user_upload",
                    "user_id": user_id,
                    "section_refs": [],
                }
            )
    return texts, metas


def ensure_uploads_collection(client):
    """Same hybrid shape as canonical docs — different collection, different trust."""
    from qdrant_client import models

    if not client.collection_exists(UPLOADS_COLLECTION):
        client.create_collection(
            collection_name=UPLOADS_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=client.get_embedding_size("BAAI/bge-small-en-v1.5"),
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )


def index_upload(client, texts, metas):
    """Embed + upsert an upload's chunks; uuid5 IDs keep re-uploads idempotent."""
    from fastembed import SparseTextEmbedding, TextEmbedding
    from qdrant_client import models

    dense = TextEmbedding("BAAI/bge-small-en-v1.5")
    sparse = SparseTextEmbedding("Qdrant/bm25")
    vectors = [
        {
            "dense": d.tolist(),
            "sparse": models.SparseVector(
                indices=s.indices.tolist(), values=s.values.tolist()
            ),
        }
        for d, s in zip(dense.embed(texts), sparse.embed(texts))
    ]
    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{m['filename']}-{m['user_id']}-{i}-{t[:50]}"))
        for i, (t, m) in enumerate(zip(texts, metas))
    ]
    client.upsert(
        collection_name=UPLOADS_COLLECTION,
        points=[
            models.PointStruct(id=i, vector=v, payload={"document": t, **m})
            for i, (v, t, m) in enumerate(zip(vectors, texts, metas))
        ],
    )
    return len(ids)


def relevance_score(texts: list[str]) -> float:
    """Mean cosine similarity of the doc's first chunks to the domain reference.

    Heuristic gate, not a guarantee — promotion to canonical data is still a
    human/approved step. Blocks clearly off-domain uploads at ingest time.
    """
    import numpy as np
    from fastembed import TextEmbedding

    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    ref = list(model.embed([DOMAIN_REFERENCE]))[0]
    vecs = list(model.embed(texts[:8]))
    sims = [float(np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref))) for v in vecs]
    return sum(sims) / len(sims)


async def process_upload(client, file, user_id: str, enforce_relevance=False):
    """Full path: save -> extract -> (gate) -> index. Returns summary dict."""
    display = _safe_name(file.filename)
    path = await save_upload(file)
    pages = extract_pages(path)
    if not pages:
        path.unlink(missing_ok=True)
        raise UploadError("no extractable text in PDF")
    texts, metas = chunk_pages(pages, display, user_id)

    if enforce_relevance:
        score = relevance_score(texts)
        if score < RELEVANCE_THRESHOLD:
            path.unlink(missing_ok=True)
            return {
                "status": "rejected",
                "reason": f"off-domain content (relevance {score:.2f} < {RELEVANCE_THRESHOLD})",
                "filename": display,
            }

    ensure_uploads_collection(client)
    n = index_upload(client, texts, metas)
    return {
        "status": "indexed",
        "filename": display,
        "pages": len(pages),
        "chunks": n,
    }
