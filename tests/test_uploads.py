"""Upload security validation — magic bytes, size cap, path safety, chunking."""

import asyncio
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "agent"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from uploads import (
    CHUNK_CHARS,
    MAX_UPLOAD_BYTES,
    UploadError,
    _safe_name,
    chunk_pages,
    save_upload,
)


class FakeUpload:
    """Minimal UploadFile stand-in — filename + chunked async read."""

    def __init__(self, filename, data, chunk_size=1024 * 1024):
        self.filename = filename
        self._buf = io.BytesIO(data)
        self._chunk = chunk_size

    async def read(self, n=-1):
        return self._buf.read(self._chunk)


def run(coro):
    return asyncio.run(coro)


# --- filename safety -------------------------------------------------------

def test_safe_name_strips_path_traversal():
    assert _safe_name("../../etc/passwd") == "passwd"
    assert _safe_name("..\\..\\win\\system32\\x.pdf") == "x.pdf"


def test_safe_name_strips_unsafe_chars_and_limits():
    assert _safe_name("my report; rm -rf.pdf") == "my report_ rm -rf.pdf"
    assert len(_safe_name("a" * 500 + ".pdf")) <= 120
    assert _safe_name("dir/") == "upload.pdf"


# --- save_upload validation ------------------------------------------------

def test_save_rejects_non_pdf():
    with pytest.raises(UploadError, match="not a PDF"):
        run(save_upload(FakeUpload("evil.pdf", b"MZ\x90\x00" + b"x" * 100)))


def test_save_rejects_empty():
    with pytest.raises(UploadError, match="empty"):
        run(save_upload(FakeUpload("empty.pdf", b"")))


def test_save_enforces_size_cap():
    big = FakeUpload("big.pdf", b"%PDF-" + b"0" * 1024 * 1024, chunk_size=1024 * 1024)
    # patch the cap down for the test — same code path, cheap to run
    import uploads

    orig = uploads.MAX_UPLOAD_BYTES
    uploads.MAX_UPLOAD_BYTES = 512 * 1024
    try:
        with pytest.raises(UploadError, match="exceeds"):
            run(save_upload(big))
    finally:
        uploads.MAX_UPLOAD_BYTES = orig


def test_save_writes_uuid_path_not_client_name(tmp_path):
    import uploads

    orig = uploads.UPLOAD_DIR
    uploads.UPLOAD_DIR = tmp_path
    try:
        dest = run(save_upload(FakeUpload("../../evil.pdf", b"%PDF-1.4 body")))
        assert dest.parent == tmp_path
        assert dest.name.endswith(".pdf")
        assert "evil" not in dest.name and ".." not in dest.name
    finally:
        uploads.UPLOAD_DIR = orig


# --- chunking + provenance -------------------------------------------------

def test_chunk_pages_tags_provenance():
    texts, metas = chunk_pages(
        [(1, "alpha " * 400)], "report.pdf", "u1"
    )
    assert metas[0]["source"] == "user_upload"
    assert metas[0]["user_id"] == "u1"
    assert metas[0]["filename"] == "report.pdf"
    assert all(len(t) <= CHUNK_CHARS for t in texts)


def test_chunk_pages_splits_long_pages():
    texts, metas = chunk_pages([(7, "x" * (CHUNK_CHARS * 2 + 100))], "d.pdf", "u")
    assert len(texts) == 3
    assert all(m["page_no"] == 7 for m in metas)
