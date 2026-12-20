"""Re-indexing pipeline: incremental sync + blue-green rebuild with a gate.

  python scripts/sync_index.py              # incremental: index new/changed
                                            # PDFs, drop deleted ones
  python scripts/sync_index.py --rebuild    # blue-green: fresh versioned
                                            # collection -> gate -> alias flip

Manifest at data/index_manifest.json maps filename -> sha256 so unchanged
files skip the expensive VLM pass entirely.
"""

import argparse
import hashlib
import json
from pathlib import Path

from indexing import (
    DEFAULT_PDFS,
    LIVE_ALIAS,
    build_converter,
    chunk_results,
    delete_by_filename,
    embed_upsert,
    ensure_alias,
    ensure_collection,
    next_version_name,
    run_gate,
)

MANIFEST = Path("data/index_manifest.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index_files(client, collection, files, converter=None):
    """Convert + chunk + embed + upsert a list of PDFs into a collection."""
    converter = converter or build_converter()
    results = converter.convert_all(source=files)
    texts, metas = chunk_results(results)
    n = embed_upsert(client, collection, texts, metas)
    print(f"indexed {n} chunks from {len(files)} file(s) into '{collection}'")
    return n


def load_manifest():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def save_manifest(m):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, sort_keys=True))


def sync(client, pdf_dir):
    """Incremental: upsert new/changed files, delete removed files' chunks."""
    target = ensure_alias(client)
    manifest = load_manifest()
    pdfs = sorted(Path(pdf_dir).glob("*.pdf"))
    current = {p.name: sha256(p) for p in pdfs}

    changed = [n for n, h in current.items() if manifest.get(n, {}).get("sha256") != h]
    removed = [n for n in manifest if n not in current]

    if not changed and not removed:
        print("index already in sync with", pdf_dir)
        return

    for name in removed:
        delete_by_filename(client, target, name)
        manifest.pop(name)
        print(f"removed chunks for deleted file: {name}")

    if changed:
        converter = build_converter()
        for name in changed:
            if name in manifest:  # changed file: drop stale chunks first
                delete_by_filename(client, target, name)
            index_files(client, target, [str(Path(pdf_dir) / name)], converter)
            manifest[name] = {"sha256": current[name]}
            print(f"re-indexed changed file: {name}")

    save_manifest(manifest)


def rebuild(client, pdf_dir, keep_old=True):
    """Blue-green: build -vN alongside, gate it, flip alias, keep rollback."""
    from qdrant_client import models

    ensure_alias(client)
    candidate = next_version_name(client)
    ensure_collection(client, candidate)
    print(f"building candidate collection '{candidate}'")

    pdfs = sorted(str(p) for p in Path(pdf_dir).glob("*.pdf")) or DEFAULT_PDFS
    index_files(client, candidate, pdfs)

    print("running retrieval gate on candidate...")
    if not run_gate(client, candidate):
        client.delete_collection(candidate)
        raise SystemExit(f"gate failed — '{candidate}' dropped, live untouched")

    client.update_collection_aliases(
        change_aliases_operations=[
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(
                    collection_name=candidate, alias_name=LIVE_ALIAS
                )
            )
        ]
    )
    print(f"alias '{LIVE_ALIAS}' -> '{candidate}'")

    # Manifest now describes the new live collection.
    save_manifest({Path(p).name: {"sha256": sha256(p)} for p in pdfs})

    old = [c.name for c in client.get_collections().collections]
    old = [c for c in old if c != candidate and c.startswith("companies_house_docs")]
    for name in old:
        if keep_old:
            print(f"kept '{name}' for rollback (drop with --drop-old next time)")
        else:
            client.delete_collection(name)
            print(f"dropped old collection '{name}'")


def main():
    from qdrant_client import QdrantClient

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pdf-dir", default="data/pdfs")
    ap.add_argument("--rebuild", action="store_true", help="blue-green full reindex")
    ap.add_argument("--drop-old", action="store_true", help="drop pre-flip collections")
    args = ap.parse_args()

    client = QdrantClient(url="http://localhost:6333")
    if args.rebuild:
        rebuild(client, args.pdf_dir, keep_old=not args.drop_old)
    else:
        sync(client, args.pdf_dir)


if __name__ == "__main__":
    main()
