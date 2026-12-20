"""Index Companies House PDFs into Qdrant via Docling VLM conversion + fastembed."""

import uuid


def main():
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

    engine_options = MlxVlmEngineOptions()

    vlm_options = VlmConvertOptions.from_preset(
        "granite_docling", engine_options=engine_options
    )

    convert = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=VlmPipelineOptions(
                    vlm_options=vlm_options, generate_picture_images=False
                ),
            )
        }
    )

    results = convert.convert_all(
        source=[
            "data/pdfs/HC477-companies-house-print.pdf",
            "data/pdfs/HC1408-companies_house_annual_report_and_accounts_2024_to_2025__large_print_.pdf",
        ]
    )

    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )
    from transformers import AutoTokenizer

    EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
    MAX_TOKENS = 384

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID), max_tokens=MAX_TOKENS
    )

    chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    all_texts = []
    all_metas = []

    for res in results:
        for c in chunker.chunk(dl_doc=res.document):
            all_texts.append(chunker.contextualize(c))
            meta = c.meta.export_json_dict()
            meta["filename"] = res.input.file.name
            all_metas.append(meta)

    from qdrant_client import QdrantClient, models

    client = QdrantClient(url="http://localhost:6333")
    COLLECTION_NAME = "companies_house_docs"

    SPARSE_MODEL_ID = "Qdrant/bm25"

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=client.get_embedding_size(EMBED_MODEL_ID),
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    # Dense + sparse vectors per chunk — the search tool fuses them with RRF.
    from fastembed import SparseTextEmbedding, TextEmbedding

    dense = TextEmbedding(EMBED_MODEL_ID)
    sparse = SparseTextEmbedding(SPARSE_MODEL_ID)
    vectors = [
        {
            "dense": d.tolist(),
            "sparse": models.SparseVector(
                indices=s.indices.tolist(), values=s.values.tolist()
            ),
        }
        for d, s in zip(dense.embed(all_texts), sparse.embed(all_texts))
    ]
    payloads = [{"document": t, **m} for t, m in zip(all_texts, all_metas)]
    ids = [
        str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{m.get('origin', {}).get('filename', '')}-{i}-{t[:50]}",
            )
        )
        for i, (t, m) in enumerate(zip(all_texts, all_metas))
    ]

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads)
        ],
    )
    print(f"indexed {len(ids)} chunks into '{COLLECTION_NAME}' (dense+sparse)")


if __name__ == "__main__":
    main()
