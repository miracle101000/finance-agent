"""LlamaIndex equivalent of index_pdfs.py — same VLM + embedder + Qdrant.
 
pip install llama-index llama-index-readers-docling \
    llama-index-node-parser-docling llama-index-vector-stores-qdrant
"""

PDFS = [
    "data/pdfs/HC477-companies-house-print.pdf",
    "data/pdfs/HC1408-companies_house_annual_report_and_accounts_2024_to_2025__large_print_.pdf",
]
COLLECTION_NAME = "companies_house_docs"
EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"


def build_converter():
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


def build_embed():
    """LocalFastEmbed — 15-line adapter so LlamaIndex uses YOUR fastembed
    0.10.x instead of the stale official package (pins <0.2)."""
    from fastembed import TextEmbedding
    from llama_index.core.embeddings import BaseEmbedding
    from pydantic import PrivateAttr

    class LocalFastEmbed(BaseEmbedding):
        _model: TextEmbedding = PrivateAttr()

        def __init__(self, model_name: str = EMBED_MODEL_ID):
            super().__init__(model_name=model_name)
            self._model = TextEmbedding(model_name)

        @classmethod
        def class_name(cls) -> str:
            return "local_fastembed"

        def _get_query_embedding(self, query):
            return next(iter(self._model.embed([query]))).tolist()

        _get_text_embedding = _get_query_embedding

        async def _aget_query_embedding(self, query):
            return await super()._get_query_embedding(query)

        def _get_text_embeddings(self, text):
            return [e.tolist() for e in self._model.embed(text)]

    return LocalFastEmbed()


def build_node_parser():
    """HybridChunker identical to index_pdfs.py, wrapped so chunk.text is the
    CONTEXTUALIZED text — DoclingNodeParser reads chunk.text raw and would
    otherwise lose the heading breadcrumbs your pipeline adds."""
    import uuid

    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import (
        HuggingFaceTokenizer,
    )
    from llama_index.node_parser.docling import DoclingNodeParser
    from transformers import AutoTokenizer

    class ContextualizingChunker(HybridChunker):
        def chunk(self, dl_doc, **kw):
            for c in super().chunk(dl_doc=dl_doc, **kw):
                c.text = self.contextualize(c)
                yield c

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID), max_tokens=384
    )

    # id_func is the OFFICIAL dedupe hook: node_id = uuid5(filename:chunk#).
    # Deterministic → re-indexing upserts instead of duplicating (Option A).
    def node_id(i: int, node) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{node.doc_id}:{i}"))

    return DoclingNodeParser(
        chunker=ContextualizingChunker(tokenizer=tokenizer, merge_peers=True),
        id_func=node_id,
    )


def main():
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.core.schema import Document
    from llama_index.vector_stores.qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient

    # 1. VLM convert → docling JSON as Document.text (the node parser expects
    #    JSON, NOT markdown — it does DLDocument.model_validate_json on it).
    converter = build_converter()
    documents = [
        Document(
            text=res.document.model_dump_json(),
            metadata={"filename": res.input.file.name},
            doc_id=res.input.file.name,
        )
        for res in converter.convert_all(source=PDFS)
    ]

    # 2. Chunk — nodes get deterministic IDs via id_func above.
    nodes = build_node_parser().get_nodes_from_documents(documents)

    # 3. Stamp filename into each node's metadata (it lives on the source doc;
    #    your search tool reads payload["filename"]).
    for n in nodes:
        n.metadata["filename"] = (
            n.source_node.node_id if n.source_node else "Unknown PDF"
        )

    # 4. Index — embed + upsert handled inside VectorStoreIndex.
    qdrant = QdrantClient(url="http://localhost:6333")
    storage = StorageContext.from_defaults(
        vector_store=QdrantVectorStore(client=qdrant, collection_name=COLLECTION_NAME)
    )
    VectorStoreIndex(
        nodes,
        storage_context=storage,
        embed_model=build_embed(),
        show_progress=True,
    )

    print(f"Indexed {len(nodes)} chunks into '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()
