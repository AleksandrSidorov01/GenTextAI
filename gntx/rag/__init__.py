"""RAG подсистема GenTextAI."""

from .index import (
    BaseRetriever,
    DocumentChunk,
    RetrievedChunk,
    SentenceTransformerRetriever,
    chunk_text,
    load_retriever,
    resolve_index_path,
)

__all__ = [
    "BaseRetriever",
    "DocumentChunk",
    "RetrievedChunk",
    "SentenceTransformerRetriever",
    "chunk_text",
    "load_retriever",
    "resolve_index_path",
]

