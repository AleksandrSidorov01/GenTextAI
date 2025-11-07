"""Простейшая реализация векторного retrieval для GenTextAI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence

import numpy as np

from gntx.config import DEFAULT_INDEX_PATH


try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - опциональная зависимость
    SentenceTransformer = None  # type: ignore


EmbeddingArray = np.ndarray


@dataclass
class DocumentChunk:
    content: str
    source: str | None = None
    metadata: dict[str, str] | None = None


@dataclass
class RetrievedChunk:
    content: str
    score: float
    source: str | None = None
    metadata: dict[str, str] | None = None


class BaseRetriever:
    def __init__(self) -> None:
        self._index_ready = False

    def build(self, documents: Iterable[DocumentChunk]) -> None:
        raise NotImplementedError

    def query(self, text: str, top_k: int = 3) -> List[RetrievedChunk]:
        if not self._index_ready:
            return []
        raise NotImplementedError


class SentenceTransformerRetriever(BaseRetriever):
    """Векторный поиск на базе sentence-transformers (косинусная близость)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        super().__init__()
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._embeddings: EmbeddingArray | None = None
        self._documents: list[DocumentChunk] = []

    # region helpers
    @property
    def model(self) -> SentenceTransformer:
        if SentenceTransformer is None:
            raise RuntimeError("Требуется пакет sentence-transformers. Установи зависимости из pyproject.toml")
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @staticmethod
    def _normalize_embeddings(embeddings: EmbeddingArray) -> EmbeddingArray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return embeddings / norms

    def _encode(self, texts: Sequence[str]) -> EmbeddingArray:
        embeddings = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=False)
        return self._normalize_embeddings(embeddings)

    # endregion

    def build(self, documents: Iterable[DocumentChunk]) -> None:
        docs_list = list(documents)
        if not docs_list:
            raise ValueError("Список документов для индекса пуст")

        self._documents = docs_list
        texts = [doc.content for doc in docs_list]
        self._embeddings = self._encode(texts)
        self._index_ready = True

    def query(self, text: str, top_k: int = 3) -> List[RetrievedChunk]:
        if not self._index_ready or self._embeddings is None:
            return []

        query_embedding = self._encode([text])[0]
        scores = self._embeddings @ query_embedding

        top_k = max(1, min(top_k, len(self._documents)))
        indices = np.argsort(scores)[::-1][:top_k]

        results: list[RetrievedChunk] = []
        for idx in indices:
            doc = self._documents[int(idx)]
            results.append(
                RetrievedChunk(
                    content=doc.content,
                    score=float(scores[int(idx)]),
                    source=doc.source,
                    metadata=doc.metadata,
                )
            )
        return results

    # region persistence
    def save(self, directory: Path) -> None:
        if self._embeddings is None:
            raise RuntimeError("Нельзя сохранить индекс до вызова build")

        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "embeddings.npz", embeddings=self._embeddings)

        metadata = [
            {
                "content": doc.content,
                "source": doc.source,
                "metadata": doc.metadata,
            }
            for doc in self._documents
        ]
        with (directory / "documents.json").open("w", encoding="utf-8") as fh:
            json.dump({"model_name": self.model_name, "documents": metadata}, fh, ensure_ascii=False, indent=2)

    def load(self, directory: Path) -> None:
        embedding_file = directory / "embeddings.npz"
        metadata_file = directory / "documents.json"
        if not embedding_file.exists() or not metadata_file.exists():
            raise FileNotFoundError("Индекс не найден. Укажи директорию, созданную rebuild_index.py")

        data = np.load(embedding_file)
        self._embeddings = self._normalize_embeddings(data["embeddings"])

        with metadata_file.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        self.model_name = raw.get("model_name", self.model_name)
        self._documents = [
            DocumentChunk(
                content=item["content"],
                source=item.get("source"),
                metadata=item.get("metadata"),
            )
            for item in raw.get("documents", [])
        ]

        if self._documents and self._embeddings is not None:
            if len(self._documents) != self._embeddings.shape[0]:
                raise ValueError("Размерность эмбеддингов и списка документов не совпадает")
            self._index_ready = True
        else:
            self._index_ready = False
    # endregion


def chunk_text(text: str, max_tokens: int = 200, overlap: int = 20) -> Iterator[str]:
    """Простейший разбиватель текста по словам."""

    tokens = text.split()
    if not tokens:
        return

    start = 0
    step = max(1, max_tokens - overlap)
    while start < len(tokens):
        end = min(len(tokens), start + max_tokens)
        yield " ".join(tokens[start:end])
        start += step


def resolve_index_path(explicit: str | Path | None = None) -> Path | None:
    """Определяет путь к индексу: аргумент → переменная окружения → значение по умолчанию."""

    if explicit:
        return Path(explicit)

    env_value = os.environ.get("GENTEXTAI_INDEX")
    if env_value:
        return Path(env_value)

    if DEFAULT_INDEX_PATH.exists():
        return DEFAULT_INDEX_PATH

    return None


def load_retriever(index_path: Path | None = None, *, allow_missing: bool = True) -> SentenceTransformerRetriever | None:
    """Создаёт и загружает ретривер из указанного или стандартного индекса."""

    resolved = resolve_index_path(index_path)
    if not resolved:
        if allow_missing:
            return None
        raise FileNotFoundError("Индекс не найден: не указано расположение и нет значения по умолчанию")

    if not resolved.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Индекс {resolved} не найден")

    retriever = SentenceTransformerRetriever()
    retriever.load(resolved)
    return retriever

