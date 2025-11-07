"""FastAPI-интерфейс для GenTextAI."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from pydantic import BaseModel

from gntx.pipeline import GenTextAI
from gntx.rag import SentenceTransformerRetriever, load_retriever, resolve_index_path


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    source: str


logger = logging.getLogger("GenTextAIAPI")


def _load_retriever() -> SentenceTransformerRetriever | None:
    resolved = resolve_index_path()
    if not resolved:
        logger.info("RAG индекс не указан. API работает без внешних документов.")
        return None

    retriever = load_retriever(resolved, allow_missing=True)
    if retriever is None:
        logger.warning("Индекс %s не найден. API продолжит работу без RAG.", resolved)
        return None

    logger.info("Загружен RAG индекс из %s (модель: %s)", resolved, retriever.model_name)
    return retriever


app = FastAPI(title="GenTextAI API", version="0.1.0")
engine = GenTextAI(retriever=_load_retriever())


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    engine.remember_user_input(payload.message)
    candidate = engine.process(payload.message)
    engine.save()
    return ChatResponse(answer=candidate.answer, source=candidate.source)

