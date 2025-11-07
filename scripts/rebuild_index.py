"""Перестроение векторного индекса для RAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gntx.rag.index import DocumentChunk, SentenceTransformerRetriever, chunk_text

SUPPORTED_SUFFIXES = {".txt", ".md", ".json", ".jsonl"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Перестроение индекса GenTextAI")
    parser.add_argument(
        "--source",
        type=Path,
        nargs="+",
        required=True,
        help="Файлы или директории с документами",
    )
    parser.add_argument("--index", type=Path, required=True, help="Куда сохранить индекс")
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Имя модели sentence-transformers",
    )
    parser.add_argument("--chunk-size", type=int, default=160, help="Размер чанка (слов)")
    parser.add_argument("--overlap", type=int, default=30, help="Перекрытие чанков")
    parser.add_argument("--min-length", type=int, default=20, help="Минимальная длина чанка (слов)")
    return parser.parse_args()


def iter_source_files(paths: Iterable[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            for file_path in sorted(path.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
                    yield file_path
        elif path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_text_from_file(path: Path) -> Iterator[tuple[str, dict[str, str]]]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        with path.open("r", encoding="utf-8") as fh:
            text = fh.read()
        yield text, {"filename": path.name}
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = payload.get("content") or payload.get("text")
                if text:
                    meta = {"filename": path.name}
                    if "title" in payload:
                        meta["title"] = str(payload["title"])
                    yield str(text), meta
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            try:
                payload = json.load(fh)
            except json.JSONDecodeError:
                return
        if isinstance(payload, list):
            for item in payload:
                text = item.get("content") or item.get("text") if isinstance(item, dict) else None
                if text:
                    yield str(text), {"filename": path.name}
        elif isinstance(payload, dict):
            items = payload.get("items") if isinstance(payload.get("items"), list) else [payload]
            for item in items:
                if not isinstance(item, dict):
                    continue
                text = item.get("content") or item.get("text")
                if text:
                    meta = {"filename": path.name}
                    if "title" in item:
                        meta["title"] = str(item["title"])
                    yield str(text), meta


def build_documents(
    paths: Iterable[Path],
    chunk_size: int,
    overlap: int,
    min_length: int,
) -> List[DocumentChunk]:
    documents: list[DocumentChunk] = []
    for file_path in iter_source_files(paths):
        for text, metadata in load_text_from_file(file_path):
            for chunk in chunk_text(text, max_tokens=chunk_size, overlap=overlap):
                if len(chunk.split()) < min_length:
                    continue
                documents.append(
                    DocumentChunk(
                        content=chunk,
                        source=str(file_path),
                        metadata=metadata,
                    )
                )
    if not documents:
        raise RuntimeError("Не найдено подходящих документов для индекса")
    return documents


def main() -> None:
    args = parse_args()
    documents = build_documents(args.source, args.chunk_size, args.overlap, args.min_length)

    retriever = SentenceTransformerRetriever(model_name=args.model)
    retriever.build(documents)
    retriever.save(args.index)

    print(f"Проиндексировано документов: {len(documents)}")
    print(f"Индекс сохранён в {args.index}")


if __name__ == "__main__":
    main()

