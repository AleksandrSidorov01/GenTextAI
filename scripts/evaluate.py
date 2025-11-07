"""Скрипт оценки модели GenTextAI."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gntx.pipeline import GenTextAI
from gntx.rag import load_retriever, resolve_index_path
from gntx.ranking import normalize_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка качества GenTextAI на контрольном наборе")
    parser.add_argument("--data", type=Path, required=True, help="Путь к JSON/JSONL с полями prompt/response")
    parser.add_argument("--limit", type=int, help="Максимум примеров для оценки")
    parser.add_argument("--export", type=Path, help="Сохранить подробный отчёт в JSON")
    parser.add_argument("--index", help="Путь к векторному индексу (опционально)")
    parser.add_argument("--no-retriever", action="store_true", help="Не подключать векторный индекс")
    parser.add_argument(
        "--mode",
        choices=["pipeline"],
        default="pipeline",
        help="Режим оценки (пока только pipeline)",
    )
    return parser.parse_args()


def load_dataset(path: Path, limit: int | None = None) -> List[dict[str, str]]:
    if path.suffix.lower() == ".jsonl":
        data: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "prompt" in payload and "response" in payload:
                    data.append({"prompt": str(payload["prompt"]), "response": str(payload["response"])})
                if limit and len(data) >= limit:
                    break
        return data

    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("data"), list):
        records = payload["data"]
    else:
        raise ValueError("Ожидается список записей или JSONL")

    dataset: list[dict[str, str]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        if "prompt" in item and "response" in item:
            dataset.append({"prompt": str(item["prompt"]), "response": str(item["response"])})
        if limit and len(dataset) >= limit:
            break
    return dataset


def token_f1(reference: str, prediction: str) -> float:
    ref_tokens = normalize_text(reference)
    pred_tokens = normalize_text(prediction)
    if not ref_tokens or not pred_tokens:
        return 0.0

    ref_counter = {}
    for token in ref_tokens:
        ref_counter[token] = ref_counter.get(token, 0) + 1

    match = 0
    for token in pred_tokens:
        if ref_counter.get(token, 0) > 0:
            match += 1
            ref_counter[token] -= 1

    precision = match / len(pred_tokens)
    recall = match / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_pipeline(
    samples: Iterable[dict[str, str]],
    retriever=None,
) -> tuple[dict[str, float], list[dict[str, str]]]:
    engine = GenTextAI(retriever=retriever)
    total = 0
    exact = 0
    fallbacks = 0
    f1_scores: list[float] = []
    details: list[dict[str, str]] = []

    for sample in samples:
        total += 1
        prompt = sample["prompt"]
        expected = sample["response"]
        candidate = engine.process(prompt)
        prediction = candidate.answer

        if candidate.source == "fallback":
            fallbacks += 1
        if prediction.strip() == expected.strip():
            exact += 1

        f1_scores.append(token_f1(expected, prediction))
        details.append(
            {
                "prompt": prompt,
                "expected": expected,
                "prediction": prediction,
                "source": candidate.source,
                "f1": f1_scores[-1],
            }
        )

    metrics = {
        "total": float(total),
        "exact_match": float(exact),
        "exact_match_rate": float(exact / total) if total else 0.0,
        "fallback_rate": float(fallbacks / total) if total else 0.0,
        "avg_token_f1": float(statistics.mean(f1_scores)) if f1_scores else 0.0,
        "median_token_f1": float(statistics.median(f1_scores)) if f1_scores else 0.0,
    }
    return metrics, details


def main() -> None:
    args = parse_args()
    samples = load_dataset(args.data, limit=args.limit)
    if not samples:
        raise SystemExit("Контрольный набор пустой или неверного формата")

    if args.no_retriever:
        retriever = None
        print("[INFO] Оценка без RAG (по запросу пользователя).")
    else:
        resolved = resolve_index_path(args.index)
        retriever = load_retriever(resolved, allow_missing=True)
        if retriever and resolved:
            print(f"[INFO] Используется индекс {resolved} (модель: {retriever.model_name}).")
        elif resolved:
            print(f"[WARN] Индекс {resolved} не найден. Оценка продолжается без RAG.")
        else:
            print("[INFO] Индекс не указан. Оценка выполняется без RAG.")

    if args.mode == "pipeline":
        metrics, details = evaluate_pipeline(samples, retriever=retriever)
    else:  # pragma: no cover - расширения в будущем
        raise NotImplementedError(f"Режим {args.mode} пока не поддерживается")

    print("Всего примеров:", int(metrics["total"]))
    print("Точная совпадение (count / rate):", int(metrics["exact_match"]), f"{metrics['exact_match_rate']:.2%}")
    print("Fallback rate:", f"{metrics['fallback_rate']:.2%}")
    print("F1 (avg / median):", f"{metrics['avg_token_f1']:.3f}", f"{metrics['median_token_f1']:.3f}")

    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with args.export.open("w", encoding="utf-8") as fh:
            json.dump({"metrics": metrics, "details": details}, fh, ensure_ascii=False, indent=2)
        print(f"Отчёт сохранён в {args.export}")


if __name__ == "__main__":
    main()

