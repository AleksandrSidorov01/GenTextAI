"""Интерактивный CLI для GenTextAI."""

from __future__ import annotations

import argparse
import logging

from gntx.logging_config import setup_logging
from gntx.pipeline import GenTextAI
from gntx.rag import load_retriever, resolve_index_path

logger = logging.getLogger("GenTextAI.CLI")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Интерактивный режим GenTextAI")
    parser.add_argument("--index", help="Путь к векторному индексу (по умолчанию ищется автоматически)")
    parser.add_argument("--no-retriever", action="store_true", help="Отключить подключение векторного индекса")
    return parser.parse_args()


def main() -> None:
    setup_logging(console=False)  # В CLI не нужны логи в консоль, только в файл
    args = parse_args()
    if args.no_retriever:
        retriever = None
    else:
        resolved_path = resolve_index_path(args.index)
        retriever = load_retriever(resolved_path, allow_missing=True)
        if retriever and resolved_path:
            logger.info(f"Загружен индекс RAG из {resolved_path} (модель: {retriever.model_name})")
            print(f"[INFO] Загружен индекс RAG из {resolved_path} (модель: {retriever.model_name}).")
        elif resolved_path:
            logger.warning(f"Индекс {resolved_path} не найден. Запуск без RAG.")
            print(f"[WARN] Индекс {resolved_path} не найден. Запуск без RAG.")
        else:
            logger.info("Индекс не указан. Запуск без RAG.")
            print("[INFO] Индекс не указан. Запуск без RAG.")
    engine = GenTextAI(retriever=retriever)
    logger.info("GenTextAI CLI запущен")
    print("GenTextAI запущен. Введите сообщение (или 'выход' для завершения).")

    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGenTextAI: До встречи!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"выход", "exit", "quit"}:
            print("GenTextAI: До встречи!")
            break

        engine.remember_user_input(user_input)
        candidate = engine.process(user_input)
        print(f"GenTextAI: {candidate.answer}")
        print(f"(Источник ответа: {candidate.source})")

        user_feedback = input(
            "Если хочешь улучшить ответ, введи свой вариант (или нажми Enter, чтобы оставить как есть): "
        ).strip()

        if user_feedback:
            propagated_count = engine.feedback(user_input, user_feedback)
            if propagated_count > 0:
                print(f"GenTextAI: Спасибо! Я запомнил твой вариант и применил его к {propagated_count} похожим вопросам.")
            else:
                print("GenTextAI: Спасибо! Я запомнил твой вариант ответа.")

        engine.save()


if __name__ == "__main__":
    main()

