"""Работа с хранилищем базы фраз."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DB_PATH, ensure_data_dir


def _default_db() -> dict[str, Any]:
    return {
        "version": "2.0",
        "responses": [
            {
                "name": "greeting",
                "patterns": [
                    "привет",
                    "здравствуй",
                    "приветствую",
                    "добрый",
                    "доброе",
                ],
                "answers": [
                    "Привет! Чем могу помочь?",
                    "Здравствуйте! Что нового?",
                    "Рад тебя видеть! Расскажи, что интересует.",
                ],
                "weight": 1.0,
            },
            {
                "name": "farewell",
                "patterns": ["пока", "до встречи", "увидимся"],
                "answers": [
                    "До встречи! Буду ждать нового разговора.",
                    "Пока! Если понадоблюсь, просто напиши.",
                    "Увидимся! Хорошего дня.",
                ],
                "weight": 0.7,
            },
            {
                "name": "gratitude",
                "patterns": ["спасибо", "благодарю"],
                "answers": [
                    "Всегда пожалуйста!",
                    "Рад был помочь!",
                    "Обращайся, если появятся новые вопросы.",
                ],
                "weight": 0.8,
            },
        ],
        "user_inputs": [],
        "conversation_memory": [],
    }


def _safe_load(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return _default_db()


def load_db() -> dict[str, Any]:
    ensure_data_dir()
    if not DB_PATH.exists():
        db = _default_db()
        save_db(db)
        return db

    data = _safe_load(DB_PATH)
    data.setdefault("version", "2.0")
    data.setdefault("user_inputs", [])
    data.setdefault("conversation_memory", [])
    data.setdefault("responses", [])
    return data


def save_db(db: dict[str, Any]) -> None:
    ensure_data_dir()
    with DB_PATH.open("w", encoding="utf-8") as fh:
        json.dump(db, fh, ensure_ascii=False, indent=2)

