"""Конфигурация и фикстуры для тестов."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from gntx import storage


@pytest.fixture
def temp_db_path(tmp_path: Path) -> Path:
    """Создаёт временный путь для базы данных."""
    return tmp_path / "test_db.json"


@pytest.fixture
def sample_db(temp_db_path: Path) -> dict:
    """Создаёт тестовую базу данных."""
    db = {
        "version": "2.0",
        "responses": [
            {
                "name": "greeting",
                "patterns": ["привет", "здравствуй"],
                "answers": ["Привет!", "Здравствуй!"],
                "weight": 1.0,
            }
        ],
        "user_inputs": [],
        "conversation_memory": [
            {
                "user_input": "тестовый вопрос",
                "answer": "тестовый ответ",
                "tokens": ["тестовый", "вопрос"],
                "weight": 1.0,
            }
        ],
    }
    with temp_db_path.open("w", encoding="utf-8") as fh:
        json.dump(db, fh, ensure_ascii=False)
    return db

