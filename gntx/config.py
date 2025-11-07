"""Конфигурация путей и базовых параметров GenTextAI."""

from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "phrases_db.json"
INDEX_DIR = DATA_DIR / "indexes"
DEFAULT_INDEX_PATH = INDEX_DIR / "main"

MAX_USER_MEMORY = 500
MAX_CONVERSATIONS = 1000


def ensure_data_dir() -> None:
    """Гарантирует наличие директории с данными."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

