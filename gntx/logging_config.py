"""Настройка структурированного логирования для GenTextAI."""

from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional

from gntx.config import BASE_DIR

LOGS_DIR = BASE_DIR / "logs"
DEFAULT_LOG_LEVEL = logging.INFO


def setup_logging(
    log_level: Optional[str] = None,
    log_file: Optional[Path] = None,
    console: bool = True,
) -> None:
    """
    Настраивает структурированное логирование для GenTextAI.

    Args:
        log_level: Уровень логирования (DEBUG, INFO, WARNING, ERROR). По умолчанию из окружения или INFO.
        log_file: Путь к файлу логов. По умолчанию logs/gentextai.log
        console: Выводить ли логи в консоль
    """
    # Определяем уровень логирования
    level_str = log_level or os.environ.get("GENTEXTAI_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)

    # Создаём директорию для логов
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOGS_DIR / "gentextai.log"

    # Формат логов
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Настраиваем root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Удаляем существующие обработчики
    root_logger.handlers.clear()

    # Файловый обработчик с ротацией
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Консольный обработчик
    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    logging.info(f"Логирование настроено: уровень={level_str}, файл={log_file}")


def get_logger(name: str) -> logging.Logger:
    """
    Получает логгер с указанным именем.

    Args:
        name: Имя логгера (обычно __name__ модуля)

    Returns:
        Настроенный логгер
    """
    return logging.getLogger(name)

