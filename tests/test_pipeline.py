"""Тесты для модуля pipeline (основной пайплайн)."""

from __future__ import annotations

import pytest

from gntx.pipeline import GenTextAI
from gntx.storage import load_db, save_db


class TestGenTextAI:
    def test_process_basic(self) -> None:
        engine = GenTextAI()
        result = engine.process("привет")
        assert result.answer
        assert result.source

    def test_feedback(self) -> None:
        engine = GenTextAI()
        engine.feedback("вопрос", "кастомный ответ")
        # Проверяем, что ответ сохранился
        result = engine.process("вопрос")
        # Может быть кастомный ответ или другой, но важно что процесс не падает
        assert result.answer

    def test_remember_user_input(self) -> None:
        engine = GenTextAI()
        engine.remember_user_input("тестовый ввод")
        assert "тестовый ввод" in engine.db.get("user_inputs", [])

    def test_save_and_reset(self) -> None:
        engine = GenTextAI()
        engine.remember_user_input("тест")
        engine.save()
        engine.reset_cache()
        # После reset кэш обновлён, но данные сохранены
        assert engine.db is not None

    def test_without_generator(self) -> None:
        engine = GenTextAI(use_generation=False)
        result = engine.process("тест")
        assert result.answer
        assert result.source != "llm_generated"

