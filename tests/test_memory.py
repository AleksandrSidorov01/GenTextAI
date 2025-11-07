"""Тесты для модуля memory (управление памятью)."""

from __future__ import annotations

import pytest

from gntx.config import MAX_CONVERSATIONS, MAX_USER_MEMORY
from gntx.memory import remember_conversation, remember_user_input


class TestRememberUserInput:
    def test_adds_input(self) -> None:
        db = {"user_inputs": []}
        remember_user_input(db, "тестовый ввод")
        assert "тестовый ввод" in db["user_inputs"]

    def test_limits_memory(self) -> None:
        db = {"user_inputs": []}
        for i in range(MAX_USER_MEMORY + 10):
            remember_user_input(db, f"ввод {i}")
        assert len(db["user_inputs"]) == MAX_USER_MEMORY
        assert db["user_inputs"][0] == f"ввод 10"  # Старые удалены


class TestRememberConversation:
    def test_adds_conversation(self) -> None:
        db = {"conversation_memory": []}
        remember_conversation(db, "вопрос", "ответ")
        assert len(db["conversation_memory"]) == 1
        entry = db["conversation_memory"][0]
        assert entry["user_input"] == "вопрос"
        assert entry["answer"] == "ответ"
        assert "tokens" in entry

    def test_respects_weight(self) -> None:
        db = {"conversation_memory": []}
        remember_conversation(db, "вопрос", "ответ", base_weight=2.0)
        entry = db["conversation_memory"][0]
        assert entry["weight"] == 2.0

    def test_limits_conversations(self) -> None:
        db = {"conversation_memory": []}
        for i in range(MAX_CONVERSATIONS + 10):
            remember_conversation(db, f"вопрос {i}", f"ответ {i}")
        assert len(db["conversation_memory"]) == MAX_CONVERSATIONS
        assert db["conversation_memory"][0]["user_input"] == f"вопрос 10"

