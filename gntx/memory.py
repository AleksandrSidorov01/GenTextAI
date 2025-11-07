"""Управление пользовательской памятью и историей диалогов."""

from __future__ import annotations

from typing import Any

from .config import MAX_CONVERSATIONS, MAX_USER_MEMORY
from .ranking import normalize_text


def remember_user_input(db: dict[str, Any], text: str) -> None:
    db.setdefault("user_inputs", [])
    db["user_inputs"].append(text)
    if len(db["user_inputs"]) > MAX_USER_MEMORY:
        db["user_inputs"] = db["user_inputs"][-MAX_USER_MEMORY:]


def remember_conversation(db: dict[str, Any], user_input: str, answer: str, base_weight: float = 1.0) -> None:
    memory_entry = {
        "user_input": user_input,
        "answer": answer,
        "tokens": normalize_text(user_input),
        "weight": base_weight,
    }
    db.setdefault("conversation_memory", [])
    db["conversation_memory"].append(memory_entry)
    if len(db["conversation_memory"]) > MAX_CONVERSATIONS:
        db["conversation_memory"] = db["conversation_memory"][-MAX_CONVERSATIONS:]

