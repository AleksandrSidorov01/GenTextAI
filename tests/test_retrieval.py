"""Тесты для модуля retrieval (поиск ответов)."""

from __future__ import annotations

import pytest

from gntx.retrieval import CandidateAnswer, choose_answer, collect_memory_candidates, collect_pattern_candidates


class TestCollectPatternCandidates:
    def test_finds_matching_pattern(self) -> None:
        db = {
            "responses": [
                {
                    "name": "greeting",
                    "patterns": ["привет"],
                    "answers": ["Привет!"],
                    "weight": 1.0,
                }
            ]
        }
        candidates = collect_pattern_candidates(db, "привет")
        assert len(candidates) > 0
        assert any(c.answer == "Привет!" for c in candidates)

    def test_no_match(self) -> None:
        db = {
            "responses": [
                {
                    "name": "greeting",
                    "patterns": ["привет"],
                    "answers": ["Привет!"],
                    "weight": 1.0,
                }
            ]
        }
        candidates = collect_pattern_candidates(db, "пока")
        assert len(candidates) == 0

    def test_multiple_answers(self) -> None:
        db = {
            "responses": [
                {
                    "name": "greeting",
                    "patterns": ["привет"],
                    "answers": ["Привет!", "Здравствуй!"],
                    "weight": 1.0,
                }
            ]
        }
        candidates = collect_pattern_candidates(db, "привет")
        assert len(candidates) == 2


class TestCollectMemoryCandidates:
    def test_finds_similar_memory(self) -> None:
        db = {
            "conversation_memory": [
                {
                    "user_input": "как дела",
                    "answer": "Отлично!",
                    "tokens": ["как", "дела"],
                    "weight": 1.0,
                }
            ]
        }
        candidates = collect_memory_candidates(db, "как дела")
        assert len(candidates) > 0

    def test_no_similar_memory(self) -> None:
        db = {
            "conversation_memory": [
                {
                    "user_input": "привет",
                    "answer": "Привет!",
                    "tokens": ["привет"],
                    "weight": 1.0,
                }
            ]
        }
        candidates = collect_memory_candidates(db, "совсем другой вопрос")
        assert len(candidates) == 0


class TestChooseAnswer:
    def test_chooses_from_patterns(self) -> None:
        db = {
            "responses": [
                {
                    "name": "greeting",
                    "patterns": ["привет"],
                    "answers": ["Привет!"],
                    "weight": 1.0,
                }
            ],
            "conversation_memory": [],
        }
        candidate = choose_answer(db, "привет")
        assert candidate.answer == "Привет!"
        assert candidate.source == "greeting"

    def test_fallback_when_no_match(self) -> None:
        db = {"responses": [], "conversation_memory": []}
        fallback = ["Тестовый fallback"]
        candidate = choose_answer(db, "неизвестный вопрос", fallback_answers=fallback)
        assert candidate.answer in fallback
        assert candidate.source == "fallback"

    def test_external_candidates(self) -> None:
        db = {"responses": [], "conversation_memory": []}
        external = [CandidateAnswer(score=2.0, answer="Внешний ответ", source="external")]
        candidate = choose_answer(db, "вопрос", external_candidates=external)
        assert candidate.answer == "Внешний ответ"
        assert candidate.source == "external"

