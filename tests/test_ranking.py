"""Тесты для модуля ranking (нормализация и скоринг)."""

from __future__ import annotations

from collections import Counter

import pytest

from gntx.ranking import cosine_similarity, normalize_text, score_pattern


class TestNormalizeText:
    def test_basic_normalization(self) -> None:
        result = normalize_text("Привет, как дела?")
        assert result == ["привет", "как", "дела"]

    def test_removes_punctuation(self) -> None:
        result = normalize_text("Hello, world!!!")
        assert result == ["hello", "world"]

    def test_lowercase(self) -> None:
        result = normalize_text("ПРИВЕТ МИР")
        assert result == ["привет", "мир"]

    def test_empty_string(self) -> None:
        result = normalize_text("")
        assert result == []

    def test_multiple_spaces(self) -> None:
        result = normalize_text("много    пробелов")
        assert result == ["много", "пробелов"]


class TestCosineSimilarity:
    def test_identical_counters(self) -> None:
        a = Counter(["привет", "мир"])
        b = Counter(["привет", "мир"])
        assert cosine_similarity(a, b) == pytest.approx(1.0)

    def test_no_overlap(self) -> None:
        a = Counter(["привет"])
        b = Counter(["пока"])
        assert cosine_similarity(a, b) == 0.0

    def test_partial_overlap(self) -> None:
        a = Counter(["привет", "мир"])
        b = Counter(["привет", "друг"])
        result = cosine_similarity(a, b)
        assert 0.0 < result < 1.0

    def test_empty_counters(self) -> None:
        assert cosine_similarity(Counter(), Counter()) == 0.0

    def test_one_empty(self) -> None:
        a = Counter(["привет"])
        assert cosine_similarity(a, Counter()) == 0.0


class TestScorePattern:
    def test_exact_match(self) -> None:
        user_tokens = ["привет", "мир"]
        score = score_pattern(user_tokens, "привет мир")
        assert score == pytest.approx(1.0)

    def test_partial_match(self) -> None:
        user_tokens = ["привет"]
        score = score_pattern(user_tokens, "привет мир")
        assert score == pytest.approx(0.5)

    def test_no_match(self) -> None:
        user_tokens = ["пока"]
        score = score_pattern(user_tokens, "привет мир")
        assert score == 0.0

    def test_empty_pattern(self) -> None:
        user_tokens = ["привет"]
        score = score_pattern(user_tokens, "")
        assert score == 0.0

