"""Умный поиск релевантных прошлых диалогов в памяти пользователя."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .ranking import normalize_text, cosine_similarity

logger = logging.getLogger("GenTextAI.SmartRecall")


@dataclass
class RecalledDialogue:
    """Вспомненный диалог из истории."""

    question: str
    answer: str
    source: str
    timestamp: float
    relevance: float  # Релевантность к текущему запросу (0.0-1.0)

    def to_context_string(self) -> str:
        """Форматирует диалог для использования в контексте."""
        return f"Ранее: {self.question} → {self.answer}"


class SmartRecall:
    """Умный поиск в истории диалогов пользователя."""

    def __init__(self, min_relevance: float = 0.5, max_recalls: int = 3) -> None:
        """
        Инициализирует умный recall.

        Args:
            min_relevance: Минимальная релевантность для recall (0.0-1.0)
            max_recalls: Максимальное количество вспоминаемых диалогов
        """
        self.min_relevance = min_relevance
        self.max_recalls = max_recalls

    def find_relevant_history(
        self,
        current_question: str,
        user_history: list[dict[str, Any]],
        exclude_recent_n: int = 3,
    ) -> list[RecalledDialogue]:
        """
        Ищет релевантные диалоги в истории пользователя.

        Args:
            current_question: Текущий вопрос пользователя
            user_history: История диалогов пользователя
            exclude_recent_n: Исключить последние N диалогов (они уже в контексте)

        Returns:
            Список релевантных диалогов, отсортированных по релевантности
        """
        if not user_history or len(user_history) <= exclude_recent_n:
            return []

        # Исключаем последние N диалогов (они уже в активном контексте)
        history_to_search = user_history[:-exclude_recent_n] if exclude_recent_n > 0 else user_history

        if not history_to_search:
            return []

        # Нормализуем текущий вопрос
        current_tokens = Counter(normalize_text(current_question, remove_stopwords=True))

        recalled_dialogues = []

        for entry in history_to_search:
            question = entry.get("question", "")
            answer = entry.get("answer", "")
            source = entry.get("source", "")
            timestamp = entry.get("timestamp", 0.0)

            if not question:
                continue

            # Вычисляем релевантность
            relevance = self._calculate_relevance(current_question, question, current_tokens)

            # Фильтруем по минимальной релевантности
            if relevance >= self.min_relevance:
                recalled_dialogues.append(
                    RecalledDialogue(
                        question=question,
                        answer=answer,
                        source=source,
                        timestamp=timestamp,
                        relevance=relevance,
                    )
                )

        # Сортируем по релевантности (убывание)
        recalled_dialogues.sort(key=lambda x: x.relevance, reverse=True)

        # Ограничиваем количество
        result = recalled_dialogues[:self.max_recalls]

        if result:
            logger.info(f"Вспомнено {len(result)} релевантных диалогов (релевантность: {[f'{r.relevance:.2f}' for r in result]})")

        return result

    def _calculate_relevance(
        self,
        current_question: str,
        history_question: str,
        current_tokens: Counter | None = None,
    ) -> float:
        """
        Вычисляет релевантность исторического диалога к текущему вопросу.

        Args:
            current_question: Текущий вопрос
            history_question: Вопрос из истории
            current_tokens: Токены текущего вопроса (опционально, для оптимизации)

        Returns:
            Релевантность (0.0-1.0)
        """
        if not current_tokens:
            current_tokens = Counter(normalize_text(current_question, remove_stopwords=True))

        history_tokens = Counter(normalize_text(history_question, remove_stopwords=True))

        # Базовая семантическая близость через косинусную меру
        semantic_similarity = cosine_similarity(current_tokens, history_tokens)

        # Бонус за полное совпадение ключевых слов
        current_keywords = self._extract_keywords(current_question)
        history_keywords = self._extract_keywords(history_question)

        if current_keywords and history_keywords:
            keyword_overlap = len(current_keywords & history_keywords) / len(current_keywords)
        else:
            keyword_overlap = 0.0

        # Комбинируем метрики
        relevance = semantic_similarity * 0.7 + keyword_overlap * 0.3

        return min(relevance, 1.0)

    def _extract_keywords(self, text: str, top_n: int = 5) -> set[str]:
        """
        Извлекает ключевые слова из текста.

        Args:
            text: Текст для анализа
            top_n: Количество ключевых слов

        Returns:
            Множество ключевых слов
        """
        tokens = normalize_text(text, remove_stopwords=True)

        # Фильтруем слишком короткие слова
        meaningful_tokens = [t for t in tokens if len(t) >= 3]

        # Берем наиболее частые
        token_freq = Counter(meaningful_tokens)
        keywords = {word for word, _ in token_freq.most_common(top_n)}

        return keywords

    def format_recalls_for_context(self, recalls: list[RecalledDialogue]) -> str:
        """
        Форматирует вспомненные диалоги для добавления в контекст.

        Args:
            recalls: Список вспомненных диалогов

        Returns:
            Отформатированная строка для контекста
        """
        if not recalls:
            return ""

        formatted = ["Релевантная информация из прошлых диалогов:"]
        for i, recall in enumerate(recalls, 1):
            formatted.append(f"{i}. {recall.to_context_string()}")

        return "\n".join(formatted)

    def should_recall(
        self,
        current_question: str,
        recent_context_size: int,
    ) -> bool:
        """
        Определяет, нужно ли использовать recall для текущего вопроса.

        Args:
            current_question: Текущий вопрос
            recent_context_size: Размер недавнего контекста

        Returns:
            True, если recall рекомендуется
        """
        # Recall полезен для:
        # 1. Сложных вопросов (длинные, с конкретикой)
        # 2. Вопросов про прошлое ("помнишь", "раньше", "ранее")
        # 3. Когда недавний контекст невелик (< 5 сообщений)

        question_lower = current_question.lower()

        # Явные ссылки на прошлое
        past_references = ["помнишь", "раньше", "ранее", "тогда", "в прошлый раз", "до этого"]
        has_past_reference = any(ref in question_lower for ref in past_references)

        # Длинный вопрос с деталями
        is_detailed = len(current_question.split()) > 10

        # Малый контекст
        small_context = recent_context_size < 5

        return has_past_reference or (is_detailed and small_context)
