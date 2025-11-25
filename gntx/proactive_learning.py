"""Проактивное обучение на основе поведения пользователя."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("GenTextAI.ProactiveLearning")


@dataclass
class InteractionPattern:
    """Паттерн взаимодействия пользователя."""

    question: str
    answer: str
    reformulated: bool = False  # Был ли вопрос переформулирован
    response_time: float = 0.0  # Время до следующего сообщения
    confidence: float = 0.0  # Уверенность бота в ответе
    timestamp: float = 0.0


class ProactiveLearning:
    """Проактивное обучение бота на основе поведения пользователя."""

    def __init__(self, db: dict[str, Any]) -> None:
        """
        Инициализирует проактивное обучение.

        Args:
            db: База данных бота
        """
        self.db = db
        self.interaction_history: deque[InteractionPattern] = deque(maxlen=50)
        self.last_question_time = 0.0
        self.last_question = ""
        self.last_answer = ""
        self.last_confidence = 0.0

    def record_interaction(
        self,
        question: str,
        answer: str,
        confidence: float,
    ) -> None:
        """
        Записывает взаимодействие с пользователем.

        Args:
            question: Вопрос пользователя
            answer: Ответ бота
            confidence: Уверенность бота в ответе
        """
        current_time = time.time()

        # Вычисляем время ответа пользователя
        response_time = 0.0
        if self.last_question_time > 0:
            response_time = current_time - self.last_question_time

        # Проверяем, не является ли это переформулировкой предыдущего вопроса
        is_reformulation = self._is_reformulation(question, self.last_question)

        pattern = InteractionPattern(
            question=question,
            answer=answer,
            reformulated=is_reformulation,
            response_time=response_time,
            confidence=confidence,
            timestamp=current_time,
        )

        self.interaction_history.append(pattern)

        # Обновляем состояние
        self.last_question = question
        self.last_answer = answer
        self.last_confidence = confidence
        self.last_question_time = current_time

        # Анализируем паттерн и обучаемся
        self._analyze_and_learn(pattern)

    def _is_reformulation(self, current: str, previous: str) -> bool:
        """
        Определяет, является ли текущий вопрос переформулировкой предыдущего.

        Args:
            current: Текущий вопрос
            previous: Предыдущий вопрос

        Returns:
            True, если это переформулировка
        """
        if not previous or not current:
            return False

        # Быстрая проверка по времени - если прошло меньше 10 секунд
        if self.last_question_time > 0 and (time.time() - self.last_question_time) > 10:
            return False

        # Проверяем семантическую близость
        from .ranking import normalize_text, cosine_similarity
        from collections import Counter

        current_tokens = Counter(normalize_text(current, remove_stopwords=True))
        previous_tokens = Counter(normalize_text(previous, remove_stopwords=True))

        similarity = cosine_similarity(current_tokens, previous_tokens)

        # Если схожесть высокая (> 0.6), это вероятно переформулировка
        if similarity > 0.6:
            logger.info(f"Обнаружена переформулировка вопроса (схожесть: {similarity:.2f})")
            return True

        # Проверяем маркеры переформулировки
        reformulation_markers = [
            "то есть", "другими словами", "иначе говоря",
            "точнее", "уточню", "перефразирую",
            "ну как", "ну короче", "проще говоря",
        ]

        current_lower = current.lower()
        has_marker = any(marker in current_lower for marker in reformulation_markers)

        return has_marker

    def _analyze_and_learn(self, pattern: InteractionPattern) -> None:
        """
        Анализирует паттерн взаимодействия и обучается.

        Args:
            pattern: Паттерн взаимодействия
        """
        # 1. Обучение на переформулировках (ответ был неточен)
        if pattern.reformulated and self.last_answer:
            logger.info(f"Обучение: ответ на '{self.last_question[:50]}...' был неточен (переформулировка)")
            # Понижаем вес предыдущего ответа
            self._downgrade_answer(self.last_question, self.last_answer)

        # 2. Обучение на длинных паузах (ответ был хорошим)
        elif pattern.response_time > 15.0 and self.last_confidence > 0.5:
            logger.info(f"Обучение: ответ на '{self.last_question[:50]}...' был успешен (долгая пауза)")
            # Повышаем вес успешного ответа
            self._upgrade_answer(self.last_question, self.last_answer)

        # 3. Обучение на быстрых паузах с низкой уверенностью (ответ был плохим)
        elif pattern.response_time < 3.0 and self.last_confidence < 0.4:
            logger.info(f"Обучение: ответ на '{self.last_question[:50]}...' был неудачен (быстрая реакция при низкой уверенности)")
            self._downgrade_answer(self.last_question, self.last_answer)

        # 4. Обучение на последовательностях (если пользователь последовательно задает вопросы)
        self._detect_sequential_patterns()

    def _upgrade_answer(self, question: str, answer: str) -> None:
        """
        Повышает вес успешного ответа.

        Args:
            question: Вопрос
            answer: Ответ
        """
        # Повышаем вес в памяти диалогов
        for entry in self.db.get("conversation_memory", []):
            if entry.get("user_input") == question and entry.get("answer") == answer:
                current_weight = entry.get("weight", 1.0)
                entry["weight"] = min(current_weight * 1.15, 2.5)
                logger.debug(f"Повышен вес ответа до {entry['weight']:.2f}")
                break

        # Повышаем вес в паттернах
        for response in self.db.get("responses", []):
            answers = response.get("answers", [])
            if answer in answers:
                current_weight = response.get("weight", 1.0)
                response["weight"] = min(current_weight * 1.1, 2.0)
                logger.debug(f"Повышен вес паттерна до {response['weight']:.2f}")
                break

    def _downgrade_answer(self, question: str, answer: str) -> None:
        """
        Понижает вес неудачного ответа.

        Args:
            question: Вопрос
            answer: Ответ
        """
        # Понижаем вес в памяти диалогов
        for entry in self.db.get("conversation_memory", []):
            if entry.get("user_input") == question and entry.get("answer") == answer:
                current_weight = entry.get("weight", 1.0)
                entry["weight"] = max(current_weight * 0.85, 0.3)
                logger.debug(f"Понижен вес ответа до {entry['weight']:.2f}")
                break

        # Понижаем вес в паттернах
        for response in self.db.get("responses", []):
            answers = response.get("answers", [])
            if answer in answers:
                current_weight = response.get("weight", 1.0)
                response["weight"] = max(current_weight * 0.9, 0.5)
                logger.debug(f"Понижен вес паттерна до {response['weight']:.2f}")
                break

    def _detect_sequential_patterns(self) -> None:
        """
        Определяет последовательные паттерны в диалоге.

        Например, если пользователь часто спрашивает A, затем B,
        можно предсказывать B после A.
        """
        if len(self.interaction_history) < 3:
            return

        # Берем последние 3 взаимодействия
        recent = list(self.interaction_history)[-3:]

        # Проверяем, нет ли повторяющейся последовательности
        # Это можно использовать для предсказаний или рекомендаций
        # (пока просто логируем)

        questions = [p.question for p in recent]
        logger.debug(f"Последовательность вопросов: {[q[:20] for q in questions]}")

    def get_learning_stats(self) -> dict[str, Any]:
        """
        Возвращает статистику обучения.

        Returns:
            Словарь со статистикой
        """
        if not self.interaction_history:
            return {
                "total_interactions": 0,
                "reformulations": 0,
                "successful_interactions": 0,
                "failed_interactions": 0,
            }

        total = len(self.interaction_history)
        reformulations = sum(1 for p in self.interaction_history if p.reformulated)
        successful = sum(1 for p in self.interaction_history if p.response_time > 15.0 and p.confidence > 0.5)
        failed = sum(1 for p in self.interaction_history if p.reformulated or (p.response_time < 3.0 and p.confidence < 0.4))

        return {
            "total_interactions": total,
            "reformulations": reformulations,
            "reformulation_rate": reformulations / total if total > 0 else 0.0,
            "successful_interactions": successful,
            "failed_interactions": failed,
            "success_rate": (total - failed) / total if total > 0 else 0.0,
        }

    def suggest_improvements(self, max_suggestions: int = 5) -> list[dict[str, Any]]:
        """
        Предлагает улучшения на основе анализа взаимодействий.

        Args:
            max_suggestions: Максимальное количество предложений

        Returns:
            Список предложений для улучшения
        """
        suggestions = []

        # Анализируем паттерны с переформулировками
        reformulated_patterns = [p for p in self.interaction_history if p.reformulated]

        for pattern in reformulated_patterns[-max_suggestions:]:
            suggestions.append({
                "type": "reformulation",
                "original_question": pattern.question,
                "current_answer": pattern.answer,
                "reason": "Пользователь переформулировал вопрос - ответ был неточен",
                "priority": "high",
            })

        # Анализируем паттерны с низкой уверенностью и быстрой реакцией
        failed_patterns = [
            p for p in self.interaction_history
            if p.response_time < 3.0 and p.confidence < 0.4 and not p.reformulated
        ]

        for pattern in failed_patterns[-max_suggestions:]:
            suggestions.append({
                "type": "low_confidence",
                "original_question": pattern.question,
                "current_answer": pattern.answer,
                "reason": "Низкая уверенность и быстрая реакция пользователя",
                "priority": "medium",
            })

        return suggestions[:max_suggestions]
