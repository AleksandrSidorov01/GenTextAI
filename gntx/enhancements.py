"""Дополнительные улучшения для GenTextAI."""

from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

logger = logging.getLogger("GenTextAI.Enhancements")


@dataclass
class CachedAnswer:
    """Кэшированный ответ."""
    answer: str
    source: str
    confidence: float
    timestamp: float
    hit_count: int = 0


class AnswerCache:
    """Кэш для ответов на часто задаваемые вопросы."""
    
    def __init__(self, max_size: int = 1000, ttl: int = 3600) -> None:
        """
        Args:
            max_size: Максимальное количество записей в кэше
            ttl: Время жизни записи в секундах (по умолчанию 1 час)
        """
        self.cache: dict[str, CachedAnswer] = {}
        self.max_size = max_size
        self.ttl = ttl
        self.hits = 0
        self.misses = 0
    
    def _get_key(self, query: str, user_context: str = "") -> str:
        """Генерирует ключ для кэша."""
        # Нормализуем запрос для лучшего совпадения
        normalized = query.lower().strip()
        if user_context:
            normalized += f"|{user_context}"
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def get(self, query: str, user_context: str = "") -> CachedAnswer | None:
        """Получает ответ из кэша."""
        key = self._get_key(query, user_context)
        
        if key in self.cache:
            cached = self.cache[key]
            # Проверяем TTL
            if time.time() - cached.timestamp < self.ttl:
                cached.hit_count += 1
                self.hits += 1
                logger.debug(f"Кэш попадание для запроса: {query[:50]}")
                return cached
            else:
                # Удаляем устаревшую запись
                del self.cache[key]
        
        self.misses += 1
        return None
    
    def set(self, query: str, answer: str, source: str, confidence: float, user_context: str = "") -> None:
        """Сохраняет ответ в кэш."""
        key = self._get_key(query, user_context)
        
        # Если кэш переполнен, удаляем наименее используемые записи
        if len(self.cache) >= self.max_size:
            # Удаляем 10% наименее используемых
            sorted_items = sorted(self.cache.items(), key=lambda x: x[1].hit_count)
            to_remove = len(sorted_items) // 10
            for k, _ in sorted_items[:to_remove]:
                del self.cache[k]
        
        self.cache[key] = CachedAnswer(
            answer=answer,
            source=source,
            confidence=confidence,
            timestamp=time.time(),
        )
        logger.debug(f"Ответ закэширован для запроса: {query[:50]}")
    
    def get_stats(self) -> dict[str, Any]:
        """Возвращает статистику кэша."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        return {
            "size": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
        }
    
    def clear(self) -> None:
        """Очищает кэш."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        logger.info("Кэш очищен")


def get_time_context() -> dict[str, Any]:
    """
    Возвращает временной контекст (время суток, день недели).
    
    Returns:
        Словарь с временным контекстом
    """
    now = datetime.now()
    hour = now.hour
    weekday = now.weekday()  # 0 = понедельник, 6 = воскресенье
    
    # Определяем время суток
    if 5 <= hour < 12:
        time_of_day = "утро"
    elif 12 <= hour < 17:
        time_of_day = "день"
    elif 17 <= hour < 22:
        time_of_day = "вечер"
    else:
        time_of_day = "ночь"
    
    # Дни недели
    weekdays = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
    weekday_name = weekdays[weekday]
    
    # Выходной или рабочий день
    is_weekend = weekday >= 5
    
    return {
        "hour": hour,
        "time_of_day": time_of_day,
        "weekday": weekday_name,
        "is_weekend": is_weekend,
        "timestamp": now.timestamp(),
    }


def adapt_answer_to_time(answer: str, time_context: dict[str, Any]) -> str:
    """
    Адаптирует ответ на основе времени суток.
    
    Args:
        answer: Исходный ответ
        time_context: Временной контекст
    
    Returns:
        Адаптированный ответ
    """
    time_of_day = time_context.get("time_of_day", "")
    is_weekend = time_context.get("is_weekend", False)
    
    # Добавляем приветствие в зависимости от времени суток
    if answer.lower().startswith(("привет", "здравствуй", "добрый")):
        if time_of_day == "утро":
            if not answer.startswith("Доброе утро"):
                answer = answer.replace("Привет", "Доброе утро", 1).replace("привет", "доброе утро", 1)
        elif time_of_day == "день":
            if not any(word in answer.lower() for word in ["добрый день", "добрый"]):
                answer = answer.replace("Привет", "Добрый день", 1).replace("привет", "добрый день", 1)
        elif time_of_day == "вечер":
            if not answer.startswith("Добрый вечер"):
                answer = answer.replace("Привет", "Добрый вечер", 1).replace("привет", "добрый вечер", 1)
    
    # Упоминание выходных
    if is_weekend and "выходной" not in answer.lower():
        # Можно добавить упоминание выходного, но не всегда
        pass
    
    return answer


def generate_clarifying_questions(question: str, confidence: float) -> list[str]:
    """
    Генерирует уточняющие вопросы, если уверенность низкая.
    
    Args:
        question: Вопрос пользователя
        confidence: Уверенность в ответе
    
    Returns:
        Список уточняющих вопросов
    """
    if confidence >= 0.5:
        return []
    
    question_lower = question.lower()
    clarifying = []
    
    # Общие уточняющие вопросы
    if "как" in question_lower:
        clarifying.append("Можешь уточнить, что именно тебя интересует?")
    elif "что" in question_lower:
        clarifying.append("О чём именно ты хочешь узнать?")
    elif "когда" in question_lower:
        clarifying.append("Можешь указать временные рамки?")
    elif "где" in question_lower:
        clarifying.append("О каком месте идёт речь?")
    else:
        clarifying.append("Можешь рассказать подробнее?")
    
    return clarifying[:2]  # Максимум 2 вопроса


def evaluate_answer_quality(answer: str, question: str) -> dict[str, float]:
    """
    Оценивает качество ответа.
    
    Args:
        answer: Ответ
        question: Вопрос
    
    Returns:
        Словарь с метриками качества
    """
    metrics = {
        "length_score": 0.0,
        "relevance_score": 0.0,
        "completeness_score": 0.0,
    }
    
    # Оценка длины (не слишком короткий, не слишком длинный)
    answer_length = len(answer.split())
    if 5 <= answer_length <= 100:
        metrics["length_score"] = 1.0
    elif answer_length < 5:
        metrics["length_score"] = answer_length / 5.0
    else:
        metrics["length_score"] = max(0.0, 1.0 - (answer_length - 100) / 50.0)
    
    # Оценка релевантности (есть ли ключевые слова из вопроса)
    question_words = set(question.lower().split())
    answer_words = set(answer.lower().split())
    overlap = len(question_words & answer_words)
    if question_words:
        metrics["relevance_score"] = min(overlap / len(question_words), 1.0)
    
    # Оценка полноты (не fallback ответ)
    fallback_indicators = ["не знаю", "расскажи подробнее", "попробую учесть"]
    if not any(indicator in answer.lower() for indicator in fallback_indicators):
        metrics["completeness_score"] = 1.0
    
    # Общая оценка
    metrics["overall_score"] = (
        metrics["length_score"] * 0.3 +
        metrics["relevance_score"] * 0.4 +
        metrics["completeness_score"] * 0.3
    )
    
    return metrics

