"""Поиск кандидатов ответов из паттернов, памяти и будущих источников."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List

from .ranking import calculate_relevance_score, cosine_similarity, is_simple_question, normalize_text, score_pattern

try:
    from .feedback import get_feedback_score
except ImportError:
    # Fallback если модуль feedback недоступен
    def get_feedback_score(answer: str, pattern_name: str | None, db: dict) -> float:
        return 1.0


@dataclass
class CandidateAnswer:
    score: float
    answer: str
    source: str
    confidence: float = 0.0  # Уверенность в ответе (0.0-1.0)
    pattern_name: str | None = None  # Имя паттерна для фидбека
    pattern_id: str | None = None  # ID паттерна для фидбека
    
    def __post_init__(self) -> None:
        """Вычисляет confidence на основе score, если не задан явно."""
        if self.confidence == 0.0 and self.score > 0:
            # Нормализуем score в confidence (примерная эвристика)
            self.confidence = min(self.score / 2.0, 1.0) if self.score < 2.0 else 1.0


def _pattern_entries(db: dict) -> Iterable[dict]:
    return db.get("responses", [])


def collect_pattern_candidates(
    db: dict,
    user_input: str,
    min_relevance: float = 0.3,
    use_deep_analysis: bool = True,
) -> List[CandidateAnswer]:
    """
    Собирает кандидатов из паттернов с улучшенным анализом.
    
    Args:
        db: База данных
        user_input: Пользовательский запрос
        min_relevance: Минимальная релевантность для включения кандидата
        use_deep_analysis: Использовать глубокий анализ (более точный, но медленнее)
    """
    user_tokens = normalize_text(user_input, remove_stopwords=True)
    user_tokens_set = set(user_tokens)
    candidates: list[CandidateAnswer] = []
    
    for entry in _pattern_entries(db):
        weight = entry.get("weight", 1.0)
        patterns: Iterable[str] = entry.get("patterns", [])
        answers: Iterable[str] = entry.get("answers", [])
        if not answers:
            continue

        best_score = 0.0
        best_pattern = ""
        
        # Глубокий анализ: используем calculate_relevance_score для каждого паттерна
        if use_deep_analysis:
            for pattern in patterns:
                relevance = calculate_relevance_score(user_input, pattern)
                if relevance > best_score:
                    best_score = relevance
                    best_pattern = pattern
        else:
            # Быстрый анализ: используем score_pattern
            pattern_scores = [score_pattern(user_tokens_set, pattern, use_strict=True) for pattern in patterns]
            best_score = max(pattern_scores, default=0.0)
            if pattern_scores:
                best_pattern = patterns[pattern_scores.index(best_score)]
        
        # Фильтруем по минимальной релевантности
        if best_score < min_relevance:
            continue
        
        # Комбинированный score с весом
        score = best_score * weight
        
        # Вычисляем confidence на основе релевантности
        # Для глубокого анализа confidence = relevance, для быстрого - нормализуем
        if use_deep_analysis:
            confidence = best_score
        else:
            confidence = min(best_score * 1.2, 1.0) if best_score > 0 else 0.0
        
        # Добавляем кандидатов только если релевантность достаточна
        if score > 0 and confidence >= min_relevance:
            pattern_name = entry.get("name", "pattern")
            for answer in answers:
                candidates.append(
                    CandidateAnswer(
                        score=score,
                        answer=answer,
                        source=pattern_name,
                        confidence=confidence,
                        pattern_name=pattern_name,
                    )
                )
    
    return candidates


def collect_memory_candidates(
    db: dict,
    user_input: str,
    min_relevance: float = 0.3,
    use_deep_analysis: bool = True,
) -> List[CandidateAnswer]:
    """
    Собирает кандидатов из памяти с улучшенным анализом.
    
    Args:
        db: База данных
        user_input: Пользовательский запрос
        min_relevance: Минимальная релевантность
        use_deep_analysis: Использовать глубокий анализ
    """
    candidates: list[CandidateAnswer] = []
    
    # Нормализуем пользовательский запрос
    user_tokens = normalize_text(user_input, remove_stopwords=True)
    user_counter = Counter(user_tokens)

    for sample in db.get("conversation_memory", []):
        user_input_memory = sample.get("user_input", "")
        tokens = sample.get("tokens", [])
        answer = sample.get("answer")
        if not answer or not user_input_memory:
            continue

        # Используем глубокий анализ если доступен
        if use_deep_analysis and user_input_memory:
            relevance = calculate_relevance_score(user_input, user_input_memory)
            if relevance < min_relevance:
                continue
            confidence = relevance
        else:
            # Быстрый анализ через косинусную близость
            if not tokens:
                continue
            sample_counter = Counter(tokens)
            similarity = cosine_similarity(user_counter, sample_counter)
            if similarity <= 0 or similarity < min_relevance:
                continue
            relevance = similarity
            confidence = min(similarity * 1.3, 1.0)

        weight = sample.get("weight", 1.2)
        score = relevance * weight
        
        candidates.append(
            CandidateAnswer(
                score=score,
                answer=answer,
                source=sample.get("source", "memory"),
                confidence=confidence,
            )
        )
    return candidates


def choose_answer(
    db: dict,
    user_input: str,
    fallback_answers: list[str] | None = None,
    external_candidates: list[CandidateAnswer] | None = None,
    use_smart_ranking: bool = True,
    min_confidence: float = 0.3,
    use_deep_analysis: bool = True,
) -> CandidateAnswer:
    """
    Выбирает лучший ответ из кандидатов с улучшенной фильтрацией.
    
    Args:
        db: База данных
        user_input: Входной запрос пользователя
        fallback_answers: Резервные ответы
        external_candidates: Внешние кандидаты (RAG, LLM)
        use_smart_ranking: Использовать умное ранжирование (выбор лучшего) вместо случайного
        min_confidence: Минимальная уверенность для выбора ответа
        use_deep_analysis: Использовать глубокий анализ паттернов
    
    Returns:
        Выбранный кандидат с оценкой confidence
    """
    fallback_answers = fallback_answers or [
        "Я пока не знаю, что ответить. Расскажи подробнее.",
        "Интересно! Записал твои слова, попробую учесть в будущем.",
        "Спасибо за сообщение. Возможно, позже я смогу ответить точнее.",
    ]

    # Определяем минимальную релевантность на основе сложности вопроса
    is_simple = is_simple_question(user_input)
    min_relevance = 0.4 if is_simple else 0.3  # Для простых вопросов требуем более высокую релевантность

    candidates = collect_pattern_candidates(db, user_input, min_relevance=min_relevance, use_deep_analysis=use_deep_analysis)
    candidates.extend(collect_memory_candidates(db, user_input, min_relevance=min_relevance, use_deep_analysis=use_deep_analysis))
    if external_candidates:
        candidates.extend(external_candidates)

    # Фильтруем кандидатов по минимальной уверенности
    filtered_candidates = [c for c in candidates if c.confidence >= min_confidence]

    if not filtered_candidates:
        answer = random.choice(fallback_answers)
        return CandidateAnswer(score=0.0, answer=answer, source="fallback", confidence=0.0)

    # Улучшенное ранжирование: выбираем лучший кандидат
    if use_smart_ranking:
        # Применяем feedback_score к каждому кандидату
        for candidate in filtered_candidates:
            feedback_multiplier = get_feedback_score(candidate.answer, candidate.pattern_name, db)
            candidate.score *= feedback_multiplier
        
        # Сортируем по комбинированному score (score * confidence)
        filtered_candidates.sort(key=lambda c: c.score * c.confidence, reverse=True)
        best = filtered_candidates[0]
        
        # Для простых вопросов требуем более высокую уверенность
        required_confidence = 0.5 if is_simple else min_confidence
        if best.confidence < required_confidence:
            answer = random.choice(fallback_answers)
            return CandidateAnswer(score=0.0, answer=answer, source="fallback", confidence=0.0)
        
        return best
    
    # Старое вероятностное ранжирование (для обратной совместимости)
    total_score = sum(candidate.score for candidate in candidates)
    threshold = random.uniform(0, total_score)
    cumulative = 0.0
    for candidate in candidates:
        cumulative += candidate.score
        if cumulative >= threshold:
            return candidate
    return random.choice(candidates)

