"""Функции для активного обучения и улучшения качества ответов."""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

from .ranking import cosine_similarity, normalize_text

logger = logging.getLogger("GenTextAI.Learning")


def find_questions_for_improvement(
    db: dict[str, Any],
    min_frequency: int = 3,
    low_confidence_threshold: float = 0.4,
    max_suggestions: int = 10,
) -> list[dict[str, Any]]:
    """
    Находит вопросы, которые требуют улучшения.
    
    Args:
        db: База данных
        min_frequency: Минимальная частота вопроса для предложения
        low_confidence_threshold: Порог низкой уверенности
        max_suggestions: Максимальное количество предложений
    
    Returns:
        Список вопросов для улучшения с метаданными
    """
    suggestions = []
    
    # 1. Находим вопросы с низкой уверенностью (fallback ответы)
    memory_entries = db.get("conversation_memory", [])
    fallback_count = Counter()
    
    for entry in memory_entries:
        source = entry.get("source", "")
        if source == "fallback":
            user_input = entry.get("user_input", "")
            if user_input:
                fallback_count[user_input] += 1
    
    # Добавляем часто задаваемые вопросы с fallback ответами
    for question, count in fallback_count.most_common(max_suggestions):
        if count >= min_frequency:
            suggestions.append({
                "question": question,
                "reason": f"Часто получает fallback ответ ({count} раз)",
                "priority": "high",
                "count": count,
            })
    
    # 2. Находим вопросы без паттернов (только в памяти)
    pattern_questions = set()
    for response in db.get("responses", []):
        for pattern in response.get("patterns", []):
            pattern_questions.add(pattern.lower())
    
    memory_questions = Counter()
    for entry in memory_entries:
        user_input = entry.get("user_input", "")
        if user_input and user_input.lower() not in pattern_questions:
            memory_questions[user_input] += 1
    
    # Добавляем часто задаваемые вопросы без паттернов
    for question, count in memory_questions.most_common(max_suggestions):
        if count >= min_frequency:
            suggestions.append({
                "question": question,
                "reason": f"Часто задаётся, но нет паттерна ({count} раз)",
                "priority": "medium",
                "count": count,
            })
    
    # 3. Находим похожие вопросы, которые можно объединить
    # (это помогает уменьшить дублирование)
    similar_groups = _find_similar_question_groups(memory_entries, similarity_threshold=0.75)
    for group in similar_groups[:max_suggestions]:
        if len(group) >= 2:
            main_question = max(group, key=lambda q: memory_questions.get(q, 0))
            suggestions.append({
                "question": main_question,
                "reason": f"Похожие варианты вопроса ({len(group)} вариантов)",
                "priority": "low",
                "similar_questions": [q for q in group if q != main_question],
            })
    
    # Сортируем по приоритету и частоте
    suggestions.sort(key=lambda x: (
        {"high": 0, "medium": 1, "low": 2}.get(x.get("priority", "low"), 2),
        -x.get("count", 0),
    ))
    
    return suggestions[:max_suggestions]


def _find_similar_question_groups(
    memory_entries: list[dict[str, Any]],
    similarity_threshold: float = 0.75,
) -> list[list[str]]:
    """Находит группы похожих вопросов."""
    groups: list[list[str]] = []
    processed = set()
    
    for entry1 in memory_entries:
        question1 = entry1.get("user_input", "")
        if not question1 or question1.lower() in processed:
            continue
        
        tokens1 = Counter(normalize_text(question1))
        group = [question1]
        processed.add(question1.lower())
        
        for entry2 in memory_entries:
            question2 = entry2.get("user_input", "")
            if not question2 or question2.lower() in processed:
                continue
            
            tokens2 = Counter(normalize_text(question2))
            similarity = cosine_similarity(tokens1, tokens2)
            
            if similarity >= similarity_threshold:
                group.append(question2)
                processed.add(question2.lower())
        
        if len(group) > 1:
            groups.append(group)
    
    return groups


def cleanup_old_patterns(
    db: dict[str, Any],
    days_old: int = 90,
    min_usage_count: int = 0,
) -> int:
    """
    Удаляет устаревшие и неиспользуемые паттерны.
    
    Args:
        db: База данных
        days_old: Возраст паттерна в днях для удаления
        min_usage_count: Минимальное количество использований
    
    Returns:
        Количество удалённых паттернов
    """
    current_time = time.time()
    cutoff_time = current_time - (days_old * 24 * 60 * 60)
    
    removed_count = 0
    responses = db.get("responses", [])
    
    # Считаем использование паттернов
    pattern_usage = Counter()
    for entry in db.get("conversation_memory", []):
        user_input = entry.get("user_input", "")
        if user_input:
            pattern_usage[user_input.lower()] += 1
    
    # Удаляем устаревшие паттерны
    filtered_responses = []
    for response in responses:
        # Пропускаем пользовательские паттерны
        if response.get("name", "").startswith("user_custom") or response.get("name", "").startswith("propagated"):
            filtered_responses.append(response)
            continue
        
        # Проверяем использование
        patterns = response.get("patterns", [])
        total_usage = sum(pattern_usage.get(p.lower(), 0) for p in patterns)
        
        if total_usage < min_usage_count:
            removed_count += 1
            logger.debug(f"Удалён неиспользуемый паттерн: {response.get('name', 'unknown')}")
            continue
        
        # Проверяем возраст (если есть timestamp)
        created_at = response.get("created_at", 0)
        if created_at > 0 and created_at < cutoff_time:
            removed_count += 1
            logger.debug(f"Удалён устаревший паттерн: {response.get('name', 'unknown')}")
            continue
        
        filtered_responses.append(response)
    
    db["responses"] = filtered_responses
    logger.info(f"Очистка паттернов: удалено {removed_count} устаревших/неиспользуемых паттернов")
    
    return removed_count


def get_quality_metrics(db: dict[str, Any]) -> dict[str, Any]:
    """
    Вычисляет метрики качества базы знаний.
    
    Returns:
        Словарь с метриками качества
    """
    responses = db.get("responses", [])
    memory_entries = db.get("conversation_memory", [])
    
    # Считаем fallback ответы
    fallback_count = sum(1 for entry in memory_entries if entry.get("source") == "fallback")
    total_memory = len(memory_entries)
    fallback_rate = fallback_count / total_memory if total_memory > 0 else 0.0
    
    # Считаем паттерны
    total_patterns = sum(len(r.get("patterns", [])) for r in responses)
    total_answers = sum(len(r.get("answers", [])) for r in responses)
    
    # Средний вес паттернов
    avg_weight = sum(r.get("weight", 1.0) for r in responses) / len(responses) if responses else 0.0
    
    return {
        "total_patterns": total_patterns,
        "total_responses": len(responses),
        "total_memory_entries": total_memory,
        "fallback_rate": fallback_rate,
        "avg_pattern_weight": avg_weight,
        "total_answers": total_answers,
        "answers_per_pattern": total_answers / total_patterns if total_patterns > 0 else 0.0,
    }

