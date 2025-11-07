"""Система оценки и фидбека ответов."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

logger = logging.getLogger("GenTextAI.Feedback")


def get_answer_feedback(db: dict, answer: str, pattern_name: str | None = None) -> dict[str, int]:
    """
    Получает статистику оценок для ответа.
    
    Args:
        db: База данных
        answer: Текст ответа
        pattern_name: Имя паттерна (опционально)
    
    Returns:
        Словарь с likes и dislikes
    """
    feedback_db = db.get("answer_feedback", {})
    
    # Ищем по тексту ответа
    answer_key = answer.lower().strip()
    feedback = feedback_db.get(answer_key, {"likes": 0, "dislikes": 0})
    
    # Если указан паттерн, проверяем и его
    if pattern_name:
        pattern_feedback = feedback_db.get(f"pattern:{pattern_name}", {})
        feedback["likes"] += pattern_feedback.get("likes", 0)
        feedback["dislikes"] += pattern_feedback.get("dislikes", 0)
    
    return feedback


def add_feedback(
    db: dict,
    answer: str,
    pattern_name: str | None,
    user_id: str | None,
    liked: bool,
) -> dict[str, int]:
    """
    Добавляет оценку к ответу.
    
    Args:
        db: База данных
        answer: Текст ответа
        pattern_name: Имя паттерна (опционально)
        user_id: ID пользователя (опционально)
        liked: True для лайка, False для дизлайка
    
    Returns:
        Обновленная статистика оценок
    """
    feedback_db = db.setdefault("answer_feedback", {})
    
    # Ключ по тексту ответа
    answer_key = answer.lower().strip()
    
    # Инициализируем, если нет
    if answer_key not in feedback_db:
        feedback_db[answer_key] = {"likes": 0, "dislikes": 0, "users": {}}
    
    # Обновляем счетчики
    if liked:
        feedback_db[answer_key]["likes"] += 1
    else:
        feedback_db[answer_key]["dislikes"] += 1
    
    # Сохраняем оценку пользователя
    if user_id:
        users_feedback = feedback_db[answer_key].setdefault("users", {})
        users_feedback[user_id] = {"liked": liked, "count": users_feedback.get(user_id, {}).get("count", 0) + 1}
    
    # Если указан паттерн, обновляем и его статистику
    if pattern_name:
        pattern_key = f"pattern:{pattern_name}"
        if pattern_key not in feedback_db:
            feedback_db[pattern_key] = {"likes": 0, "dislikes": 0}
        
        if liked:
            feedback_db[pattern_key]["likes"] += 1
        else:
            feedback_db[pattern_key]["dislikes"] += 1
    
    logger.info(f"Добавлена оценка для ответа: {'лайк' if liked else 'дизлайк'}")
    
    return feedback_db[answer_key]


def get_feedback_score(answer: str, pattern_name: str | None, db: dict) -> float:
    """
    Вычисляет бонусный score на основе оценок.
    
    Args:
        answer: Текст ответа
        pattern_name: Имя паттерна
        db: База данных
    
    Returns:
        Множитель score (1.0 = без изменений, >1.0 = бонус, <1.0 = штраф)
    """
    feedback = get_answer_feedback(db, answer, pattern_name)
    likes = feedback.get("likes", 0)
    dislikes = feedback.get("dislikes", 0)
    
    if likes == 0 and dislikes == 0:
        return 1.0  # Нет оценок - без изменений
    
    total = likes + dislikes
    if total == 0:
        return 1.0
    
    # Вычисляем рейтинг (0.0 - 1.0)
    rating = likes / total if total > 0 else 0.5
    
    # Применяем бонусы/штрафы
    if rating >= 0.8 and likes >= 5:
        # Высокий рейтинг и много лайков - большой бонус
        return 1.5 + (likes / 10.0)  # До 2.5x для 10+ лайков
    elif rating >= 0.7 and likes >= 3:
        # Хороший рейтинг - средний бонус
        return 1.3
    elif rating >= 0.6:
        # Нормальный рейтинг - небольшой бонус
        return 1.1
    elif rating <= 0.3 and dislikes >= 3:
        # Плохой рейтинг и много дизлайков - штраф
        return 0.3 - (dislikes / 20.0)  # До 0.1x для 10+ дизлайков
    elif rating <= 0.4:
        # Низкий рейтинг - небольшой штраф
        return 0.7
    
    return 1.0


def should_remove_answer(db: dict, answer: str, pattern_name: str | None = None) -> bool:
    """
    Определяет, нужно ли удалить ответ из-за плохих оценок.
    
    Args:
        db: База данных
        answer: Текст ответа
        pattern_name: Имя паттерна
    
    Returns:
        True если ответ нужно удалить
    """
    feedback = get_answer_feedback(db, answer, pattern_name)
    likes = feedback.get("likes", 0)
    dislikes = feedback.get("dislikes", 0)
    
    # Удаляем если:
    # 1. Дизлайков больше чем лайков в 2 раза И дизлайков >= 5
    # 2. Рейтинг < 0.2 и дизлайков >= 10
    if dislikes >= 5 and dislikes > likes * 2:
        return True
    
    total = likes + dislikes
    if total >= 10:
        rating = likes / total if total > 0 else 0.0
        if rating < 0.2:
            return True
    
    return False


def update_pattern_weight_from_feedback(db: dict, pattern_name: str, answer: str) -> None:
    """
    Обновляет вес паттерна на основе оценок ответов.
    
    Args:
        db: База данных
        pattern_name: Имя паттерна
        answer: Текст ответа
    """
    feedback = get_answer_feedback(db, answer, pattern_name)
    likes = feedback.get("likes", 0)
    dislikes = feedback.get("dislikes", 0)
    
    if likes == 0 and dislikes == 0:
        return  # Нет оценок - не меняем
    
    # Находим паттерн
    for response in db.get("responses", []):
        if response.get("name") == pattern_name:
            current_weight = response.get("weight", 1.0)
            
            # Вычисляем изменение веса
            total = likes + dislikes
            rating = likes / total if total > 0 else 0.5
            
            if rating >= 0.7 and likes >= 3:
                # Хорошие оценки - увеличиваем вес
                new_weight = min(current_weight * 1.2, 2.5)
            elif rating <= 0.3 and dislikes >= 3:
                # Плохие оценки - уменьшаем вес
                new_weight = max(current_weight * 0.7, 0.3)
            else:
                return  # Не меняем
            
            response["weight"] = new_weight
            logger.debug(f"Обновлен вес паттерна '{pattern_name}': {current_weight:.2f} -> {new_weight:.2f}")
            break

