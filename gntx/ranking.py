"""Функции для нормализации текста и скоринга."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Iterable

# Стоп-слова для русского языка (часто встречающиеся слова, не несущие смысла)
RUSSIAN_STOPWORDS = {
    "а", "и", "в", "во", "не", "что", "он", "на", "я", "со", "с", "как", "а", "тот", "это",
    "к", "по", "это", "от", "меня", "оно", "все", "так", "его", "ну", "всех", "все", "если",
    "когда", "где", "кто", "за", "из", "до", "при", "про", "для", "какой", "какая", "какое",
    "этот", "эта", "это", "эти", "такой", "такая", "такое", "такие", "мой", "моя", "мое",
    "твой", "твоя", "твое", "наш", "наша", "наше", "ваш", "ваша", "ваше", "их", "её", "его",
    "бы", "был", "была", "было", "были", "будет", "будут", "быть", "есть", "был", "была",
    "могу", "можешь", "может", "можем", "можете", "могут", "хочу", "хочешь", "хочет",
    "хотим", "хотите", "хотят", "нужно", "надо", "должен", "должна", "должно", "должны",
}

TRANSLATOR = str.maketrans("", "", string.punctuation)


def normalize_text(text: str, remove_stopwords: bool = False) -> list[str]:
    """
    Нормализует текст: приводит к нижнему регистру, убирает пунктуацию, токенизирует.
    
    Args:
        text: Исходный текст
        remove_stopwords: Удалять ли стоп-слова (для более точного сравнения)
    """
    # Приводим к нижнему регистру
    cleaned = text.lower()
    
    # Убираем пунктуацию
    cleaned = cleaned.translate(TRANSLATOR)
    
    # Убираем лишние пробелы
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    # Токенизируем
    tokens = [token for token in cleaned.split() if token]
    
    # Удаляем стоп-слова если нужно
    if remove_stopwords:
        tokens = [token for token in tokens if token not in RUSSIAN_STOPWORDS]
    
    return tokens


def is_simple_question(text: str) -> bool:
    """
    Определяет, является ли вопрос простым (коротким, без сложного контекста).
    
    Args:
        text: Текст вопроса
    
    Returns:
        True если вопрос простой
    """
    normalized = normalize_text(text, remove_stopwords=True)
    # Простые вопросы обычно короткие (до 5 значимых слов)
    return len(normalized) <= 5


def cosine_similarity(counter_a: Counter[str], counter_b: Counter[str]) -> float:
    if not counter_a or not counter_b:
        return 0.0

    dot = sum(counter_a[token] * counter_b[token] for token in counter_a.keys() & counter_b.keys())
    if dot == 0:
        return 0.0

    norm_a = math.sqrt(sum(value * value for value in counter_a.values()))
    norm_b = math.sqrt(sum(value * value for value in counter_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def score_pattern(user_tokens: Iterable[str], pattern: str, use_strict: bool = True) -> float:
    """
    Вычисляет схожесть между пользовательским запросом и паттерном.
    
    Args:
        user_tokens: Токены пользовательского запроса
        pattern: Паттерн для сравнения
        use_strict: Использовать строгое сравнение (без стоп-слов)
    
    Returns:
        Оценка схожести от 0.0 до 1.0
    """
    user_set = set(user_tokens)
    
    # Нормализуем паттерн (с удалением стоп-слов для более точного сравнения)
    pattern_tokens = normalize_text(pattern, remove_stopwords=use_strict)
    pattern_set = set(pattern_tokens)
    
    if not pattern_set:
        return 0.0
    
    # Вычисляем пересечение
    overlap = user_set & pattern_set
    
    if not overlap:
        return 0.0
    
    # Базовый score: доля совпадающих токенов
    base_score = len(overlap) / len(pattern_set)
    
    # Бонус за полное совпадение всех значимых слов
    if len(overlap) == len(pattern_set) and len(user_set) >= len(pattern_set):
        base_score = min(base_score * 1.2, 1.0)
    
    # Штраф за слишком много лишних слов в запросе (низкая релевантность)
    if len(user_set) > len(pattern_set) * 2:
        base_score *= 0.8
    
    return min(base_score, 1.0)


def calculate_relevance_score(user_text: str, pattern_text: str) -> float:
    """
    Вычисляет релевантность между запросом и паттерном (комбинированный подход).
    
    Args:
        user_text: Пользовательский запрос
        pattern_text: Текст паттерна
    
    Returns:
        Оценка релевантности от 0.0 до 1.0
    """
    # Нормализуем оба текста без стоп-слов для более точного сравнения
    user_tokens = normalize_text(user_text, remove_stopwords=True)
    pattern_tokens = normalize_text(pattern_text, remove_stopwords=True)
    
    if not user_tokens or not pattern_tokens:
        return 0.0
    
    # 1. Точное совпадение (высокий приоритет)
    if user_text.lower().strip() == pattern_text.lower().strip():
        return 1.0
    
    # 2. Совпадение всех значимых слов
    user_set = set(user_tokens)
    pattern_set = set(pattern_tokens)
    
    if user_set == pattern_set:
        return 0.95
    
    # 3. Косинусная близость
    user_counter = Counter(user_tokens)
    pattern_counter = Counter(pattern_tokens)
    cosine = cosine_similarity(user_counter, pattern_counter)
    
    # 4. Score паттерна
    pattern_score = score_pattern(user_tokens, pattern_text, use_strict=True)
    
    # Комбинируем метрики (взвешенное среднее)
    combined = (cosine * 0.5) + (pattern_score * 0.5)
    
    return min(combined, 1.0)

