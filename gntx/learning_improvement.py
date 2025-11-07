"""Улучшение обучения: активное обучение, вариации вопросов, обучение на контексте."""

from __future__ import annotations

import logging
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .ranking import normalize_text, cosine_similarity

logger = logging.getLogger("GenTextAI.LearningImprovement")


@dataclass
class LearningSuggestion:
    """Предложение для улучшения обучения."""
    question: str
    current_answer: str
    confidence: float
    reason: str  # Причина предложения
    priority: float  # Приоритет (0.0-1.0)
    context: str | None = None  # Контекст диалога


@dataclass
class QuestionVariation:
    """Вариация вопроса."""
    original_question: str
    variation: str
    similarity: float  # Схожесть с оригиналом
    source: str  # Источник вариации


class LearningImprovement:
    """Улучшение обучения системы."""
    
    def __init__(self, db: dict[str, Any]) -> None:
        """
        Инициализирует систему улучшения обучения.
        
        Args:
            db: База данных
        """
        self.db = db
        self.low_confidence_threshold = 0.4  # Порог низкой уверенности
        self.min_usage_for_priority = 3  # Минимальное использование для приоритета
    
    def find_learning_opportunities(
        self,
        max_suggestions: int = 10,
        min_confidence: float | None = None,
    ) -> list[LearningSuggestion]:
        """
        Находит возможности для улучшения обучения.
        
        Args:
            max_suggestions: Максимальное количество предложений
            min_confidence: Минимальная уверенность для предложения (по умолчанию low_confidence_threshold)
        
        Returns:
            Список предложений для улучшения
        """
        min_confidence = min_confidence or self.low_confidence_threshold
        suggestions: list[LearningSuggestion] = []
        
        # 1. Ищем ответы с низкой уверенностью в памяти диалогов
        memory_entries = self.db.get("conversation_memory", [])
        for entry in memory_entries:
            user_input = entry.get("user_input", "")
            answer = entry.get("answer", "")
            weight = entry.get("weight", 1.0)
            
            if not user_input or not answer:
                continue
            
            # Проверяем, есть ли паттерн для этого вопроса
            has_pattern = self._has_pattern_for_question(user_input)
            
            # Если нет паттерна или вес низкий - предлагаем улучшить
            if not has_pattern or weight < 1.0:
                confidence = min(weight / 2.0, 0.5)  # Примерная уверенность
                if confidence < min_confidence:
                    priority = self._calculate_priority(user_input, answer, weight)
                    suggestions.append(LearningSuggestion(
                        question=user_input,
                        current_answer=answer,
                        confidence=confidence,
                        reason="Нет паттерна или низкий вес",
                        priority=priority,
                    ))
        
        # 2. Ищем популярные вопросы без хороших ответов
        popular_questions = self._find_popular_questions()
        for question, usage_count in popular_questions:
            if usage_count >= self.min_usage_for_priority:
                # Проверяем качество ответа
                best_answer = self._get_best_answer_for_question(question)
                if best_answer:
                    # Оцениваем качество ответа
                    quality = self._evaluate_answer_quality(best_answer, question)
                    if quality < 0.6:  # Низкое качество
                        suggestions.append(LearningSuggestion(
                            question=question,
                            current_answer=best_answer,
                            confidence=quality,
                            reason=f"Популярный вопрос ({usage_count} использований) с низким качеством ответа",
                            priority=min(usage_count / 20.0, 1.0),  # Приоритет на основе популярности
                        ))
        
        # 3. Ищем fallback ответы (когда система не знала, что ответить)
        fallback_patterns = [
            "Я пока не знаю",
            "Интересно! Записал",
            "Спасибо за сообщение",
            "Расскажи подробнее",
        ]
        
        for entry in memory_entries:
            answer = entry.get("answer", "")
            if any(pattern in answer for pattern in fallback_patterns):
                user_input = entry.get("user_input", "")
                if user_input:
                    suggestions.append(LearningSuggestion(
                        question=user_input,
                        current_answer=answer,
                        confidence=0.1,
                        reason="Fallback ответ - система не знала, что ответить",
                        priority=0.7,
                    ))
        
        # Сортируем по приоритету
        suggestions.sort(key=lambda x: x.priority, reverse=True)
        
        return suggestions[:max_suggestions]
    
    def create_question_variations(
        self,
        question: str,
        max_variations: int = 5,
    ) -> list[QuestionVariation]:
        """
        Создает вариации вопроса из успешных ответов.
        
        Args:
            question: Оригинальный вопрос
            max_variations: Максимальное количество вариаций
        
        Returns:
            Список вариаций вопроса
        """
        variations: list[QuestionVariation] = []
        
        # 1. Синонимы и перефразирование
        synonym_variations = self._create_synonym_variations(question)
        for var in synonym_variations:
            similarity = self._calculate_similarity(question, var)
            variations.append(QuestionVariation(
                original_question=question,
                variation=var,
                similarity=similarity,
                source="synonym",
            ))
        
        # 2. Изменение порядка слов
        word_order_variations = self._create_word_order_variations(question)
        for var in word_order_variations:
            similarity = self._calculate_similarity(question, var)
            if similarity > 0.7:  # Только похожие вариации
                variations.append(QuestionVariation(
                    original_question=question,
                    variation=var,
                    similarity=similarity,
                    source="word_order",
                ))
        
        # 3. Добавление/удаление слов
        word_modification_variations = self._create_word_modification_variations(question)
        for var in word_modification_variations:
            similarity = self._calculate_similarity(question, var)
            if similarity > 0.6:
                variations.append(QuestionVariation(
                    original_question=question,
                    variation=var,
                    similarity=similarity,
                    source="word_modification",
                ))
        
        # 4. Изменение формы вопроса
        form_variations = self._create_form_variations(question)
        for var in form_variations:
            similarity = self._calculate_similarity(question, var)
            if similarity > 0.7:
                variations.append(QuestionVariation(
                    original_question=question,
                    variation=var,
                    similarity=similarity,
                    source="form",
                ))
        
        # Сортируем по схожести
        variations.sort(key=lambda x: x.similarity, reverse=True)
        
        return variations[:max_variations]
    
    def learn_from_context(
        self,
        question: str,
        answer: str,
        context: str,
        success: bool = True,
    ) -> None:
        """
        Обучает систему на основе контекста диалога.
        
        Args:
            question: Вопрос пользователя
            answer: Ответ системы
            context: Контекст диалога (предыдущие сообщения)
            success: Успешен ли ответ (на основе фидбека)
        """
        if not context:
            return
        
        # Извлекаем ключевые слова из контекста
        context_keywords = self._extract_keywords(context)
        question_keywords = self._extract_keywords(question)
        
        # Объединяем ключевые слова
        all_keywords = list(set(context_keywords + question_keywords))
        
        # Создаем расширенный паттерн с учетом контекста
        if all_keywords:
            # Создаем вариации вопроса с учетом контекста
            context_enhanced_question = f"{' '.join(all_keywords[:5])} {question}"
            
            # Сохраняем в память с повышенным весом, если успешен
            weight = 1.5 if success else 1.0
            
            # Ищем существующий паттерн
            pattern_found = False
            for response in self.db.get("responses", []):
                patterns = response.get("patterns", [])
                if any(self._calculate_similarity(context_enhanced_question, p) > 0.8 for p in patterns):
                    # Обновляем существующий паттерн
                    if context_enhanced_question not in patterns:
                        patterns.append(context_enhanced_question)
                        response["patterns"] = patterns
                    response["weight"] = max(response.get("weight", 1.0), weight)
                    pattern_found = True
                    break
            
            # Создаем новый паттерн, если не найден
            if not pattern_found:
                self.db.setdefault("responses", []).append({
                    "name": f"context_learned_{int(time.time())}",
                    "patterns": [context_enhanced_question, question],
                    "answers": [answer],
                    "weight": weight,
                    "created_at": time.time(),
                })
            
            logger.debug(f"Обучение на основе контекста: {len(all_keywords)} ключевых слов, вес: {weight}")
    
    def prioritize_learning(
        self,
        question: str,
        usage_count: int,
        feedback_score: float,
    ) -> float:
        """
        Вычисляет приоритет обучения для вопроса.
        
        Args:
            question: Вопрос
            usage_count: Количество использований
            feedback_score: Оценка фидбека (положительный/отрицательный)
        
        Returns:
            Приоритет обучения (0.0-1.0)
        """
        priority = 0.0
        
        # 1. Популярность (количество использований)
        usage_priority = min(usage_count / 10.0, 1.0) * 0.4
        priority += usage_priority
        
        # 2. Фидбек
        if feedback_score > 0:
            feedback_priority = min(feedback_score / 10.0, 1.0) * 0.3
            priority += feedback_priority
        elif feedback_score < 0:
            # Отрицательный фидбек - высокий приоритет для улучшения
            priority += 0.5
        
        # 3. Текущее качество ответа
        best_answer = self._get_best_answer_for_question(question)
        if best_answer:
            quality = self._evaluate_answer_quality(best_answer, question)
            if quality < 0.5:
                priority += 0.3
        
        return min(priority, 1.0)
    
    def auto_create_variations_from_successful_answers(self) -> int:
        """
        Автоматически создает вариации вопросов из успешных ответов.
        
        Returns:
            Количество созданных вариаций
        """
        created_count = 0
        
        # Ищем успешные ответы (с высоким весом и положительным фидбеком)
        for response in self.db.get("responses", []):
            patterns = response.get("patterns", [])
            weight = response.get("weight", 1.0)
            
            # Если паттерн успешен (высокий вес)
            if weight >= 1.5 and patterns:
                original_question = patterns[0]
                
                # Создаем вариации
                variations = self.create_question_variations(original_question, max_variations=3)
                
                # Добавляем вариации к паттернам, если их еще нет
                for var in variations:
                    if var.variation not in patterns:
                        patterns.append(var.variation)
                        created_count += 1
                        logger.debug(f"Создана вариация: '{var.variation}' для '{original_question}'")
                
                response["patterns"] = patterns
        
        if created_count > 0:
            logger.info(f"Автоматически создано {created_count} вариаций вопросов из успешных ответов")
        
        return created_count
    
    # Вспомогательные методы
    
    def _has_pattern_for_question(self, question: str) -> bool:
        """Проверяет, есть ли паттерн для вопроса."""
        question_tokens = Counter(normalize_text(question))
        
        for response in self.db.get("responses", []):
            patterns = response.get("patterns", [])
            for pattern in patterns:
                pattern_tokens = Counter(normalize_text(pattern))
                similarity = cosine_similarity(question_tokens, pattern_tokens)
                if similarity > 0.7:
                    return True
        
        return False
    
    def _calculate_priority(self, question: str, answer: str, weight: float) -> float:
        """Вычисляет приоритет для предложения."""
        priority = 0.0
        
        # Низкий вес - высокий приоритет
        if weight < 1.0:
            priority += 0.4
        
        # Длина вопроса (короткие вопросы важнее)
        if len(question) < 50:
            priority += 0.2
        
        # Качество ответа
        quality = self._evaluate_answer_quality(answer, question)
        if quality < 0.5:
            priority += 0.4
        
        return min(priority, 1.0)
    
    def _find_popular_questions(self, min_usage: int = 2) -> list[tuple[str, int]]:
        """Находит популярные вопросы."""
        question_usage: dict[str, int] = {}
        
        # Подсчитываем использование вопросов
        memory_entries = self.db.get("conversation_memory", [])
        for entry in memory_entries:
            question = entry.get("user_input", "")
            if question:
                question_usage[question] = question_usage.get(question, 0) + 1
        
        # Сортируем по популярности
        popular = [(q, count) for q, count in question_usage.items() if count >= min_usage]
        popular.sort(key=lambda x: x[1], reverse=True)
        
        return popular[:20]  # Топ-20
    
    def _get_best_answer_for_question(self, question: str) -> str | None:
        """Получает лучший ответ для вопроса."""
        question_tokens = Counter(normalize_text(question))
        best_answer = None
        best_score = 0.0
        
        for response in self.db.get("responses", []):
            patterns = response.get("patterns", [])
            answers = response.get("answers", [])
            weight = response.get("weight", 1.0)
            
            for pattern in patterns:
                pattern_tokens = Counter(normalize_text(pattern))
                similarity = cosine_similarity(question_tokens, pattern_tokens)
                score = similarity * weight
                
                if score > best_score and answers:
                    best_score = score
                    best_answer = answers[0]
        
        return best_answer
    
    def _evaluate_answer_quality(self, answer: str, question: str) -> float:
        """Оценивает качество ответа."""
        quality = 0.5  # Базовая оценка
        
        # Длина ответа (оптимальная 50-300 символов)
        length = len(answer)
        if 50 <= length <= 300:
            quality += 0.2
        elif length < 20:
            quality -= 0.3
        
        # Наличие ключевых слов из вопроса
        question_tokens = set(normalize_text(question, remove_stopwords=True))
        answer_tokens = set(normalize_text(answer, remove_stopwords=True))
        overlap = len(question_tokens & answer_tokens) / max(len(question_tokens), 1)
        quality += overlap * 0.3
        
        return min(quality, 1.0)
    
    def _create_synonym_variations(self, question: str) -> list[str]:
        """Создает вариации с синонимами."""
        variations = []
        
        # Простые замены синонимов
        synonyms = {
            "что": ["какой", "какая", "какое"],
            "как": ["каким образом", "каким способом"],
            "почему": ["из-за чего", "по какой причине"],
            "где": ["в каком месте", "в какой области"],
            "когда": ["в какое время", "в какой момент"],
        }
        
        question_lower = question.lower()
        for word, syns in synonyms.items():
            if word in question_lower:
                for syn in syns:
                    variation = question_lower.replace(word, syn)
                    if variation != question_lower:
                        variations.append(variation)
        
        return variations[:3]
    
    def _create_word_order_variations(self, question: str) -> list[str]:
        """Создает вариации с изменением порядка слов."""
        tokens = normalize_text(question)
        if len(tokens) < 3:
            return []
        
        variations = []
        
        # Перемещаем первое слово в конец
        if len(tokens) > 2:
            new_tokens = tokens[1:] + [tokens[0]]
            variations.append(" ".join(new_tokens))
        
        # Перемещаем последнее слово в начало
        if len(tokens) > 2:
            new_tokens = [tokens[-1]] + tokens[:-1]
            variations.append(" ".join(new_tokens))
        
        return variations
    
    def _create_word_modification_variations(self, question: str) -> list[str]:
        """Создает вариации с добавлением/удалением слов."""
        tokens = normalize_text(question)
        variations = []
        
        # Удаляем стоп-слова
        stopwords = {"это", "то", "как", "что", "для", "при"}
        filtered = [t for t in tokens if t not in stopwords]
        if len(filtered) < len(tokens) and len(filtered) > 2:
            variations.append(" ".join(filtered))
        
        # Добавляем "можешь" в начало
        if "можешь" not in question.lower():
            variations.append(f"можешь {question}")
        
        return variations[:2]
    
    def _create_form_variations(self, question: str) -> list[str]:
        """Создает вариации с изменением формы вопроса."""
        variations = []
        
        # Добавляем "расскажи" в начало
        if not question.lower().startswith(("расскажи", "объясни", "опиши")):
            variations.append(f"расскажи {question}")
        
        # Заменяем "что" на "расскажи про"
        if "что" in question.lower():
            variation = question.lower().replace("что", "расскажи про")
            if variation != question.lower():
                variations.append(variation)
        
        return variations[:2]
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Вычисляет схожесть между двумя текстами."""
        tokens1 = Counter(normalize_text(text1))
        tokens2 = Counter(normalize_text(text2))
        return cosine_similarity(tokens1, tokens2)
    
    def _extract_keywords(self, text: str, max_keywords: int = 10) -> list[str]:
        """Извлекает ключевые слова из текста."""
        tokens = normalize_text(text, remove_stopwords=True)
        
        # Фильтруем слишком короткие слова
        keywords = [t for t in tokens if len(t) > 3]
        
        # Подсчитываем частоту
        word_freq = Counter(keywords)
        
        # Возвращаем наиболее частые
        return [word for word, _ in word_freq.most_common(max_keywords)]


def create_learning_improvement(db: dict[str, Any]) -> LearningImprovement:
    """
    Создает экземпляр LearningImprovement.
    
    Args:
        db: База данных
    
    Returns:
        Экземпляр LearningImprovement
    """
    return LearningImprovement(db)

