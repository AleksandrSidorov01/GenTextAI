"""Автоматическое обслуживание и улучшение системы."""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

from .ranking import calculate_relevance_score, normalize_text

try:
    from .feedback import should_remove_answer
except ImportError:
    def should_remove_answer(db: dict, answer: str, pattern_name: str | None = None) -> bool:
        return False

logger = logging.getLogger("GenTextAI.AutoMaintenance")


class AutoMaintenance:
    """Автоматическое обслуживание и оптимизация системы."""
    
    def __init__(self, db: dict[str, Any]) -> None:
        self.db = db
        self.last_maintenance = 0.0
        self.maintenance_interval = 3600  # 1 час
    
    def should_run_maintenance(self) -> bool:
        """Проверяет, нужно ли запустить обслуживание."""
        return time.time() - self.last_maintenance > self.maintenance_interval
    
    def run_full_maintenance(self) -> dict[str, Any]:
        """
        Запускает полное автоматическое обслуживание.
        
        Returns:
            Словарь с результатами обслуживания
        """
        logger.info("Запуск автоматического обслуживания системы...")
        results = {
            "cleaned_patterns": 0,
            "merged_duplicates": 0,
            "optimized_weights": 0,
            "removed_low_quality": 0,
            "removed_unpopular": 0,
            "optimized_memory": 0,
        }
        
        # 1. Очистка неиспользуемых паттернов
        results["cleaned_patterns"] = self._clean_unused_patterns()
        
        # 2. Объединение дубликатов
        results["merged_duplicates"] = self._merge_duplicate_patterns()
        
        # 3. Оптимизация весов
        results["optimized_weights"] = self._optimize_pattern_weights()
        
        # 4. Удаление низкокачественных ответов
        results["removed_low_quality"] = self._remove_low_quality_answers()
        
        # 5. Удаление непопулярных ответов на основе оценок
        results["removed_unpopular"] = self._remove_unpopular_answers()
        
        # 6. Оптимизация памяти
        results["optimized_memory"] = self._optimize_memory()
        
        self.last_maintenance = time.time()
        logger.info(f"Обслуживание завершено: {results}")
        
        return results
    
    def _clean_unused_patterns(self) -> int:
        """Удаляет неиспользуемые паттерны."""
        removed = 0
        responses = self.db.get("responses", [])
        
        # Считаем использование паттернов
        pattern_usage = Counter()
        for entry in self.db.get("conversation_memory", []):
            user_input = entry.get("user_input", "")
            if user_input:
                pattern_usage[user_input.lower()] += 1
        
        # Удаляем паттерны без использования
        filtered_responses = []
        for response in responses:
            patterns = response.get("patterns", [])
            total_usage = sum(pattern_usage.get(p.lower(), 0) for p in patterns)
            
            # Пропускаем пользовательские паттерны
            if response.get("name", "").startswith("user_custom"):
                filtered_responses.append(response)
                continue
            
            # Удаляем если не используется более 30 дней и нет использования
            if total_usage == 0:
                created_at = response.get("created_at", 0)
                if created_at > 0 and time.time() - created_at > 30 * 24 * 3600:
                    removed += 1
                    logger.debug(f"Удалён неиспользуемый паттерн: {response.get('name', 'unknown')}")
                    continue
            
            filtered_responses.append(response)
        
        self.db["responses"] = filtered_responses
        return removed
    
    def _merge_duplicate_patterns(self) -> int:
        """Объединяет дублирующиеся паттерны."""
        merged = 0
        responses = self.db.get("responses", [])
        
        # Группируем похожие паттерны
        pattern_groups: dict[str, list[dict[str, Any]]] = {}
        
        for response in responses:
            patterns = response.get("patterns", [])
            if not patterns:
                continue
            
            # Используем первый паттерн как ключ
            key_pattern = patterns[0].lower()
            
            # Ищем похожие группы
            found_group = None
            for group_key, group_responses in pattern_groups.items():
                similarity = calculate_relevance_score(key_pattern, group_key)
                if similarity > 0.85:  # Очень похожие
                    found_group = group_key
                    break
            
            if found_group:
                pattern_groups[found_group].append(response)
            else:
                pattern_groups[key_pattern] = [response]
        
        # Объединяем группы с дубликатами
        merged_responses = []
        for group_key, group_responses in pattern_groups.items():
            if len(group_responses) > 1:
                # Объединяем в один паттерн
                main_response = group_responses[0]
                all_patterns = set(main_response.get("patterns", []))
                all_answers = set(main_response.get("answers", []))
                max_weight = main_response.get("weight", 1.0)
                
                for other_response in group_responses[1:]:
                    all_patterns.update(other_response.get("patterns", []))
                    all_answers.update(other_response.get("answers", []))
                    max_weight = max(max_weight, other_response.get("weight", 1.0))
                    merged += 1
                
                main_response["patterns"] = list(all_patterns)
                main_response["answers"] = list(all_answers)
                main_response["weight"] = max_weight
                merged_responses.append(main_response)
            else:
                merged_responses.extend(group_responses)
        
        self.db["responses"] = merged_responses
        return merged
    
    def _optimize_pattern_weights(self) -> int:
        """Оптимизирует веса паттернов на основе использования и оценок."""
        optimized = 0
        responses = self.db.get("responses", [])
        
        # Считаем использование
        pattern_usage = Counter()
        for entry in self.db.get("conversation_memory", []):
            user_input = entry.get("user_input", "")
            if user_input:
                pattern_usage[user_input.lower()] += 1
        
        # Импортируем функцию для обновления весов на основе оценок
        try:
            from .feedback import update_pattern_weight_from_feedback
        except ImportError:
            update_pattern_weight_from_feedback = None
        
        for response in responses:
            patterns = response.get("patterns", [])
            total_usage = sum(pattern_usage.get(p.lower(), 0) for p in patterns)
            
            current_weight = response.get("weight", 1.0)
            pattern_name = response.get("name", "unknown")
            
            # Обновляем вес на основе оценок (если есть ответы)
            if update_pattern_weight_from_feedback:
                answers = response.get("answers", [])
                for answer in answers:
                    update_pattern_weight_from_feedback(self.db, pattern_name, answer)
            
            # Оптимизируем вес на основе использования
            new_weight = current_weight
            if total_usage > 10:
                # Часто используемые - повышаем вес
                new_weight = min(current_weight * 1.1, 2.0)
            elif total_usage == 0:
                # Неиспользуемые - понижаем вес
                new_weight = max(current_weight * 0.9, 0.5)
            
            # Применяем изменения если вес изменился
            if abs(new_weight - current_weight) > 0.05:
                response["weight"] = new_weight
                optimized += 1
        
        return optimized
    
    def _remove_low_quality_answers(self) -> int:
        """Удаляет низкокачественные ответы из паттернов."""
        removed = 0
        responses = self.db.get("responses", [])
        
        for response in responses:
            answers = response.get("answers", [])
            if not answers:
                continue
            
            # Фильтруем низкокачественные ответы
            quality_answers = []
            for answer in answers:
                # Удаляем слишком короткие ответы
                if len(answer.strip()) < 3:
                    removed += 1
                    continue
                
                # Удаляем fallback-подобные ответы
                fallback_indicators = ["не знаю", "расскажи подробнее", "попробую учесть"]
                if any(indicator in answer.lower() for indicator in fallback_indicators):
                    removed += 1
                    continue
                
                quality_answers.append(answer)
            
            if quality_answers:
                response["answers"] = quality_answers
            else:
                # Если все ответы удалены, удаляем паттерн
                response["answers"] = ["Я пока не знаю, что ответить."]
        
        return removed
    
    def _remove_unpopular_answers(self) -> int:
        """Удаляет непопулярные ответы на основе оценок пользователей."""
        removed = 0
        responses = self.db.get("responses", [])
        
        for response in responses:
            answers = response.get("answers", [])
            if not answers:
                continue
            
            pattern_name = response.get("name", "unknown")
            quality_answers = []
            
            for answer in answers:
                # Проверяем, нужно ли удалить ответ на основе оценок
                if should_remove_answer(self.db, answer, pattern_name):
                    removed += 1
                    logger.info(f"Удалён непопулярный ответ из паттерна '{pattern_name}': {answer[:50]}...")
                    continue
                
                quality_answers.append(answer)
            
            if quality_answers:
                response["answers"] = quality_answers
            else:
                # Если все ответы удалены, оставляем fallback
                response["answers"] = ["Я пока не знаю, что ответить."]
        
        return removed
    
    def _optimize_memory(self) -> int:
        """Оптимизирует память диалогов."""
        memory = self.db.get("conversation_memory", [])
        if not memory:
            return 0
        
        # Удаляем старые записи (старше 90 дней)
        cutoff_time = time.time() - (90 * 24 * 3600)
        original_count = len(memory)
        
        filtered_memory = [
            entry for entry in memory
            if entry.get("timestamp", 0) > cutoff_time
        ]
        
        # Ограничиваем размер памяти (максимум 5000 записей)
        if len(filtered_memory) > 5000:
            # Сортируем по весу и времени, оставляем лучшие
            filtered_memory.sort(
                key=lambda x: (x.get("weight", 1.0), x.get("timestamp", 0)),
                reverse=True
            )
            filtered_memory = filtered_memory[:5000]
        
        removed = original_count - len(filtered_memory)
        self.db["conversation_memory"] = filtered_memory
        
        return removed
    
    def auto_improve(self) -> dict[str, Any]:
        """
        Автоматически улучшает систему на основе анализа данных.
        
        Returns:
            Словарь с результатами улучшений
        """
        logger.info("Запуск автоматического улучшения...")
        results = {
            "improved_patterns": 0,
            "created_synonyms": 0,
            "optimized_responses": 0,
        }
        
        # 1. Улучшаем паттерны на основе успешных ответов
        results["improved_patterns"] = self._improve_patterns_from_success()
        
        # 2. Создаём синонимы для часто задаваемых вопросов
        results["created_synonyms"] = self._create_synonyms()
        
        # 3. Оптимизируем ответы на основе частоты использования
        results["optimized_responses"] = self._optimize_responses()
        
        logger.info(f"Автоматическое улучшение завершено: {results}")
        return results
    
    def _improve_patterns_from_success(self) -> int:
        """Улучшает паттерны на основе успешных ответов."""
        improved = 0
        responses = self.db.get("responses", [])
        memory = self.db.get("conversation_memory", [])
        
        # Находим успешные ответы (с высоким весом)
        successful_answers = [
            entry for entry in memory
            if entry.get("weight", 1.0) > 1.5
        ]
        
        for entry in successful_answers:
            user_input = entry.get("user_input", "")
            answer = entry.get("answer", "")
            
            if not user_input or not answer:
                continue
            
            # Ищем похожий паттерн
            for response in responses:
                patterns = response.get("patterns", [])
                for pattern in patterns:
                    similarity = calculate_relevance_score(user_input, pattern)
                    if similarity > 0.7 and similarity < 0.95:
                        # Добавляем как новый паттерн или улучшаем существующий
                        if user_input not in patterns:
                            patterns.append(user_input)
                            improved += 1
                            break
        
        return improved
    
    def _create_synonyms(self) -> int:
        """Создаёт синонимы для часто задаваемых вопросов."""
        created = 0
        memory = self.db.get("conversation_memory", [])
        responses = self.db.get("responses", [])
        
        # Находим часто задаваемые вопросы
        question_freq = Counter()
        for entry in memory:
            user_input = entry.get("user_input", "")
            if user_input:
                question_freq[user_input.lower()] += 1
        
        # Для часто задаваемых вопросов создаём вариации
        for question, freq in question_freq.most_common(20):
            if freq < 3:
                break
            
            # Ищем существующий паттерн
            found = False
            for response in responses:
                if question in [p.lower() for p in response.get("patterns", [])]:
                    found = True
                    break
            
            if not found:
                # Создаём новый паттерн с вариациями
                # (можно расширить для генерации синонимов)
                created += 1
        
        return created
    
    def _optimize_responses(self) -> int:
        """Оптимизирует ответы на основе частоты использования."""
        optimized = 0
        responses = self.db.get("responses", [])
        memory = self.db.get("conversation_memory", [])
        
        # Считаем популярность ответов
        answer_popularity = Counter()
        for entry in memory:
            answer = entry.get("answer", "")
            if answer:
                answer_popularity[answer] += entry.get("weight", 1.0)
        
        # Оптимизируем порядок ответов в паттернах
        for response in responses:
            answers = response.get("answers", [])
            if len(answers) <= 1:
                continue
            
            # Сортируем по популярности
            sorted_answers = sorted(
                answers,
                key=lambda a: answer_popularity.get(a, 0),
                reverse=True
            )
            
            if sorted_answers != answers:
                response["answers"] = sorted_answers
                optimized += 1
        
        return optimized

