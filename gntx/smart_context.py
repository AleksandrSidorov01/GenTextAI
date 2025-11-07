"""Умное управление контекстом диалога."""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Any

from .ranking import normalize_text

logger = logging.getLogger("GenTextAI.SmartContext")


class SmartContextManager:
    """Умное управление контекстом диалога."""
    
    def __init__(self, max_context_size: int = 10, compression_threshold: int = 15) -> None:
        """
        Инициализирует менеджер контекста.
        
        Args:
            max_context_size: Максимальный размер контекста до сжатия
            compression_threshold: Порог для начала сжатия
        """
        self.max_context_size = max_context_size
        self.compression_threshold = compression_threshold
    
    def compress_context(self, messages: list[dict[str, Any]], target_size: int | None = None) -> list[dict[str, Any]]:
        """
        Сжимает контекст, оставляя только важные сообщения.
        
        Args:
            messages: Список сообщений диалога
            target_size: Целевой размер после сжатия (по умолчанию max_context_size)
        
        Returns:
            Сжатый список сообщений
        """
        if len(messages) <= self.max_context_size:
            return messages
        
        target_size = target_size or self.max_context_size
        
        # Приоритизируем сообщения
        prioritized = self._prioritize_messages(messages)
        
        # Берем самые важные
        compressed = prioritized[:target_size]
        
        # Сортируем по времени для сохранения хронологии
        compressed.sort(key=lambda x: x.get("timestamp", 0))
        
        logger.info(f"Контекст сжат: {len(messages)} -> {len(compressed)} сообщений")
        
        return compressed
    
    def _prioritize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Приоритизирует сообщения по важности.
        
        Args:
            messages: Список сообщений
        
        Returns:
            Отсортированный список по важности
        """
        # Вычисляем важность каждого сообщения
        for msg in messages:
            msg["importance"] = self._calculate_importance(msg, messages)
        
        # Сортируем по важности (убывание)
        return sorted(messages, key=lambda x: x.get("importance", 0), reverse=True)
    
    def _calculate_importance(self, message: dict[str, Any], all_messages: list[dict[str, Any]]) -> float:
        """
        Вычисляет важность сообщения.
        
        Args:
            message: Сообщение для оценки
            all_messages: Все сообщения диалога
        
        Returns:
            Оценка важности (0.0-1.0)
        """
        importance = 0.5  # Базовая важность
        
        content = message.get("content", "").lower()
        role = message.get("role", "")
        
        # 1. Последние сообщения важнее
        position = all_messages.index(message) if message in all_messages else 0
        recency_score = 1.0 - (position / max(len(all_messages), 1))
        importance += recency_score * 0.3
        
        # 2. Вопросы важнее утверждений
        if "?" in content or any(word in content for word in ["что", "как", "почему", "когда", "где", "кто"]):
            importance += 0.2
        
        # 3. Длинные сообщения могут быть важнее (но не слишком длинные)
        length = len(content)
        if 20 <= length <= 200:
            importance += 0.1
        elif length > 500:
            importance -= 0.1  # Слишком длинные - менее важны
        
        # 4. Сообщения с ключевыми словами важнее
        key_phrases = ["важно", "помни", "запомни", "ключевой", "главное", "основное"]
        if any(phrase in content for phrase in key_phrases):
            importance += 0.3
        
        # 5. Уникальные слова важнее повторяющихся
        tokens = normalize_text(content)
        unique_ratio = len(set(tokens)) / max(len(tokens), 1)
        importance += unique_ratio * 0.1
        
        # 6. Ответы ассистента на вопросы важнее
        if role == "assistant" and position > 0:
            prev_msg = all_messages[position - 1] if position > 0 else None
            if prev_msg and "?" in prev_msg.get("content", ""):
                importance += 0.2
        
        return min(importance, 1.0)
    
    def summarize_context(self, messages: list[dict[str, Any]], max_length: int = 200) -> str:
        """
        Создает краткое резюме контекста диалога.
        
        Args:
            messages: Список сообщений
            max_length: Максимальная длина резюме
        
        Returns:
            Краткое резюме диалога
        """
        if not messages:
            return ""
        
        # Извлекаем ключевые моменты
        key_points = []
        
        # Берем вопросы пользователя
        user_questions = [msg.get("content", "") for msg in messages if msg.get("role") == "user" and "?" in msg.get("content", "")]
        if user_questions:
            key_points.append(f"Вопросы: {', '.join(user_questions[:3])}")
        
        # Берем важные утверждения
        important_statements = []
        for msg in messages:
            content = msg.get("content", "")
            if msg.get("role") == "user" and any(word in content.lower() for word in ["важно", "помни", "запомни"]):
                important_statements.append(content[:50])
        
        if important_statements:
            key_points.append(f"Важные моменты: {', '.join(important_statements[:2])}")
        
        # Берем последние темы
        recent_topics = self._extract_topics(messages[-5:])
        if recent_topics:
            key_points.append(f"Темы: {', '.join(recent_topics[:3])}")
        
        summary = ". ".join(key_points)
        
        # Ограничиваем длину
        if len(summary) > max_length:
            summary = summary[:max_length] + "..."
        
        return summary
    
    def _extract_topics(self, messages: list[dict[str, Any]]) -> list[str]:
        """
        Извлекает основные темы из сообщений.
        
        Args:
            messages: Список сообщений
        
        Returns:
            Список тем
        """
        all_text = " ".join(msg.get("content", "") for msg in messages)
        tokens = normalize_text(all_text, remove_stopwords=True)
        
        # Находим наиболее частые значимые слова
        word_freq = Counter(tokens)
        
        # Фильтруем слишком частые и слишком редкие
        topics = [
            word for word, count in word_freq.most_common(10)
            if 2 <= count <= 10 and len(word) > 3
        ]
        
        return topics[:5]
    
    def smart_forget(self, messages: list[dict[str, Any]], min_importance: float = 0.3) -> list[dict[str, Any]]:
        """
        Удаляет неважные сообщения из контекста.
        
        Args:
            messages: Список сообщений
            min_importance: Минимальная важность для сохранения
        
        Returns:
            Отфильтрованный список сообщений
        """
        if len(messages) <= self.max_context_size:
            return messages
        
        # Вычисляем важность для всех сообщений
        for msg in messages:
            if "importance" not in msg:
                msg["importance"] = self._calculate_importance(msg, messages)
        
        # Фильтруем по важности
        filtered = [msg for msg in messages if msg.get("importance", 0) >= min_importance]
        
        # Всегда оставляем последние N сообщений
        last_n = min(5, len(messages))
        last_messages = messages[-last_n:]
        
        # Объединяем важные и последние
        result = []
        seen = set()
        for msg in filtered + last_messages:
            msg_id = id(msg)
            if msg_id not in seen:
                result.append(msg)
                seen.add(msg_id)
        
        # Сортируем по времени
        result.sort(key=lambda x: x.get("timestamp", 0))
        
        removed = len(messages) - len(result)
        if removed > 0:
            logger.info(f"Умное забывание: удалено {removed} неважных сообщений")
        
        return result
    
    def get_compressed_context(self, messages: list[dict[str, Any]], use_summary: bool = True) -> str:
        """
        Возвращает сжатый контекст в виде строки.
        
        Args:
            messages: Список сообщений
            use_summary: Использовать ли резюме для старых сообщений
        
        Returns:
            Сжатый контекст в виде строки
        """
        if len(messages) <= self.max_context_size:
            # Просто форматируем все сообщения
            return self._format_messages(messages)
        
        # Разделяем на старые и новые
        old_messages = messages[:-self.max_context_size]
        new_messages = messages[-self.max_context_size:]
        
        # Создаем резюме старых сообщений
        summary = ""
        if use_summary and old_messages:
            summary = self.summarize_context(old_messages)
        
        # Форматируем новые сообщения
        new_context = self._format_messages(new_messages)
        
        # Объединяем
        if summary:
            return f"Резюме диалога: {summary}\n\nПоследние сообщения:\n{new_context}"
        else:
            return new_context
    
    def _format_messages(self, messages: list[dict[str, Any]]) -> str:
        """
        Форматирует сообщения для использования в контексте.
        
        Args:
            messages: Список сообщений
        
        Returns:
            Отформатированная строка
        """
        formatted = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if content:
                formatted.append(f"{role.capitalize()}: {content}")
        
        return "\n".join(formatted)
    
    def extract_key_facts(self, messages: list[dict[str, Any]]) -> list[str]:
        """
        Извлекает ключевые факты из диалога.
        
        Args:
            messages: Список сообщений
        
        Returns:
            Список ключевых фактов
        """
        facts = []
        
        for msg in messages:
            content = msg.get("content", "").lower()
            role = msg.get("role", "")
            
            # Ищем факты (утверждения с важными словами)
            if role == "user":
                # Имя
                if any(word in content for word in ["меня зовут", "мое имя", "я -", "я —"]):
                    # Извлекаем имя
                    import re
                    name_match = re.search(r"(?:зовут|имя|я\s*[-—])\s+([А-Яа-яA-Za-z]+)", content)
                    if name_match:
                        facts.append(f"Имя: {name_match.group(1)}")
                
                # Профессия
                professions = ["программист", "разработчик", "студент", "учитель", "дизайнер"]
                for prof in professions:
                    if prof in content:
                        facts.append(f"Профессия: {prof}")
                        break
                
                # Важные утверждения
                if any(word in content for word in ["важно", "помни", "запомни"]):
                    # Извлекаем утверждение
                    fact_text = content
                    for word in ["важно", "помни", "запомни", "что"]:
                        fact_text = fact_text.replace(word, "").strip()
                    if len(fact_text) > 5:
                        facts.append(fact_text[:100])
        
        return facts[:10]  # Ограничиваем количество фактов

