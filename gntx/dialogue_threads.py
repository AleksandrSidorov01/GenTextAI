"""Отслеживание и управление нитями диалога."""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .ranking import normalize_text, cosine_similarity

logger = logging.getLogger("GenTextAI.DialogueThreads")


@dataclass
class DialogueThread:
    """Нить диалога - связанная последовательность сообщений на одну тему."""

    thread_id: str
    topic_keywords: set[str]  # Ключевые слова темы
    messages: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_updated: float = field(default_factory=time.time)
    is_active: bool = True

    def add_message(self, role: str, content: str) -> None:
        """Добавляет сообщение в нить."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": time.time(),
        })
        self.last_updated = time.time()

    def get_context_summary(self, max_messages: int = 5) -> str:
        """
        Возвращает краткое резюме нити для контекста.

        Args:
            max_messages: Максимальное количество сообщений

        Returns:
            Резюме нити
        """
        recent = self.messages[-max_messages:] if len(self.messages) > max_messages else self.messages
        formatted = [f"{msg['role']}: {msg['content']}" for msg in recent]
        topic = ", ".join(list(self.topic_keywords)[:3])
        return f"[Тема: {topic}]\n" + "\n".join(formatted)

    def matches_query(self, query: str, threshold: float = 0.4) -> float:
        """
        Проверяет, соответствует ли запрос теме нити.

        Args:
            query: Запрос пользователя
            threshold: Порог соответствия

        Returns:
            Степень соответствия (0.0-1.0)
        """
        query_tokens = set(normalize_text(query, remove_stopwords=True))

        if not query_tokens or not self.topic_keywords:
            return 0.0

        # Пересечение ключевых слов
        overlap = len(query_tokens & self.topic_keywords)
        overlap_ratio = overlap / len(query_tokens)

        # Если есть прямое совпадение ключевых слов
        if overlap_ratio > threshold:
            return overlap_ratio

        # Проверяем семантическую близость к сообщениям нити
        max_similarity = 0.0
        query_counter = Counter(normalize_text(query, remove_stopwords=True))

        for msg in self.messages[-5:]:  # Проверяем последние 5 сообщений
            msg_tokens = Counter(normalize_text(msg["content"], remove_stopwords=True))
            similarity = cosine_similarity(query_counter, msg_tokens)
            max_similarity = max(max_similarity, similarity)

        return max_similarity


class DialogueThreadManager:
    """Управляет нитями диалога."""

    def __init__(self, max_threads: int = 5, thread_timeout: float = 1800.0) -> None:
        """
        Инициализирует менеджер нитей.

        Args:
            max_threads: Максимальное количество активных нитей
            thread_timeout: Таймаут неактивной нити в секундах (по умолчанию 30 минут)
        """
        self.max_threads = max_threads
        self.thread_timeout = thread_timeout
        self.threads: list[DialogueThread] = []
        self.current_thread: DialogueThread | None = None

    def add_message(self, role: str, content: str) -> None:
        """
        Добавляет сообщение в текущую нить или создает новую.

        Args:
            role: Роль (user/assistant)
            content: Содержимое сообщения
        """
        # Определяем, к какой нити относится сообщение
        if role == "user":
            thread = self._find_or_create_thread(content)
            self.current_thread = thread
        else:
            thread = self.current_thread or self._create_thread(content)

        thread.add_message(role, content)

        # Очищаем старые нити
        self._cleanup_old_threads()

    def get_current_context(self, include_inactive: bool = False) -> str:
        """
        Возвращает контекст из текущей нити.

        Args:
            include_inactive: Включать ли неактивные нити

        Returns:
            Контекст для использования в диалоге
        """
        if not self.current_thread:
            return ""

        context_parts = []

        # Добавляем текущую нить
        context_parts.append(self.current_thread.get_context_summary())

        # Добавляем связанные нити (если запрошено)
        if include_inactive:
            related = self._get_related_threads(self.current_thread, max_threads=2)
            for thread in related:
                if not thread.is_active and thread != self.current_thread:
                    context_parts.append(f"\n[Ранее обсуждали:]\n{thread.get_context_summary(max_messages=3)}")

        return "\n\n".join(context_parts)

    def get_thread_for_query(self, query: str) -> DialogueThread | None:
        """
        Находит наиболее подходящую нить для запроса.

        Args:
            query: Запрос пользователя

        Returns:
            Подходящая нить или None
        """
        if not self.threads:
            return None

        # Ищем нить с наибольшим соответствием
        best_thread = None
        best_match = 0.0

        for thread in self.threads:
            match = thread.matches_query(query)
            if match > best_match:
                best_match = match
                best_thread = thread

        # Возвращаем только если соответствие достаточное
        if best_match > 0.4:
            logger.info(f"Найдена нить для запроса (соответствие: {best_match:.2f})")
            return best_thread

        return None

    def switch_thread(self, query: str) -> bool:
        """
        Переключает на другую нить, если запрос к ней относится.

        Args:
            query: Запрос пользователя

        Returns:
            True, если была выполнена смена нити
        """
        thread = self.get_thread_for_query(query)

        if thread and thread != self.current_thread:
            logger.info(f"Переключение на нить: {', '.join(list(thread.topic_keywords)[:3])}")
            # Деактивируем текущую нить
            if self.current_thread:
                self.current_thread.is_active = False

            # Активируем найденную нить
            thread.is_active = True
            self.current_thread = thread
            return True

        return False

    def _find_or_create_thread(self, user_message: str) -> DialogueThread:
        """
        Находит подходящую нить или создает новую.

        Args:
            user_message: Сообщение пользователя

        Returns:
            Нить диалога
        """
        # Пытаемся найти существующую нить
        existing_thread = self.get_thread_for_query(user_message)

        if existing_thread:
            # Если нить неактивна, активируем её
            if not existing_thread.is_active:
                logger.info("Возвращение к ранее обсуждаемой теме")
                if self.current_thread:
                    self.current_thread.is_active = False
                existing_thread.is_active = True
            return existing_thread

        # Проверяем, нужно ли создать новую нить (смена темы)
        if self.current_thread and self._is_topic_change(user_message):
            logger.info("Обнаружена смена темы, создание новой нити")
            if self.current_thread:
                self.current_thread.is_active = False
            return self._create_thread(user_message)

        # Продолжаем текущую нить
        if self.current_thread:
            return self.current_thread

        # Создаем первую нить
        return self._create_thread(user_message)

    def _create_thread(self, initial_message: str) -> DialogueThread:
        """
        Создает новую нить диалога.

        Args:
            initial_message: Первое сообщение нити

        Returns:
            Новая нить
        """
        # Извлекаем ключевые слова темы
        topic_keywords = set(normalize_text(initial_message, remove_stopwords=True)[:5])

        thread = DialogueThread(
            thread_id=f"thread_{len(self.threads)}_{int(time.time())}",
            topic_keywords=topic_keywords,
        )

        self.threads.append(thread)

        # Ограничиваем количество нитей
        if len(self.threads) > self.max_threads:
            # Удаляем самую старую неактивную нить
            inactive_threads = [t for t in self.threads if not t.is_active]
            if inactive_threads:
                oldest = min(inactive_threads, key=lambda t: t.last_updated)
                self.threads.remove(oldest)
                logger.debug(f"Удалена старая нить: {', '.join(list(oldest.topic_keywords)[:3])}")

        logger.info(f"Создана новая нить: {', '.join(list(topic_keywords)[:3])}")
        return thread

    def _is_topic_change(self, user_message: str) -> bool:
        """
        Определяет, является ли сообщение сменой темы.

        Args:
            user_message: Сообщение пользователя

        Returns:
            True, если обнаружена смена темы
        """
        if not self.current_thread or not self.current_thread.messages:
            return False

        # Маркеры смены темы
        topic_change_markers = [
            "кстати", "а ещё", "другой вопрос", "смени тему",
            "давай о другом", "поговорим о", "расскажи о",
            "теперь о", "а теперь", "еще вопрос",
        ]

        message_lower = user_message.lower()
        has_marker = any(marker in message_lower for marker in topic_change_markers)

        if has_marker:
            return True

        # Проверяем семантическую близость к текущей нити
        match = self.current_thread.matches_query(user_message)

        # Если совпадение низкое, возможно смена темы
        if match < 0.3:
            logger.debug(f"Низкое совпадение с текущей нитью: {match:.2f}")
            return True

        return False

    def _get_related_threads(self, thread: DialogueThread, max_threads: int = 2) -> list[DialogueThread]:
        """
        Находит связанные нити.

        Args:
            thread: Текущая нить
            max_threads: Максимальное количество связанных нитей

        Returns:
            Список связанных нитей
        """
        related = []

        for other in self.threads:
            if other == thread:
                continue

            # Проверяем пересечение ключевых слов
            overlap = len(thread.topic_keywords & other.topic_keywords)
            if overlap > 0:
                related.append((other, overlap))

        # Сортируем по степени связанности
        related.sort(key=lambda x: x[1], reverse=True)

        return [t for t, _ in related[:max_threads]]

    def _cleanup_old_threads(self) -> None:
        """Удаляет старые неактивные нити."""
        current_time = time.time()
        threads_to_remove = []

        for thread in self.threads:
            if not thread.is_active and (current_time - thread.last_updated) > self.thread_timeout:
                threads_to_remove.append(thread)

        for thread in threads_to_remove:
            self.threads.remove(thread)
            logger.debug(f"Удалена неактивная нить (таймаут): {', '.join(list(thread.topic_keywords)[:3])}")

    def get_all_threads_summary(self) -> str:
        """
        Возвращает краткое резюме всех нитей.

        Returns:
            Резюме всех нитей
        """
        if not self.threads:
            return "Нет активных нитей диалога"

        summaries = []
        for i, thread in enumerate(self.threads, 1):
            status = "активная" if thread.is_active else "неактивная"
            topic = ", ".join(list(thread.topic_keywords)[:3])
            msg_count = len(thread.messages)
            summaries.append(f"{i}. {topic} ({status}, сообщений: {msg_count})")

        return "Нити диалога:\n" + "\n".join(summaries)
