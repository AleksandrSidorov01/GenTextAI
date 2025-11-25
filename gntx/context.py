"""Управление контекстом диалога и эмоциональным анализом."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Optional

try:
    from .smart_context import SmartContextManager
except ImportError:
    SmartContextManager = None

try:
    from .dialogue_threads import DialogueThreadManager
except ImportError:
    DialogueThreadManager = None


@dataclass
class MessageContext:
    """Контекст одного сообщения в диалоге."""
    role: str  # "user" или "assistant"
    content: str
    timestamp: float | None = None


class DialogueContext:
    """Управление контекстом диалога."""

    def __init__(self, max_history: int = 10, use_smart_context: bool = True, use_threads: bool = True) -> None:
        self.max_history = max_history
        self.messages: deque[MessageContext] = deque(maxlen=max_history * 2)  # Больше места для умного управления
        self.use_smart_context = use_smart_context and SmartContextManager is not None
        self.smart_manager = SmartContextManager(max_context_size=max_history) if self.use_smart_context else None

        # Поддержка нитей диалога
        self.use_threads = use_threads and DialogueThreadManager is not None
        self.thread_manager = DialogueThreadManager() if self.use_threads else None
    
    def add_user_message(self, content: str) -> None:
        """Добавляет сообщение пользователя."""
        import time
        self.messages.append(MessageContext(role="user", content=content, timestamp=time.time()))

        # Добавляем в нить диалога
        if self.use_threads and self.thread_manager:
            self.thread_manager.add_message("user", content)
    
    def add_assistant_message(self, content: str) -> None:
        """Добавляет сообщение ассистента."""
        import time
        self.messages.append(MessageContext(role="assistant", content=content, timestamp=time.time()))

        # Добавляем в нить диалога
        if self.use_threads and self.thread_manager:
            self.thread_manager.add_message("assistant", content)
    
    def get_conversation_history(self, format_for_llm: bool = False) -> str:
        """
        Возвращает историю диалога в текстовом формате.
        
        Args:
            format_for_llm: Если True, форматирует для передачи в LLM
        """
        if not self.messages:
            return ""
        
        if format_for_llm:
            lines = []
            for msg in self.messages:
                role_label = "Пользователь" if msg.role == "user" else "Ассистент"
                lines.append(f"{role_label}: {msg.content}")
            return "\n".join(lines)
        
        return "\n".join(f"{msg.role}: {msg.content}" for msg in self.messages)
    
    def get_recent_context(self, last_n: int = 3, include_threads: bool = False) -> str:
        """Возвращает последние N сообщений для контекста."""
        # Если используются нити диалога, берем контекст из текущей нити
        if include_threads and self.use_threads and self.thread_manager:
            thread_context = self.thread_manager.get_current_context(include_inactive=False)
            if thread_context:
                return thread_context

        if self.use_smart_context and self.smart_manager and len(self.messages) > self.max_history:
            # Используем умное управление контекстом
            messages_dict = [asdict(msg) for msg in self.messages]
            compressed = self.smart_manager.get_compressed_context(messages_dict, use_summary=True)
            return compressed

        recent = list(self.messages)[-last_n:] if len(self.messages) > last_n else list(self.messages)
        return "\n".join(f"{msg.role}: {msg.content}" for msg in recent)
    
    def compress_if_needed(self) -> None:
        """Сжимает контекст, если он превышает лимит."""
        if not self.use_smart_context or not self.smart_manager:
            # Просто обрезаем до max_history
            if len(self.messages) > self.max_history:
                self.messages = deque(list(self.messages)[-self.max_history:], maxlen=self.max_history * 2)
            return
        
        if len(self.messages) > self.smart_manager.compression_threshold:
            messages_dict = [asdict(msg) for msg in self.messages]
            compressed = self.smart_manager.compress_context(messages_dict)
            
            # Преобразуем обратно в MessageContext
            import time
            self.messages.clear()
            for msg_dict in compressed:
                self.messages.append(MessageContext(
                    role=msg_dict.get("role", "user"),
                    content=msg_dict.get("content", ""),
                    timestamp=msg_dict.get("timestamp", time.time())
                ))
    
    def smart_forget(self) -> None:
        """Удаляет неважные сообщения из контекста."""
        if not self.use_smart_context or not self.smart_manager:
            return
        
        if len(self.messages) > self.max_history:
            messages_dict = [asdict(msg) for msg in self.messages]
            filtered = self.smart_manager.smart_forget(messages_dict)
            
            # Преобразуем обратно в MessageContext
            import time
            self.messages.clear()
            for msg_dict in filtered:
                self.messages.append(MessageContext(
                    role=msg_dict.get("role", "user"),
                    content=msg_dict.get("content", ""),
                    timestamp=msg_dict.get("timestamp", time.time())
                ))
    
    def get_summary(self) -> str:
        """Возвращает краткое резюме диалога."""
        if not self.use_smart_context or not self.smart_manager:
            return ""
        
        messages_dict = [asdict(msg) for msg in self.messages]
        return self.smart_manager.summarize_context(messages_dict)
    
    def get_key_facts(self) -> list[str]:
        """Извлекает ключевые факты из диалога."""
        if not self.use_smart_context or not self.smart_manager:
            return []
        
        messages_dict = [asdict(msg) for msg in self.messages]
        return self.smart_manager.extract_key_facts(messages_dict)
    
    def clear(self) -> None:
        """Очищает контекст."""
        self.messages.clear()
    
    def __len__(self) -> int:
        return len(self.messages)


def analyze_sentiment(text: str) -> dict[str, float]:
    """
    Простой анализ тональности текста.
    
    Returns:
        Словарь с ключами: positive, negative, neutral, question
    """
    text_lower = text.lower()
    
    # Простые индикаторы
    positive_words = ["спасибо", "отлично", "хорошо", "да", "согласен", "нравится", "люблю", "класс"]
    negative_words = ["плохо", "нет", "не", "не нравится", "ужасно", "ненавижу", "злой", "грустно"]
    question_words = ["как", "что", "почему", "где", "когда", "кто", "?", "?"]
    
    positive_score = sum(1 for word in positive_words if word in text_lower) / max(len(text.split()), 1)
    negative_score = sum(1 for word in negative_words if word in text_lower) / max(len(text.split()), 1)
    is_question = any(word in text_lower for word in question_words) or text.strip().endswith("?")
    
    # Нормализация
    total = positive_score + negative_score + 0.1
    positive_score /= total
    negative_score /= total
    neutral_score = 1.0 - positive_score - negative_score
    
    return {
        "positive": positive_score,
        "negative": negative_score,
        "neutral": max(neutral_score, 0.0),
        "question": 1.0 if is_question else 0.0,
    }


def adapt_tone_to_sentiment(base_answer: str, sentiment: dict[str, float]) -> str:
    """
    Адаптирует тон ответа на основе эмоционального анализа.
    
    Args:
        base_answer: Базовый ответ
        sentiment: Результат анализа тональности
    
    Returns:
        Адаптированный ответ
    """
    # Если вопрос - добавляем дружелюбное начало
    if sentiment["question"] > 0.5:
        if not base_answer.startswith(("Да,", "Конечно,", "Конечно!", "Хороший вопрос")):
            base_answer = f"Хороший вопрос! {base_answer}"
    
    # Если позитивный тон - добавляем энтузиазм
    if sentiment["positive"] > 0.5:
        if "!" not in base_answer:
            base_answer = base_answer.replace(".", "!", 1)
    
    # Если негативный тон - более мягкий и поддерживающий ответ
    if sentiment["negative"] > 0.5:
        softeners = ["Понимаю", "Я понимаю", "Давайте разберёмся"]
        if not any(softener in base_answer for softener in softeners):
            base_answer = f"Понимаю. {base_answer}"
    
    return base_answer

