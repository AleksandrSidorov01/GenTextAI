"""Адаптация стиля общения бота под пользователя."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("GenTextAI.StyleAdapter")


@dataclass
class UserStyle:
    """Стиль общения пользователя."""

    # Формальность (0.0 = очень неформальный, 1.0 = очень формальный)
    formality: float = 0.5

    # Средняя длина сообщений (в словах)
    avg_message_length: float = 10.0

    # Использование эмодзи
    uses_emoji: bool = False

    # Использование сленга
    uses_slang: bool = False

    # Предпочитаемая длина ответа (short/medium/long)
    preferred_length: str = "medium"

    # Статистика для обучения
    message_count: int = 0
    total_words: int = 0
    emoji_count: int = 0
    slang_count: int = 0

    # Часто используемые фразы
    common_phrases: list[str] = field(default_factory=list)


class StyleAdapter:
    """Адаптирует стиль ответов под стиль пользователя."""

    # Словарь неформальных выражений
    SLANG_WORDS = [
        "прикол", "круто", "кек", "лол", "норм", "ок", "окей",
        "тип", "типа", "короче", "чё", "чо", "щас", "токо",
        "канеш", "канешно", "неа", "агась", "ага", "оч", "мб",
    ]

    # Формальные маркеры
    FORMAL_MARKERS = [
        "здравствуйте", "благодарю", "пожалуйста", "будьте добры",
        "не могли бы вы", "не могли бы", "скажите, пожалуйста",
    ]

    def __init__(self) -> None:
        """Инициализирует адаптер стиля."""
        pass

    def analyze_user_message(self, message: str, user_style: UserStyle) -> UserStyle:
        """
        Анализирует сообщение пользователя и обновляет его стиль.

        Args:
            message: Сообщение пользователя
            user_style: Текущий стиль пользователя

        Returns:
            Обновленный стиль пользователя
        """
        words = message.split()
        word_count = len(words)

        # Обновляем статистику
        user_style.message_count += 1
        user_style.total_words += word_count

        # Обновляем среднюю длину сообщений (скользящее среднее)
        alpha = 0.3  # Вес нового наблюдения
        user_style.avg_message_length = (
            alpha * word_count + (1 - alpha) * user_style.avg_message_length
        )

        # Определяем предпочитаемую длину ответа
        if user_style.avg_message_length < 5:
            user_style.preferred_length = "short"
        elif user_style.avg_message_length < 15:
            user_style.preferred_length = "medium"
        else:
            user_style.preferred_length = "long"

        # Проверяем использование эмодзи
        emoji_pattern = r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]'
        if re.search(emoji_pattern, message):
            user_style.emoji_count += 1
            user_style.uses_emoji = True

        # Проверяем использование сленга
        message_lower = message.lower()
        slang_found = sum(1 for word in self.SLANG_WORDS if word in message_lower)
        if slang_found > 0:
            user_style.slang_count += slang_found
            user_style.uses_slang = True

        # Определяем формальность
        formal_markers = sum(1 for marker in self.FORMAL_MARKERS if marker in message_lower)
        slang_ratio = user_style.slang_count / max(user_style.message_count, 1)
        emoji_ratio = user_style.emoji_count / max(user_style.message_count, 1)

        # Вычисляем формальность (0.0-1.0)
        # Формальность уменьшается при использовании сленга и эмодзи
        formality_score = 0.5
        formality_score += formal_markers * 0.1
        formality_score -= slang_ratio * 0.3
        formality_score -= emoji_ratio * 0.2

        # Ограничиваем диапазон
        user_style.formality = max(0.0, min(1.0, formality_score))

        logger.debug(
            f"Стиль обновлен: формальность={user_style.formality:.2f}, "
            f"длина={user_style.preferred_length}, "
            f"эмодзи={user_style.uses_emoji}, сленг={user_style.uses_slang}"
        )

        return user_style

    def adapt_response(self, response: str, user_style: UserStyle) -> str:
        """
        Адаптирует ответ бота под стиль пользователя.

        Args:
            response: Исходный ответ бота
            user_style: Стиль пользователя

        Returns:
            Адаптированный ответ
        """
        adapted = response

        # 1. Адаптация длины ответа
        adapted = self._adapt_length(adapted, user_style.preferred_length)

        # 2. Адаптация формальности
        adapted = self._adapt_formality(adapted, user_style.formality)

        # 3. Добавление эмодзи (если пользователь их использует)
        if user_style.uses_emoji and user_style.emoji_count >= 3:
            adapted = self._add_emoji(adapted, user_style.formality)

        # 4. Адаптация к сленгу (если пользователь часто использует)
        if user_style.uses_slang and user_style.slang_count >= 5:
            adapted = self._adapt_to_slang(adapted)

        return adapted

    def _adapt_length(self, text: str, preferred_length: str) -> str:
        """
        Адаптирует длину ответа.

        Args:
            text: Исходный текст
            preferred_length: Предпочитаемая длина (short/medium/long)

        Returns:
            Адаптированный текст
        """
        sentences = text.split(". ")

        if preferred_length == "short":
            # Оставляем 1-2 предложения
            if len(sentences) > 2:
                return ". ".join(sentences[:2]) + "."
        elif preferred_length == "long":
            # Для длинных ответов текст остается как есть
            pass

        return text

    def _adapt_formality(self, text: str, formality: float) -> str:
        """
        Адаптирует формальность ответа.

        Args:
            text: Исходный текст
            formality: Уровень формальности (0.0-1.0)

        Returns:
            Адаптированный текст
        """
        # Если пользователь неформален (formality < 0.4)
        if formality < 0.4:
            # Заменяем формальные обращения на неформальные
            text = text.replace("Здравствуйте", "Привет")
            text = text.replace("Вы ", "Ты ")
            text = text.replace("Вы,", "Ты,")
            text = text.replace("Ваш", "Твой")
            text = text.replace("вам", "тебе")
            text = text.replace("Вам", "Тебе")

            # Упрощаем конструкции
            text = text.replace("Не могли бы Вы", "Можешь")
            text = text.replace("Пожалуйста, ", "")

        # Если пользователь очень формален (formality > 0.7)
        elif formality > 0.7:
            # Заменяем неформальные обращения на формальные
            text = text.replace("Привет", "Здравствуйте")
            text = text.replace(" ты ", " Вы ")
            text = text.replace("Ты ", "Вы ")
            text = text.replace("твой", "Ваш")
            text = text.replace("тебе", "Вам")

        return text

    def _add_emoji(self, text: str, formality: float) -> str:
        """
        Добавляет эмодзи к ответу (если уместно).

        Args:
            text: Исходный текст
            formality: Уровень формальности

        Returns:
            Текст с эмодзи
        """
        # Не добавляем эмодзи к формальному стилю
        if formality > 0.6:
            return text

        # Добавляем эмодзи в конец предложений
        text_lower = text.lower()

        # Позитивные контексты
        if any(word in text_lower for word in ["отлично", "хорошо", "замечательно", "рад"]):
            if not text.endswith(("!", "😊", "👍", "✨")):
                text = text.rstrip(".") + "! 😊"

        # Поддержка
        elif any(word in text_lower for word in ["понимаю", "поддерживаю", "помогу"]):
            if not text.endswith(("!", "💪", "👍")):
                text = text.rstrip(".") + " 👍"

        return text

    def _adapt_to_slang(self, text: str) -> str:
        """
        Адаптирует текст к сленгу пользователя.

        Args:
            text: Исходный текст

        Returns:
            Адаптированный текст
        """
        # Легкая адаптация - заменяем некоторые формальные конструкции
        replacements = {
            "Хорошо": "Ок",
            "Да, конечно": "Да, конечно",
            "Понятно": "Понятно",
            "Интересно": "Интересно",
        }

        for formal, informal in replacements.items():
            if formal in text:
                text = text.replace(formal, informal)

        return text

    def get_style_description(self, user_style: UserStyle) -> str:
        """
        Возвращает текстовое описание стиля пользователя.

        Args:
            user_style: Стиль пользователя

        Returns:
            Описание стиля
        """
        formality_desc = "формальный" if user_style.formality > 0.6 else "неформальный" if user_style.formality < 0.4 else "нейтральный"
        length_desc = "короткие" if user_style.preferred_length == "short" else "длинные" if user_style.preferred_length == "long" else "средние"

        features = []
        if user_style.uses_emoji:
            features.append("использует эмодзи")
        if user_style.uses_slang:
            features.append("использует сленг")

        features_str = ", ".join(features) if features else "стандартное общение"

        return f"Стиль: {formality_desc}, предпочитает {length_desc} ответы, {features_str}"
