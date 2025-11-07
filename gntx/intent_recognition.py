"""Распознавание намерений пользователя."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from .ranking import normalize_text

logger = logging.getLogger("GenTextAI.IntentRecognition")


@dataclass
class Intent:
    """Намерение пользователя."""
    type: str  # Тип намерения
    confidence: float  # Уверенность (0.0-1.0)
    entities: dict[str, Any]  # Извлеченные сущности
    original_text: str  # Оригинальный текст


class IntentRecognizer:
    """Распознаватель намерений пользователя."""
    
    # Паттерны для разных типов намерений
    QUESTION_PATTERNS = [
        r"^(что|как|почему|где|когда|кто|какой|какая|какое|какие|сколько|зачем|откуда|куда)",
        r"\?$",
        r"^(расскажи|объясни|опиши|опиши мне|расскажи мне)",
        r"^(можно|можно ли|можно узнать|можно спросить)",
        r"^(что значит|что означает|что такое|что это)",
    ]
    
    REQUEST_PATTERNS = [
        r"^(пожалуйста|прошу|сделай|выполни|помоги|помоги мне)",
        r"^(нужно|надо|хочу|хотел бы|желаю)",
        r"^(можешь|можешь ли|сможешь|сможешь ли)",
        r"^(покажи|найди|дай|пришли|отправь)",
    ]
    
    COMMAND_PATTERNS = [
        r"^(сбрось|очисти|удали|убери|забудь)",
        r"^(сохрани|запомни|запиши|добавь)",
        r"^(покажи|выведи|отобрази|продемонстрируй)",
        r"^(найди|ищи|поищи|найди мне)",
    ]
    
    STATEMENT_PATTERNS = [
        r"^(я|меня|мне|мой|моя|мое)",
        r"^(это|этот|эта|этот)",
        r"^(знаю|думаю|считаю|полагаю)",
        r"^(нравится|люблю|не нравится|ненавижу)",
    ]
    
    GREETING_PATTERNS = [
        r"^(привет|здравствуй|здравствуйте|добрый|доброе|доброй)",
        r"^(хай|хей|hi|hello|hey)",
        r"^(добро пожаловать|рад видеть)",
    ]
    
    FAREWELL_PATTERNS = [
        r"^(пока|до свидания|до встречи|увидимся|прощай)",
        r"^(bye|goodbye|see you)",
        r"^(всего доброго|удачи|хорошего дня)",
    ]
    
    COMPLIMENT_PATTERNS = [
        r"^(спасибо|благодарю|благодарен|благодарна)",
        r"^(отлично|хорошо|класс|супер|замечательно)",
        r"^(молодец|умница|здорово)",
    ]
    
    COMPLAINT_PATTERNS = [
        r"^(плохо|ужасно|не нравится|не работает|неправильно)",
        r"^(ошибка|баг|проблема|не могу|не получается)",
        r"^(не понимаю|не понял|не поняла|неясно)",
    ]
    
    def __init__(self) -> None:
        """Инициализирует распознаватель намерений."""
        self.patterns = {
            "question": self.QUESTION_PATTERNS,
            "request": self.REQUEST_PATTERNS,
            "command": self.COMMAND_PATTERNS,
            "statement": self.STATEMENT_PATTERNS,
            "greeting": self.GREETING_PATTERNS,
            "farewell": self.FAREWELL_PATTERNS,
            "compliment": self.COMPLIMENT_PATTERNS,
            "complaint": self.COMPLAINT_PATTERNS,
        }
    
    def recognize(self, text: str) -> Intent:
        """
        Распознает намерение пользователя.
        
        Args:
            text: Текст пользователя
        
        Returns:
            Объект Intent с типом намерения и уверенностью
        """
        text_lower = text.lower().strip()
        
        # Вычисляем уверенность для каждого типа намерения
        scores: dict[str, float] = {}
        
        for intent_type, patterns in self.patterns.items():
            score = 0.0
            matches = 0
            
            for pattern in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    matches += 1
                    score += 0.3
            
            # Дополнительные проверки
            if intent_type == "question":
                if "?" in text:
                    score += 0.4
                if any(word in text_lower for word in ["что", "как", "почему", "где", "когда", "кто"]):
                    score += 0.2
            
            elif intent_type == "request":
                if any(word in text_lower for word in ["пожалуйста", "прошу", "помоги"]):
                    score += 0.3
            
            elif intent_type == "command":
                if any(word in text_lower for word in ["сбрось", "очисти", "удали", "сохрани", "запомни"]):
                    score += 0.3
            
            elif intent_type == "greeting":
                if any(word in text_lower for word in ["привет", "здравствуй", "добрый"]):
                    score += 0.4
            
            elif intent_type == "farewell":
                if any(word in text_lower for word in ["пока", "до свидания", "увидимся"]):
                    score += 0.4
            
            scores[intent_type] = min(score, 1.0)
        
        # Выбираем намерение с наивысшей уверенностью
        best_intent = max(scores.items(), key=lambda x: x[1])
        intent_type = best_intent[0]
        confidence = best_intent[1]
        
        # Если уверенность низкая, считаем общим утверждением
        if confidence < 0.3:
            intent_type = "statement"
            confidence = 0.5
        
        # Извлекаем сущности
        entities = self._extract_entities(text, intent_type)
        
        return Intent(
            type=intent_type,
            confidence=confidence,
            entities=entities,
            original_text=text
        )
    
    def _extract_entities(self, text: str, intent_type: str) -> dict[str, Any]:
        """
        Извлекает сущности из текста на основе типа намерения.
        
        Args:
            text: Текст пользователя
            intent_type: Тип намерения
        
        Returns:
            Словарь с извлеченными сущностями
        """
        entities: dict[str, Any] = {}
        text_lower = text.lower()
        
        # Извлекаем тему/предмет вопроса
        if intent_type == "question":
            # Ищем объект вопроса
            question_words = ["что такое", "что это", "кто такой", "кто это", "что значит"]
            for qw in question_words:
                if qw in text_lower:
                    # Извлекаем объект после вопроса
                    parts = text_lower.split(qw, 1)
                    if len(parts) > 1:
                        topic = parts[1].strip().rstrip("?")
                        entities["topic"] = topic
                        break
        
        # Извлекаем объект запроса
        if intent_type == "request":
            request_verbs = ["найди", "покажи", "дай", "пришли", "отправь", "помоги"]
            for verb in request_verbs:
                if verb in text_lower:
                    # Извлекаем объект после глагола
                    parts = text_lower.split(verb, 1)
                    if len(parts) > 1:
                        object_text = parts[1].strip()
                        entities["object"] = object_text
                        break
        
        # Извлекаем объект команды
        if intent_type == "command":
            command_verbs = ["сохрани", "запомни", "запиши", "добавь", "удали", "сбрось", "очисти"]
            for verb in command_verbs:
                if verb in text_lower:
                    parts = text_lower.split(verb, 1)
                    if len(parts) > 1:
                        object_text = parts[1].strip()
                        entities["object"] = object_text
                        break
        
        # Извлекаем эмоцию
        positive_words = ["спасибо", "отлично", "хорошо", "класс", "супер"]
        negative_words = ["плохо", "ужасно", "не нравится", "не работает"]
        
        if any(word in text_lower for word in positive_words):
            entities["emotion"] = "positive"
        elif any(word in text_lower for word in negative_words):
            entities["emotion"] = "negative"
        
        return entities
    
    def adapt_response_to_intent(self, answer: str, intent: Intent) -> str:
        """
        Адаптирует ответ на основе намерения пользователя.
        
        Args:
            answer: Базовый ответ
            intent: Намерение пользователя
        
        Returns:
            Адаптированный ответ
        """
        intent_type = intent.type
        
        # Адаптация для вопросов
        if intent_type == "question":
            if not answer.startswith(("Да,", "Конечно,", "Хороший вопрос", "Это")):
                # Добавляем дружелюбное начало
                if "?" in intent.original_text:
                    answer = f"Хороший вопрос! {answer}"
                else:
                    answer = f"Отвечаю: {answer}"
        
        # Адаптация для запросов
        elif intent_type == "request":
            if not answer.startswith(("Конечно", "Конечно,", "С удовольствием", "Помогу")):
                answer = f"Конечно! {answer}"
        
        # Адаптация для команд
        elif intent_type == "command":
            if "сохранено" not in answer.lower() and "выполнено" not in answer.lower():
                if "запомни" in intent.original_text.lower() or "сохрани" in intent.original_text.lower():
                    answer = f"Запомнил! {answer}"
                elif "удали" in intent.original_text.lower() or "сбрось" in intent.original_text.lower():
                    answer = f"Готово! {answer}"
        
        # Адаптация для приветствий
        elif intent_type == "greeting":
            if not any(word in answer.lower() for word in ["привет", "здравствуй", "добрый"]):
                # Добавляем приветствие, если его нет
                time_words = ["утро", "день", "вечер", "ночь"]
                if any(word in answer.lower() for word in time_words):
                    pass  # Уже есть приветствие с временем
                else:
                    answer = f"Привет! {answer}"
        
        # Адаптация для прощаний
        elif intent_type == "farewell":
            if not any(word in answer.lower() for word in ["пока", "до свидания", "увидимся"]):
                answer = f"{answer} До встречи!"
        
        # Адаптация для комплиментов
        elif intent_type == "compliment":
            if "спасибо" not in answer.lower() and "рад" not in answer.lower():
                answer = f"Спасибо! {answer}"
        
        # Адаптация для жалоб
        elif intent_type == "complaint":
            if not answer.startswith(("Понимаю", "Извини", "Извините", "Понял")):
                answer = f"Понимаю. {answer}"
        
        return answer


def create_intent_recognizer() -> IntentRecognizer:
    """
    Создает экземпляр IntentRecognizer.
    
    Returns:
        Экземпляр IntentRecognizer
    """
    return IntentRecognizer()

