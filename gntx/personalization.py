"""Персонализация ответов для разных пользователей."""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .context import analyze_sentiment
from .ranking import normalize_text

logger = logging.getLogger("GenTextAI.Personalization")


@dataclass
class UserProfile:
    """Профиль пользователя с индивидуальными настройками."""
    
    user_id: str
    preferred_style: str = "neutral"  # "formal", "casual", "friendly", "neutral"
    preferred_length: str = "medium"  # "short", "medium", "long"
    topics_of_interest: list[str] = field(default_factory=list)
    disliked_topics: list[str] = field(default_factory=list)
    interaction_count: int = 0
    last_interaction: float = 0.0
    favorite_responses: list[str] = field(default_factory=list)
    response_history: list[dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        """Преобразует профиль в словарь для сохранения."""
        return {
            "user_id": self.user_id,
            "preferred_style": self.preferred_style,
            "preferred_length": self.preferred_length,
            "topics_of_interest": self.topics_of_interest,
            "disliked_topics": self.disliked_topics,
            "interaction_count": self.interaction_count,
            "last_interaction": self.last_interaction,
            "favorite_responses": self.favorite_responses,
            "response_history": self.response_history[-100:],  # Сохраняем последние 100
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserProfile:
        """Создает профиль из словаря."""
        profile = cls(
            user_id=data["user_id"],
            preferred_style=data.get("preferred_style", "neutral"),
            preferred_length=data.get("preferred_length", "medium"),
            topics_of_interest=data.get("topics_of_interest", []),
            disliked_topics=data.get("disliked_topics", []),
            interaction_count=data.get("interaction_count", 0),
            last_interaction=data.get("last_interaction", 0.0),
            favorite_responses=data.get("favorite_responses", []),
            response_history=data.get("response_history", []),
        )
        return profile


class PersonalizationManager:
    """Управляет персонализацией для пользователей."""
    
    def __init__(self, db: dict[str, Any] | None = None) -> None:
        self.db = db or {}
        self.profiles: dict[str, UserProfile] = {}
        self._load_profiles()
    
    def _load_profiles(self) -> None:
        """Загружает профили из базы данных."""
        profiles_data = self.db.get("user_profiles", {})
        for user_id, profile_data in profiles_data.items():
            try:
                self.profiles[user_id] = UserProfile.from_dict(profile_data)
            except Exception as e:
                logger.warning(f"Ошибка загрузки профиля {user_id}: {e}")
    
    def get_profile(self, user_id: str) -> UserProfile:
        """Получает или создает профиль пользователя."""
        if user_id not in self.profiles:
            self.profiles[user_id] = UserProfile(user_id=user_id)
        return self.profiles[user_id]
    
    def update_interaction(self, user_id: str, question: str, answer: str, liked: bool | None = None) -> None:
        """Обновляет профиль пользователя на основе взаимодействия."""
        profile = self.get_profile(user_id)
        profile.interaction_count += 1
        profile.last_interaction = time.time()
        
        # Сохраняем историю
        profile.response_history.append({
            "question": question,
            "answer": answer,
            "liked": liked,
            "timestamp": time.time(),
        })
        
        # Ограничиваем историю
        if len(profile.response_history) > 1000:
            profile.response_history = profile.response_history[-1000:]
        
        # Если ответ понравился, добавляем в избранное
        if liked is True and answer not in profile.favorite_responses:
            profile.favorite_responses.append(answer)
            if len(profile.favorite_responses) > 20:
                profile.favorite_responses = profile.favorite_responses[-20:]
        
        # Анализируем темы интересов
        self._update_interests(profile, question, answer)
        
        # Анализируем предпочтения стиля
        self._update_style_preferences(profile, answer)
    
    def _update_interests(self, profile: UserProfile, question: str, answer: str) -> None:
        """Обновляет темы интересов пользователя."""
        # Извлекаем ключевые слова из вопроса
        question_tokens = normalize_text(question, remove_stopwords=True)
        
        # Добавляем в интересы часто задаваемые темы
        if len(question_tokens) > 0:
            # Берем первые 3 слова как тему
            topic = " ".join(question_tokens[:3])
            if topic not in profile.topics_of_interest:
                profile.topics_of_interest.append(topic)
                # Ограничиваем до 10 тем
                if len(profile.topics_of_interest) > 10:
                    profile.topics_of_interest = profile.topics_of_interest[-10:]
    
    def _update_style_preferences(self, profile: UserProfile, answer: str) -> None:
        """Обновляет предпочтения стиля на основе ответов."""
        # Анализируем длину ответов, которые пользователь предпочитает
        answer_length = len(answer.split())
        
        if answer_length < 10:
            preferred = "short"
        elif answer_length < 30:
            preferred = "medium"
        else:
            preferred = "long"
        
        # Обновляем предпочтение на основе большинства
        length_counts = Counter()
        for entry in profile.response_history[-20:]:  # Последние 20 ответов
            if entry.get("liked") is True:
                answer_text = entry.get("answer", "")
                length = len(answer_text.split())
                if length < 10:
                    length_counts["short"] += 1
                elif length < 30:
                    length_counts["medium"] += 1
                else:
                    length_counts["long"] += 1
        
        if length_counts:
            profile.preferred_length = length_counts.most_common(1)[0][0]
    
    def adapt_answer(self, user_id: str, answer: str) -> str:
        """
        Адаптирует ответ под предпочтения пользователя.
        
        Args:
            user_id: ID пользователя
            answer: Исходный ответ
        
        Returns:
            Адаптированный ответ
        """
        profile = self.get_profile(user_id)
        
        # Адаптируем длину
        answer = self._adapt_length(answer, profile.preferred_length)
        
        # Адаптируем стиль
        answer = self._adapt_style(answer, profile.preferred_style)
        
        return answer
    
    def _adapt_length(self, answer: str, preferred_length: str) -> str:
        """Адаптирует длину ответа."""
        words = answer.split()
        current_length = len(words)
        
        if preferred_length == "short" and current_length > 15:
            # Сокращаем ответ
            return " ".join(words[:15]) + "..."
        elif preferred_length == "long" and current_length < 20:
            # Можно расширить, но пока просто возвращаем как есть
            pass
        
        return answer
    
    def _adapt_style(self, answer: str, preferred_style: str) -> str:
        """Адаптирует стиль ответа."""
        if preferred_style == "formal":
            # Более формальный стиль
            if not answer.startswith(("Уважаемый", "Добрый день")):
                answer = answer.replace("ты", "Вы").replace("Ты", "Вы")
        elif preferred_style == "casual":
            # Более неформальный стиль
            if "Вы" in answer:
                answer = answer.replace("Вы", "ты").replace("вы", "ты")
        elif preferred_style == "friendly":
            # Более дружелюбный стиль
            if not any(word in answer for word in ["Привет", "Здравствуй", "Добро пожаловать"]):
                if answer and not answer[0].isupper():
                    answer = "Привет! " + answer
        
        return answer
    
    def get_personalized_suggestions(self, user_id: str, question: str, max_suggestions: int = 3) -> list[str]:
        """
        Возвращает персонализированные предложения на основе истории пользователя.
        
        Args:
            user_id: ID пользователя
            question: Текущий вопрос
            max_suggestions: Максимальное количество предложений
        
        Returns:
            Список предложений
        """
        profile = self.get_profile(user_id)
        suggestions = []
        
        # Предлагаем вопросы из истории, похожие на текущий
        question_tokens = set(normalize_text(question, remove_stopwords=True))
        
        for entry in profile.response_history[-50:]:
            hist_question = entry.get("question", "")
            if not hist_question or hist_question.lower() == question.lower():
                continue
            
            hist_tokens = set(normalize_text(hist_question, remove_stopwords=True))
            similarity = len(question_tokens & hist_tokens) / len(question_tokens | hist_tokens) if (question_tokens | hist_tokens) else 0
            
            if similarity > 0.3:
                suggestions.append(hist_question)
                if len(suggestions) >= max_suggestions:
                    break
        
        return suggestions
    
    def save_profiles(self) -> None:
        """Сохраняет профили в базу данных."""
        profiles_data = {}
        for user_id, profile in self.profiles.items():
            profiles_data[user_id] = profile.to_dict()
        self.db["user_profiles"] = profiles_data
        logger.info(f"Сохранено {len(profiles_data)} профилей пользователей")

