"""Управление пользователями и их данными."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from gntx.config import DATA_DIR

try:
    from gntx.style_adapter import UserStyle
except ImportError:
    UserStyle = None

logger = logging.getLogger("GenTextAI.UserManager")

USERS_DIR = DATA_DIR / "users"
USERS_INDEX_FILE = DATA_DIR / "users_index.json"


@dataclass
class UserData:
    """Данные пользователя."""

    user_id: str
    created_at: float
    last_seen: float
    total_queries: int = 0
    total_interactions: int = 0
    dialogue_history: list[dict[str, Any]] = field(default_factory=list)
    context_memory: list[dict[str, Any]] = field(default_factory=list)  # Важные факты о пользователе
    preferences: dict[str, Any] = field(default_factory=dict)
    feedback_history: list[dict[str, Any]] = field(default_factory=list)  # История оценок ответов
    user_style: dict[str, Any] | None = None  # Стиль общения пользователя
    
    def to_dict(self) -> dict[str, Any]:
        """Преобразует в словарь для сохранения."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserData:
        """Создает из словаря."""
        return cls(**data)
    
    def add_dialogue(self, question: str, answer: str, source: str) -> None:
        """Добавляет диалог в историю."""
        self.dialogue_history.append({
            "question": question,
            "answer": answer,
            "source": source,
            "timestamp": time.time(),
        })
        # Ограничиваем историю последними 500 записями
        if len(self.dialogue_history) > 500:
            self.dialogue_history = self.dialogue_history[-500:]
    
    def add_context_memory(self, key: str, value: str) -> None:
        """Добавляет важный факт в память контекста."""
        # Проверяем, нет ли уже такого факта
        for memory in self.context_memory:
            if memory.get("key") == key:
                memory["value"] = value
                memory["updated_at"] = time.time()
                return
        
        # Добавляем новый факт
        self.context_memory.append({
            "key": key,
            "value": value,
            "created_at": time.time(),
            "updated_at": time.time(),
        })
        # Ограничиваем память последними 100 фактами
        if len(self.context_memory) > 100:
            self.context_memory = sorted(
                self.context_memory,
                key=lambda x: x.get("updated_at", 0),
                reverse=True
            )[:100]
    
    def get_context_memory(self, key: str | None = None) -> str | dict[str, Any] | None:
        """Получает факт из памяти контекста."""
        if key is None:
            # Возвращаем все факты как строку
            if not self.context_memory:
                return None
            facts = [f"{m['key']}: {m['value']}" for m in self.context_memory]
            return "\n".join(facts)
        
        for memory in self.context_memory:
            if memory.get("key") == key:
                return memory.get("value")
        return None
    
    def update_activity(self) -> None:
        """Обновляет активность пользователя."""
        self.last_seen = time.time()
        self.total_queries += 1
    
    def add_feedback(self, answer: str, pattern_name: str | None, liked: bool) -> None:
        """
        Добавляет оценку ответа в историю пользователя.
        
        Args:
            answer: Текст ответа
            pattern_name: Имя паттерна (опционально)
            liked: True для лайка, False для дизлайка
        """
        self.feedback_history.append({
            "answer": answer,
            "pattern_name": pattern_name,
            "liked": liked,
            "timestamp": time.time(),
        })
        # Ограничиваем историю последними 1000 оценками
        if len(self.feedback_history) > 1000:
            self.feedback_history = self.feedback_history[-1000:]


class UserManager:
    """Управляет пользователями и их данными."""
    
    def __init__(self) -> None:
        self.users_dir = USERS_DIR
        self.users_dir.mkdir(parents=True, exist_ok=True)
        self._users_cache: dict[str, UserData] = {}
        self._load_index()
    
    def _load_index(self) -> None:
        """Загружает индекс пользователей."""
        if USERS_INDEX_FILE.exists():
            try:
                with USERS_INDEX_FILE.open("r", encoding="utf-8") as f:
                    self._index = json.load(f)
            except Exception as e:
                logger.warning(f"Ошибка загрузки индекса пользователей: {e}")
                self._index = {}
        else:
            self._index = {}
    
    def _save_index(self) -> None:
        """Сохраняет индекс пользователей."""
        try:
            with USERS_INDEX_FILE.open("w", encoding="utf-8") as f:
                json.dump(self._index, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Ошибка сохранения индекса пользователей: {e}")
    
    def _get_user_file(self, user_id: str) -> Path:
        """Возвращает путь к файлу пользователя."""
        return self.users_dir / f"{user_id}.json"
    
    def get_user(self, user_id: str, create_if_missing: bool = True) -> UserData:
        """
        Получает данные пользователя.
        
        Args:
            user_id: ID пользователя
            create_if_missing: Создать пользователя, если его нет
        
        Returns:
            Данные пользователя
        """
        # Проверяем кэш
        if user_id in self._users_cache:
            return self._users_cache[user_id]
        
        user_file = self._get_user_file(user_id)
        
        # Загружаем из файла
        if user_file.exists():
            try:
                with user_file.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                    user_data = UserData.from_dict(data)
                    self._users_cache[user_id] = user_data
                    logger.debug(f"Загружен пользователь {user_id}")
                    return user_data
            except Exception as e:
                logger.warning(f"Ошибка загрузки пользователя {user_id}: {e}")
        
        # Создаем нового пользователя
        if create_if_missing:
            user_data = UserData(
                user_id=user_id,
                created_at=time.time(),
                last_seen=time.time(),
            )
            self._users_cache[user_id] = user_data
            self.save_user(user_id)
            logger.info(f"Создан новый пользователь {user_id}")
            return user_data
        
        raise ValueError(f"Пользователь {user_id} не найден")
    
    def save_user(self, user_id: str) -> None:
        """Сохраняет данные пользователя."""
        if user_id not in self._users_cache:
            return
        
        user_data = self._users_cache[user_id]
        user_file = self._get_user_file(user_id)
        
        try:
            with user_file.open("w", encoding="utf-8") as f:
                json.dump(user_data.to_dict(), f, ensure_ascii=False, indent=2)
            
            # Обновляем индекс
            self._index[user_id] = {
                "created_at": user_data.created_at,
                "last_seen": user_data.last_seen,
                "total_queries": user_data.total_queries,
                "total_interactions": user_data.total_interactions,
            }
            self._save_index()
            
            logger.debug(f"Сохранен пользователь {user_id}")
        except Exception as e:
            logger.error(f"Ошибка сохранения пользователя {user_id}: {e}")
    
    def save_all_users(self) -> None:
        """Сохраняет всех пользователей из кэша."""
        for user_id in self._users_cache:
            self.save_user(user_id)
        logger.info(f"Сохранено {len(self._users_cache)} пользователей")
    
    def add_dialogue(self, user_id: str, question: str, answer: str, source: str) -> None:
        """Добавляет диалог в историю пользователя."""
        user_data = self.get_user(user_id)
        user_data.add_dialogue(question, answer, source)
        user_data.update_activity()
        self.save_user(user_id)
    
    def add_context_memory(self, user_id: str, key: str, value: str) -> None:
        """Добавляет важный факт в память пользователя."""
        user_data = self.get_user(user_id)
        user_data.add_context_memory(key, value)
        self.save_user(user_id)
    
    def get_context_memory(self, user_id: str, key: str | None = None) -> str | dict[str, Any] | None:
        """Получает память контекста пользователя."""
        try:
            user_data = self.get_user(user_id, create_if_missing=False)
        except ValueError:
            return None
        return user_data.get_context_memory(key)
    
    def get_user_history(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Получает историю диалогов пользователя."""
        try:
            user_data = self.get_user(user_id, create_if_missing=False)
        except ValueError:
            return []
        return user_data.dialogue_history[-limit:]
    
    def get_user_stats(self, user_id: str) -> dict[str, Any] | None:
        """Получает статистику пользователя."""
        try:
            user_data = self.get_user(user_id, create_if_missing=False)
        except ValueError:
            return None
        
        return {
            "user_id": user_data.user_id,
            "created_at": user_data.created_at,
            "last_seen": user_data.last_seen,
            "total_queries": user_data.total_queries,
            "total_interactions": user_data.total_interactions,
            "dialogue_count": len(user_data.dialogue_history),
            "context_memory_count": len(user_data.context_memory),
        }
    
    def extract_user_info(self, user_id: str, question: str, answer: str) -> None:
        """
        Извлекает информацию о пользователе из диалога и сохраняет в память.
        
        Args:
            user_id: ID пользователя
            question: Вопрос пользователя
            answer: Ответ бота
        """
        import re
        question_lower = question.lower()
        question_clean = question.strip()
        
        # Извлекаем имя - различные паттерны
        name_patterns = [
            r"меня\s+зовут\s+([А-Яа-яA-Za-z]+)",
            r"мое\s+имя\s+([А-Яа-яA-Za-z]+)",
            r"я\s+([А-Яа-яA-Za-z]+)",  # "я Александр"
            r"зовут\s+([А-Яа-яA-Za-z]+)",
            r"я\s+—\s+([А-Яа-яA-Za-z]+)",
            r"я\s+-\s+([А-Яа-яA-Za-z]+)",
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, question_clean, re.IGNORECASE)
            if match:
                name = match.group(1).strip(".,!?")
                # Проверяем, что это похоже на имя (не слишком короткое, не стоп-слово)
                if len(name) >= 2 and name.lower() not in ["я", "ты", "он", "она", "мы", "вы", "они"]:
                    self.add_context_memory(user_id, "имя", name)
                    logger.info(f"Запомнено имя пользователя {user_id}: {name}")
                    break
        
        # Извлекаем профессию
        professions = ["программист", "разработчик", "студент", "учитель", "дизайнер", "инженер", "врач", "юрист"]
        for profession in professions:
            if profession in question_lower:
                self.add_context_memory(user_id, "профессия", profession)
                logger.debug(f"Запомнена профессия пользователя {user_id}: {profession}")
                break
        
        # Извлекаем возраст (если упоминается)
        age_pattern = r"мне\s+(\d+)\s+лет"
        age_match = re.search(age_pattern, question_lower)
        if age_match:
            age = age_match.group(1)
            self.add_context_memory(user_id, "возраст", age)
            logger.debug(f"Запомнен возраст пользователя {user_id}: {age}")
        
        # Извлекаем город (если упоминается)
        city_patterns = [
            r"я\s+из\s+([А-Яа-я]+)",
            r"живу\s+в\s+([А-Яа-я]+)",
            r"город\s+([А-Яа-я]+)",
        ]
        for pattern in city_patterns:
            match = re.search(pattern, question_lower)
            if match:
                city = match.group(1).strip(".,!?")
                if len(city) >= 3:
                    self.add_context_memory(user_id, "город", city)
                    logger.debug(f"Запомнен город пользователя {user_id}: {city}")
                    break
    
    def get_user_context_summary(self, user_id: str) -> str:
        """
        Возвращает краткое резюме контекста пользователя для использования в диалоге.
        
        Args:
            user_id: ID пользователя
        
        Returns:
            Строка с контекстом пользователя
        """
        try:
            user_data = self.get_user(user_id, create_if_missing=False)
        except ValueError:
            return ""
        
        if not user_data.context_memory:
            return ""
        
        facts = []
        for memory in user_data.context_memory:
            key = memory.get("key", "")
            value = memory.get("value", "")
            if key and value:
                facts.append(f"{key}: {value}")
        
        if facts:
            return "Контекст пользователя: " + "; ".join(facts)
        return ""
    
    def add_user_feedback(self, user_id: str, answer: str, pattern_name: str | None, liked: bool) -> None:
        """
        Добавляет оценку ответа для пользователя.

        Args:
            user_id: ID пользователя
            answer: Текст ответа
            pattern_name: Имя паттерна (опционально)
            liked: True для лайка, False для дизлайка
        """
        user_data = self.get_user(user_id, create_if_missing=True)
        user_data.add_feedback(answer, pattern_name, liked)
        self.save_user(user_id)
        logger.debug(f"Добавлена оценка пользователя {user_id}: {'лайк' if liked else 'дизлайк'}")

    def get_user_style(self, user_id: str) -> dict[str, Any] | None:
        """
        Получает стиль общения пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            Словарь со стилем или None
        """
        try:
            user_data = self.get_user(user_id, create_if_missing=False)
            return user_data.user_style
        except ValueError:
            return None

    def update_user_style(self, user_id: str, style_data: dict[str, Any]) -> None:
        """
        Обновляет стиль общения пользователя.

        Args:
            user_id: ID пользователя
            style_data: Данные стиля
        """
        user_data = self.get_user(user_id, create_if_missing=True)
        user_data.user_style = style_data
        self.save_user(user_id)
        logger.debug(f"Обновлен стиль пользователя {user_id}")

