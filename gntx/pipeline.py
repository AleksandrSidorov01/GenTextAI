"""Высокоуровневый пайплайн GenTextAI."""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable, Optional

from . import memory, retrieval, storage
from .clustering import TopicCluster, build_clusters_from_db, find_similar_clusters, get_related_questions
from .context import DialogueContext, adapt_tone_to_sentiment, analyze_sentiment
from .generator import BaseLLMGenerator, GenerationConfig, create_generator
from .learning import cleanup_old_patterns, find_questions_for_improvement, get_quality_metrics
from .personalization import PersonalizationManager
from .ranking import is_simple_question
from .rag.index import RetrievedChunk, SentenceTransformerRetriever
from .user_manager import UserManager
from .auto_maintenance import AutoMaintenance
from .web_search import WebSearcher, create_web_searcher
from .intent_recognition import IntentRecognizer, create_intent_recognizer
from .learning_improvement import LearningImprovement, create_learning_improvement
from .enhancements import (
    AnswerCache,
    adapt_answer_to_time,
    evaluate_answer_quality,
    generate_clarifying_questions,
    get_time_context,
)

# Новые модули для улучшений
try:
    from .smart_recall import SmartRecall
except ImportError:
    SmartRecall = None

try:
    from .style_adapter import StyleAdapter, UserStyle
except ImportError:
    StyleAdapter = None
    UserStyle = None

try:
    from .proactive_learning import ProactiveLearning
except ImportError:
    ProactiveLearning = None

logger = logging.getLogger("GenTextAI.Pipeline")


class GenTextAI:
    """Инкапсулирует основные шаги работы бота."""

    def __init__(
        self,
        db: dict[str, Any] | None = None,
        retriever: Optional[SentenceTransformerRetriever] = None,
        generator: Optional[BaseLLMGenerator] = None,
        use_generation: bool = True,
        context: Optional[DialogueContext] = None,
        use_sentiment: bool = True,
        use_clustering: bool = True,
        use_personalization: bool = True,
        user_id: str | None = None,
        use_web_search: bool = True,
        use_intent_recognition: bool = True,
    ):
        self.db = db or storage.load_db()
        self.fallback_answers: list[str] = [
            "Я пока не знаю, что ответить. Расскажи подробнее.",
            "Интересно! Записал твои слова, попробую учесть в будущем.",
            "Спасибо за сообщение. Возможно, позже я смогу ответить точнее.",
        ]
        self.retriever = retriever
        self.generator = generator
        self.use_generation = use_generation and generator is not None
        self.context = context or DialogueContext()
        self.use_sentiment = use_sentiment
        self.use_clustering = use_clustering
        self.use_personalization = use_personalization
        self.user_id = user_id
        self.personalization = PersonalizationManager(self.db) if use_personalization else None
        self.user_manager = UserManager() if user_id else None
        self._clusters: list[TopicCluster] | None = None
        self.cache = AnswerCache(max_size=1000, ttl=3600)  # Кэш на 1 час
        self.use_time_context = True  # Использовать временной контекст
        self.use_cache = True  # Использовать кэширование
        self.auto_maintenance = AutoMaintenance(self.db)
        self.auto_maintenance_enabled = True  # Автоматическое обслуживание включено
        self.use_web_search = use_web_search
        self.web_searcher = create_web_searcher(enabled=use_web_search) if use_web_search else None
        self.use_intent_recognition = use_intent_recognition
        self.intent_recognizer = create_intent_recognizer() if use_intent_recognition else None
        self.learning_improvement = create_learning_improvement(self.db)

        # Новые улучшения
        self.smart_recall = SmartRecall() if SmartRecall and user_id else None
        self.style_adapter = StyleAdapter() if StyleAdapter and user_id else None
        self.proactive_learning = ProactiveLearning(self.db) if ProactiveLearning else None

    def process(self, user_input: str) -> retrieval.CandidateAnswer:
        # Автоматическое обслуживание (если нужно)
        if self.auto_maintenance_enabled and self.auto_maintenance.should_run_maintenance():
            try:
                self.auto_maintenance.run_full_maintenance()
                self.auto_maintenance.auto_improve()
                self.save()  # Сохраняем результаты обслуживания
                logger.info("Автоматическое обслуживание выполнено")
            except Exception as e:
                logger.warning(f"Ошибка при автоматическом обслуживании: {e}")
        
        # Проверяем кэш
        if self.use_cache:
            user_context_key = ""
            if self.user_manager and self.user_id:
                user_context_key = self.user_manager.get_user_context_summary(self.user_id) or ""
            
            cached = self.cache.get(user_input, user_context_key)
            if cached:
                logger.info(f"Использован кэшированный ответ для: {user_input[:50]}")
                return retrieval.CandidateAnswer(
                    score=cached.confidence * 1.5,
                    answer=cached.answer,
                    source=f"cached:{cached.source}",
                    confidence=cached.confidence,
                )
        
        # Распознаем намерение пользователя
        intent = None
        if self.use_intent_recognition and self.intent_recognizer:
            intent = self.intent_recognizer.recognize(user_input)
            logger.debug(f"Распознано намерение: {intent.type} (confidence: {intent.confidence:.2f})")
        
        # Получаем временной контекст
        time_context = get_time_context() if self.use_time_context else {}
        
        # Загружаем контекст пользователя, если доступен
        user_context_summary = ""
        user_style = None
        recalled_context = ""
        if self.user_manager and self.user_id:
            user_context_summary = self.user_manager.get_user_context_summary(self.user_id)

            # Анализируем стиль пользователя
            if self.style_adapter and StyleAdapter:
                style_data = self.user_manager.get_user_style(self.user_id)
                if style_data:
                    # Восстанавливаем UserStyle из словаря
                    from dataclasses import asdict, fields
                    user_style = UserStyle(**style_data)
                else:
                    user_style = UserStyle()

                # Обновляем стиль на основе нового сообщения
                user_style = self.style_adapter.analyze_user_message(user_input, user_style)
                self.user_manager.update_user_style(self.user_id, asdict(user_style) if hasattr(user_style, '__dict__') else user_style.__dict__)

            # Умный recall релевантных прошлых диалогов
            if self.smart_recall:
                user_history = self.user_manager.get_user_history(self.user_id, limit=100)
                if user_history and self.smart_recall.should_recall(user_input, len(self.context.messages)):
                    recalled = self.smart_recall.find_relevant_history(
                        user_input,
                        user_history,
                        exclude_recent_n=len(self.context.messages) // 2
                    )
                    if recalled:
                        recalled_context = self.smart_recall.format_recalls_for_context(recalled)
                        logger.info(f"Добавлен recalled контекст: {len(recalled)} диалогов")

            # Загружаем последние диалоги пользователя в контекст только если контекст пуст
            if len(self.context.messages) == 0:
                user_history = self.user_manager.get_user_history(self.user_id, limit=3)
                if user_history:
                    # Добавляем историю в контекст диалога
                    for entry in user_history:
                        self.context.add_user_message(entry.get("question", ""))
                        self.context.add_assistant_message(entry.get("answer", ""))
        
        # Обрабатываем специальные намерения (команды, приветствия, прощания)
        if intent:
            # Команды обрабатываем сразу
            if intent.type == "command":
                command_result = self._handle_command(intent, user_input)
                if command_result:
                    return command_result
            
            # Приветствия и прощания - специальные ответы
            elif intent.type == "greeting":
                greeting_answer = self._handle_greeting(intent, time_context)
                if greeting_answer:
                    return retrieval.CandidateAnswer(
                        score=2.0,
                        answer=greeting_answer,
                        source="intent_greeting",
                        confidence=1.0,
                    )
            
            elif intent.type == "farewell":
                farewell_answer = self._handle_farewell(intent)
                if farewell_answer:
                    return retrieval.CandidateAnswer(
                        score=2.0,
                        answer=farewell_answer,
                        source="intent_farewell",
                        confidence=1.0,
                    )
        
        # Определяем, является ли вопрос простым
        is_simple = is_simple_question(user_input)
        
        # Используем намерение для улучшения определения простоты
        if intent and intent.type == "question":
            # Вопросы всегда считаем сложными для лучшего контекста
            is_simple = False
        
        # Для простых вопросов не используем контекст - ищем точное совпадение
        if not is_simple:
            # Добавляем сообщение пользователя в контекст только для сложных вопросов
            self.context.add_user_message(user_input)
        
        # Эмоциональный анализ
        sentiment = analyze_sentiment(user_input) if self.use_sentiment else {}
        
        # Для простых вопросов используем оригинальный запрос без контекста
        # Для сложных - обогащаем контекстом
        if is_simple:
            search_query = user_input
            use_context_for_generation = False
        else:
            search_query = self._enrich_query_with_context(user_input)
            use_context_for_generation = True
        
        external_candidates = self._retriever_candidates(search_query)
        
        # Если есть генератор и RAG контекст, генерируем ответ
        generated_candidate = None
        if self.use_generation and external_candidates:
            rag_context = self._build_rag_context(external_candidates)
            
            # Для простых вопросов не используем историю диалога
            if use_context_for_generation:
                dialogue_history = self.context.get_recent_context(last_n=3)
                context_parts = [rag_context]
                if dialogue_history:
                    context_parts.append(f"История диалога:\n{dialogue_history}")
                if user_context_summary:
                    context_parts.append(user_context_summary)
                # Добавляем recalled контекст из прошлых диалогов
                if recalled_context:
                    context_parts.append(recalled_context)
                full_context = "\n\n".join(context_parts)
            else:
                # Даже для простых вопросов используем контекст пользователя, если есть
                context_parts = []
                if rag_context:
                    context_parts.append(rag_context)
                if user_context_summary:
                    context_parts.append(user_context_summary)
                if recalled_context:
                    context_parts.append(recalled_context)
                full_context = "\n\n".join(context_parts) if context_parts else ""
            
            if full_context:
                try:
                    generated_text = self.generator.generate(user_input, context=full_context)
                    # Вычисляем confidence на основе качества RAG-контекста
                    # Чем больше релевантных чанков, тем выше confidence
                    rag_quality = min(len(external_candidates) / 3.0, 1.0)  # Нормализуем до 1.0
                    confidence = 0.7 + (rag_quality * 0.3)  # От 0.7 до 1.0
                    
                    generated_candidate = retrieval.CandidateAnswer(
                        score=1.5,  # Высокий приоритет для сгенерированных ответов
                        answer=generated_text,
                        source="llm_generated",
                        confidence=confidence,
                    )
                    logger.info(f"Сгенерирован ответ с помощью LLM (confidence: {confidence:.2f})")
                except Exception as e:
                    logger.warning(f"Ошибка генерации ответа: {e}, используем обычный retrieval")
        
        # Объединяем кандидаты: сгенерированный ответ имеет приоритет
        all_candidates = external_candidates.copy()
        if generated_candidate:
            all_candidates.insert(0, generated_candidate)  # Добавляем в начало для приоритета
        
        # Обрабатываем специальные вопросы о пользователе
        user_identity_question = self._is_identity_question(user_input)
        if user_identity_question and self.user_manager and self.user_id:
            identity_answer = self._generate_identity_answer(user_input)
            if identity_answer:
                candidate = retrieval.CandidateAnswer(
                    score=2.0,
                    answer=identity_answer,
                    source="user_memory",
                    confidence=1.0,
                )
            else:
                # Используем обычный поиск
                candidate = retrieval.choose_answer(
                    self.db,
                    user_input,
                    fallback_answers=self.fallback_answers,
                    external_candidates=all_candidates,
                    use_smart_ranking=True,
                    min_confidence=0.4 if is_simple else 0.3,
                    use_deep_analysis=True,
                )
        else:
            # Используем глубокий анализ и более строгие пороги для лучшей точности
            candidate = retrieval.choose_answer(
                self.db,
                user_input,
                fallback_answers=self.fallback_answers,
                external_candidates=all_candidates,
                use_smart_ranking=True,
                min_confidence=0.4 if is_simple else 0.3,  # Для простых вопросов требуем более высокую уверенность
                use_deep_analysis=True,  # Используем глубокий анализ для более точного поиска
            )
        
        # Если confidence низкий или источник fallback, пробуем найти информацию в интернете
        original_source = candidate.source
        original_confidence = candidate.confidence
        
        if self.use_web_search and self.web_searcher:
            should_search = (
                candidate.confidence < 0.4 or  # Низкая уверенность
                candidate.source == "fallback" or  # Fallback ответ
                (candidate.confidence < 0.5 and len(candidate.answer.strip()) < 50)  # Короткий ответ с низкой уверенностью
            )
            
            if should_search:
                try:
                    logger.info(f"🔍 Веб-поиск для: '{user_input[:50]}...' (confidence: {candidate.confidence:.2f}, source: {candidate.source})")
                    web_results = self.web_searcher.search(user_input, max_results=5)
                    logger.info(f"Найдено результатов веб-поиска: {len(web_results)}")
                    
                    if web_results:
                        # Форматируем результаты для использования
                        web_context = self.web_searcher.format_search_results(web_results, max_length=400)
                        logger.debug(f"Веб-контекст: {web_context[:100]}...")
                        
                        if web_context:
                            web_answer_used = False
                            
                            # Пробуем сгенерировать ответ на основе веб-результатов
                            if self.use_generation and self.generator:
                                try:
                                    web_answer = self.generator.generate(
                                        user_input,
                                        context=f"Информация из интернета:\n{web_context}\n\nВопрос: {user_input}\n\nОтвет:"
                                    )
                                    if web_answer and len(web_answer.strip()) > 10:
                                        candidate.answer = web_answer.strip()
                                        candidate.source = "web_search_llm"
                                        candidate.confidence = 0.65
                                        candidate.score = 1.3
                                        web_answer_used = True
                                        logger.info(f"✅ Ответ сгенерирован на основе веб-поиска: {web_answer[:50]}...")
                                except Exception as e:
                                    logger.debug(f"Ошибка генерации на основе веб-поиска: {e}")
                            
                            # Если генерация не удалась или недоступна, используем первый результат
                            if not web_answer_used:
                                first_result = web_results[0]
                                snippet = first_result.get("snippet", "").strip()
                                title = first_result.get("title", "").strip()
                                
                                if snippet:
                                    if title:
                                        candidate.answer = f"{title}\n\n{snippet}"
                                    else:
                                        candidate.answer = snippet
                                    
                                    # Ограничиваем длину ответа
                                    if len(candidate.answer) > 500:
                                        candidate.answer = candidate.answer[:500] + "..."
                                    
                                    candidate.source = "web_search"
                                    candidate.confidence = 0.55
                                    candidate.score = 1.1
                                    logger.info(f"✅ Использован результат веб-поиска: {candidate.answer[:50]}...")
                                else:
                                    logger.warning("Веб-результаты найдены, но snippet пустой")
                    else:
                        logger.info("Веб-поиск не вернул результатов")
                except Exception as e:
                    logger.warning(f"❌ Ошибка веб-поиска: {e}", exc_info=True)
        
        # Адаптируем ответ на основе намерения
        if intent and self.intent_recognizer:
            candidate.answer = self.intent_recognizer.adapt_response_to_intent(candidate.answer, intent)
        
        # Адаптируем тон ответа на основе эмоционального анализа
        if self.use_sentiment and sentiment:
            candidate.answer = adapt_tone_to_sentiment(candidate.answer, sentiment)
        
        # Персонализация ответа
        if self.use_personalization and self.personalization and self.user_id:
            candidate.answer = self.personalization.adapt_answer(self.user_id, candidate.answer)

        # Адаптация стиля ответа под пользователя
        if self.style_adapter and user_style:
            candidate.answer = self.style_adapter.adapt_response(candidate.answer, user_style)
            logger.debug(f"Ответ адаптирован под стиль пользователя: {self.style_adapter.get_style_description(user_style)}")

        # Адаптация к временному контексту
        if self.use_time_context and time_context:
            candidate.answer = adapt_answer_to_time(candidate.answer, time_context)
        
        # Оценка качества ответа
        quality_metrics = evaluate_answer_quality(candidate.answer, user_input)
        if quality_metrics["overall_score"] < 0.5:
            logger.warning(f"Низкое качество ответа: {quality_metrics['overall_score']:.2f}")
        
        # Сохраняем в кэш (только если уверенность высокая)
        if self.use_cache and candidate.confidence >= 0.5:
            user_context_key = user_context_summary or ""
            self.cache.set(
                user_input,
                candidate.answer,
                candidate.source,
                candidate.confidence,
                user_context_key,
            )
        
        # Добавляем ответ в контекст (для простых вопросов добавляем только после обработки)
        if is_simple:
            self.context.add_user_message(user_input)
        self.context.add_assistant_message(candidate.answer)
        
        # Умное управление контекстом: сжимаем и забываем неважное
        self.context.compress_if_needed()
        self.context.smart_forget()
        
        memory.remember_conversation(self.db, user_input, candidate.answer)
        
        # Обучение на основе контекста
        if len(self.context.messages) > 1:
            context_text = self.context.get_recent_context(last_n=3)
            if context_text:
                # Определяем успешность ответа на основе confidence
                success = candidate.confidence >= 0.5
                self.learning_improvement.learn_from_context(
                    user_input,
                    candidate.answer,
                    context_text,
                    success=success,
                )
        
        # Сохраняем диалог в историю пользователя
        if self.user_manager and self.user_id:
            self.user_manager.add_dialogue(self.user_id, user_input, candidate.answer, candidate.source)
            # Извлекаем информацию о пользователе из диалога
            self.user_manager.extract_user_info(self.user_id, user_input, candidate.answer)
        
        # Обновляем профиль пользователя
        if self.use_personalization and self.personalization and self.user_id:
            self.personalization.update_interaction(self.user_id, user_input, candidate.answer)

        # Проактивное обучение - записываем взаимодействие
        if self.proactive_learning:
            self.proactive_learning.record_interaction(
                question=user_input,
                answer=candidate.answer,
                confidence=candidate.confidence,
            )

        return candidate
    
    def _is_identity_question(self, user_input: str) -> bool:
        """Определяет, является ли вопрос о личности пользователя."""
        question_lower = user_input.lower().strip()
        identity_keywords = ["кто я", "кто ты", "кто такой", "что ты знаешь обо мне", "что ты помнишь"]
        return any(keyword in question_lower for keyword in identity_keywords)
    
    def _generate_identity_answer(self, user_input: str) -> str | None:
        """
        Генерирует ответ на вопрос о личности пользователя на основе памяти.
        
        Args:
            user_input: Вопрос пользователя
        
        Returns:
            Ответ или None, если информации недостаточно
        """
        if not self.user_manager or not self.user_id:
            return None
        
        question_lower = user_input.lower().strip()
        user_memory = self.user_manager.get_context_memory(self.user_id)
        
        if not user_memory:
            return None
        
        # Получаем конкретные факты
        name = self.user_manager.get_context_memory(self.user_id, "имя")
        profession = self.user_manager.get_context_memory(self.user_id, "профессия")
        age = self.user_manager.get_context_memory(self.user_id, "возраст")
        city = self.user_manager.get_context_memory(self.user_id, "город")
        
        # Формируем ответ
        facts = []
        if name:
            facts.append(f"Твое имя: {name}")
        if profession:
            facts.append(f"Твоя профессия: {profession}")
        if age:
            facts.append(f"Тебе {age} лет")
        if city:
            facts.append(f"Ты из города {city}")
        
        if not facts:
            return None
        
        # Определяем тип вопроса
        if "кто я" in question_lower or "кто ты" in question_lower:
            if name:
                return f"Ты {name}" + (f", {profession}" if profession else "") + "."
            elif profession:
                return f"Ты {profession}."
            else:
                return "Я помню о тебе: " + "; ".join(facts) + "."
        elif "что ты знаешь" in question_lower or "что ты помнишь" in question_lower:
            return "Я помню о тебе:\n" + "\n".join(f"• {fact}" for fact in facts)
        else:
            return "О тебе: " + "; ".join(facts) + "."
    
    def _handle_command(self, intent: Any, user_input: str) -> retrieval.CandidateAnswer | None:
        """
        Обрабатывает команды пользователя.
        
        Args:
            intent: Распознанное намерение
            user_input: Текст пользователя
        
        Returns:
            Ответ на команду или None
        """
        text_lower = user_input.lower()
        entities = intent.entities
        
        # Команда "запомни" или "сохрани"
        if any(word in text_lower for word in ["запомни", "сохрани", "запиши", "добавь"]):
            object_text = entities.get("object", "")
            if object_text:
                # Сохраняем в память пользователя
                if self.user_manager and self.user_id:
                    # Извлекаем ключ и значение
                    parts = object_text.split(":", 1)
                    if len(parts) == 2:
                        key, value = parts[0].strip(), parts[1].strip()
                        self.user_manager.add_context_memory(self.user_id, key, value)
                        return retrieval.CandidateAnswer(
                            score=2.0,
                            answer=f"Запомнил: {key} = {value}",
                            source="command_memory",
                            confidence=1.0,
                        )
                    else:
                        # Сохраняем как общий факт
                        self.user_manager.add_context_memory(self.user_id, "факт", object_text)
                        return retrieval.CandidateAnswer(
                            score=2.0,
                            answer=f"Запомнил: {object_text}",
                            source="command_memory",
                            confidence=1.0,
                        )
        
        # Команда "сбрось" или "очисти"
        elif any(word in text_lower for word in ["сбрось", "очисти", "удали", "убери", "забудь"]):
            if "контекст" in text_lower or "историю" in text_lower:
                self.context.clear()
                return retrieval.CandidateAnswer(
                    score=2.0,
                    answer="Контекст диалога очищен",
                    source="command_clear",
                    confidence=1.0,
                )
            elif "кэш" in text_lower:
                self.cache.clear()
                return retrieval.CandidateAnswer(
                    score=2.0,
                    answer="Кэш очищен",
                    source="command_clear",
                    confidence=1.0,
                )
        
        return None
    
    def _handle_greeting(self, intent: Any, time_context: dict[str, Any]) -> str | None:
        """
        Обрабатывает приветствия.
        
        Args:
            intent: Распознанное намерение
            time_context: Временной контекст
        
        Returns:
            Приветствие или None
        """
        time_of_day = time_context.get("time_of_day", "")
        greetings = {
            "morning": "Доброе утро!",
            "afternoon": "Добрый день!",
            "evening": "Добрый вечер!",
            "night": "Доброй ночи!",
        }
        
        greeting = greetings.get(time_of_day, "Привет!")
        
        # Добавляем персонализацию
        if self.user_manager and self.user_id:
            name = self.user_manager.get_context_memory(self.user_id, "имя")
            if name:
                greeting = f"{greeting} {name}!"
        
        return greeting
    
    def _handle_farewell(self, intent: Any) -> str | None:
        """
        Обрабатывает прощания.
        
        Args:
            intent: Распознанное намерение
        
        Returns:
            Прощание или None
        """
        farewells = [
            "До встречи!",
            "До свидания!",
            "Увидимся!",
            "Всего доброго!",
            "Хорошего дня!",
        ]
        
        import random
        return random.choice(farewells)
    
    def _enrich_query_with_context(self, user_input: str) -> str:
        """Обогащает запрос контекстом диалога для лучшего поиска."""
        if len(self.context.messages) < 2:
            return user_input
        
        # Используем умное управление контекстом, если доступно
        if hasattr(self.context, 'get_recent_context'):
            recent_context = self.context.get_recent_context(last_n=5)
            if recent_context:
                # Извлекаем только вопросы пользователя из контекста
                lines = recent_context.split('\n')
                user_lines = [line.replace('User:', '').replace('user:', '').strip() 
                             for line in lines if 'user:' in line.lower() or 'User:' in line]
                if user_lines:
                    # Берем последние 2-3 вопроса
                    context_parts = user_lines[-3:]
                    if len(context_parts) > 1:
                        return f"{' '.join(context_parts[-2:])} {user_input}"
        
        # Fallback на старый метод
        recent = list(self.context.messages)[-3:]
        context_parts = [msg.content for msg in recent if msg.role == "user"]
        
        if len(context_parts) > 1:
            return f"{' '.join(context_parts[-2:])} {user_input}"
        
        return user_input

    def feedback(self, user_input: str, custom_answer: str, propagate: bool = True, liked: bool | None = None) -> int:
        """
        Сохраняет улучшенный ответ и применяет его к похожим вопросам.
        
        Args:
            user_input: Исходный вопрос
            custom_answer: Улучшенный ответ
            propagate: Применять ли семантическое распространение (по умолчанию True)
        
        Returns:
            Количество похожих вопросов, к которым применено улучшение
        """
        memory.remember_conversation(self.db, user_input, custom_answer, base_weight=1.8)
        self.db.setdefault("responses", [])
        self.db["responses"].append(
            {
                "name": "user_custom",
                "patterns": [user_input],
                "answers": [custom_answer],
                "weight": 1.2,
                "created_at": time.time(),  # Для автообслуживания
            }
        )
        # Адаптивное обучение: находим похожие паттерны и повышаем их вес
        self._adaptive_learning(user_input, custom_answer)
        
        # Семантическое распространение: применяем улучшение к похожим вопросам
        propagated_count = 0
        if propagate:
            propagated_count = self._semantic_propagation(user_input, custom_answer)
            if propagated_count > 0:
                logger.info(f"Улучшение применено к {propagated_count} похожим вопросам")
        
        # Обновляем профиль пользователя при фидбеке
        if self.use_personalization and self.personalization and self.user_id:
            self.personalization.update_interaction(self.user_id, user_input, custom_answer, liked=liked)
        
        # Автоматически создаем вариации вопросов из успешных ответов
        # (только если ответ понравился или был улучшен)
        if liked is not False:  # liked=True или liked=None (улучшение)
            try:
                variations = self.learning_improvement.create_question_variations(user_input, max_variations=3)
                if variations:
                    # Добавляем вариации к паттерну
                    for response in self.db.get("responses", []):
                        if user_input in response.get("patterns", []):
                            existing_patterns = response.get("patterns", [])
                            for var in variations:
                                if var.variation not in existing_patterns:
                                    existing_patterns.append(var.variation)
                            response["patterns"] = existing_patterns
                            logger.debug(f"Добавлены вариации вопроса для паттерна: {len(variations)} вариаций")
                            break
            except Exception as e:
                logger.warning(f"Ошибка при создании вариаций вопроса: {e}")
        
        return propagated_count
    
    def _adaptive_learning(self, user_input: str, preferred_answer: str) -> None:
        """Адаптивное обучение: улучшает веса похожих паттернов."""
        from gntx.ranking import normalize_text, cosine_similarity
        from collections import Counter
        
        user_tokens = Counter(normalize_text(user_input))
        
        for response in self.db.get("responses", []):
            patterns = response.get("patterns", [])
            for pattern in patterns:
                pattern_tokens = Counter(normalize_text(pattern))
                similarity = cosine_similarity(user_tokens, pattern_tokens)
                
                # Если паттерн похож (similarity > 0.5), немного повышаем вес
                if similarity > 0.5 and similarity < 0.95:  # Не трогаем точные совпадения
                    current_weight = response.get("weight", 1.0)
                    # Небольшое увеличение веса для похожих паттернов
                    response["weight"] = min(current_weight * 1.1, 2.0)
                    logger.debug(f"Повышен вес паттерна '{pattern}' до {response['weight']:.2f}")
    
    def _semantic_propagation(self, improved_question: str, improved_answer: str, similarity_threshold: float = 0.65) -> int:
        """
        Семантическое распространение: применяет улучшенный ответ к похожим вопросам.
        
        Args:
            improved_question: Вопрос с улучшенным ответом
            improved_answer: Улучшенный ответ
            similarity_threshold: Порог схожести для применения улучшения (0.0-1.0)
        
        Returns:
            Количество применённых улучшений
        """
        from gntx.ranking import normalize_text, cosine_similarity
        from collections import Counter
        
        improved_tokens = Counter(normalize_text(improved_question))
        propagated_count = 0
        
        # 1. Применяем к похожим паттернам в responses
        for response in self.db.get("responses", []):
            patterns = response.get("patterns", [])
            answers = response.get("answers", [])
            
            for pattern in patterns:
                pattern_tokens = Counter(normalize_text(pattern))
                similarity = cosine_similarity(improved_tokens, pattern_tokens)
                
                # Если паттерн похож, но не идентичен
                if similarity >= similarity_threshold and similarity < 0.95:
                    # Добавляем улучшенный ответ к существующим ответам
                    if improved_answer not in answers:
                        answers.append(improved_answer)
                        response["answers"] = answers
                        # Повышаем вес этого паттерна
                        response["weight"] = min(response.get("weight", 1.0) * 1.15, 2.0)
                        propagated_count += 1
                        logger.debug(f"Улучшение применено к паттерну '{pattern[:50]}...' (similarity: {similarity:.2f})")
        
        # 2. Применяем к похожим вопросам в памяти диалогов
        memory_entries = self.db.get("conversation_memory", [])
        for entry in memory_entries:
            user_input = entry.get("user_input", "")
            if not user_input:
                continue
            
            entry_tokens = Counter(normalize_text(user_input))
            similarity = cosine_similarity(improved_tokens, entry_tokens)
            
            # Если вопрос похож, обновляем ответ в памяти
            if similarity >= similarity_threshold and similarity < 0.95:
                old_answer = entry.get("answer", "")
                # Обновляем ответ только если он отличается
                if old_answer != improved_answer:
                    entry["answer"] = improved_answer
                    # Повышаем вес этой записи
                    entry["weight"] = min(entry.get("weight", 1.0) * 1.2, 2.5)
                    propagated_count += 1
                    logger.debug(f"Улучшение применено к памяти: '{user_input[:50]}...' (similarity: {similarity:.2f})")
        
        # 3. Создаём новые паттерны для очень похожих вопросов (если их нет)
        # Это помогает захватить вариации одного и того же вопроса
        if propagated_count == 0:
            # Ищем в памяти вопросы, которые похожи, но не имеют паттерна
            for entry in memory_entries:
                user_input = entry.get("user_input", "")
                if not user_input or user_input == improved_question:
                    continue
                
                entry_tokens = Counter(normalize_text(user_input))
                similarity = cosine_similarity(improved_tokens, entry_tokens)
                
                # Если очень похож (высокий порог), создаём новый паттерн
                if similarity >= 0.75 and similarity < 0.95:
                    # Проверяем, нет ли уже такого паттерна
                    pattern_exists = any(
                        user_input.lower() in [p.lower() for p in resp.get("patterns", [])]
                        for resp in self.db.get("responses", [])
                    )
                    
                    if not pattern_exists:
                        self.db.setdefault("responses", []).append({
                            "name": f"propagated_{propagated_count}",
                            "patterns": [user_input],
                            "answers": [improved_answer],
                            "weight": 1.3,  # Высокий вес для распространённых улучшений
                            "created_at": time.time(),  # Для автообслуживания
                        })
                        propagated_count += 1
                        logger.debug(f"Создан новый паттерн для похожего вопроса: '{user_input[:50]}...'")
        
        return propagated_count
    
    def clear_context(self) -> None:
        """Очищает контекст диалога."""
        self.context.clear()
        logger.info("Контекст диалога очищен")
    
    def get_improvement_suggestions(self, max_suggestions: int = 10) -> list[dict[str, Any]]:
        """
        Возвращает список вопросов, которые требуют улучшения.
        
        Args:
            max_suggestions: Максимальное количество предложений
        
        Returns:
            Список словарей с вопросами и причинами для улучшения
        """
        return find_questions_for_improvement(self.db, max_suggestions=max_suggestions)
    
    def get_learning_opportunities(self, max_suggestions: int = 10) -> list[dict[str, Any]]:
        """
        Возвращает возможности для активного обучения (ответы с низкой уверенностью).
        
        Args:
            max_suggestions: Максимальное количество предложений
        
        Returns:
            Список предложений для улучшения
        """
        suggestions = self.learning_improvement.find_learning_opportunities(max_suggestions)
        return [
            {
                "question": s.question,
                "current_answer": s.current_answer,
                "confidence": s.confidence,
                "reason": s.reason,
                "priority": s.priority,
                "context": s.context,
            }
            for s in suggestions
        ]
    
    def create_question_variations(self, question: str, max_variations: int = 5) -> list[dict[str, Any]]:
        """
        Создает вариации вопроса из успешных ответов.
        
        Args:
            question: Оригинальный вопрос
            max_variations: Максимальное количество вариаций
        
        Returns:
            Список вариаций вопроса
        """
        variations = self.learning_improvement.create_question_variations(question, max_variations)
        return [
            {
                "original_question": v.original_question,
                "variation": v.variation,
                "similarity": v.similarity,
                "source": v.source,
            }
            for v in variations
        ]
    
    def auto_create_variations(self) -> int:
        """
        Автоматически создает вариации вопросов из успешных ответов.
        
        Returns:
            Количество созданных вариаций
        """
        return self.learning_improvement.auto_create_variations_from_successful_answers()
    
    def cleanup_patterns(self, days_old: int = 90, min_usage_count: int = 0) -> int:
        """
        Удаляет устаревшие и неиспользуемые паттерны.
        
        Args:
            days_old: Возраст паттерна в днях для удаления
            min_usage_count: Минимальное количество использований
        
        Returns:
            Количество удалённых паттернов
        """
        return cleanup_old_patterns(self.db, days_old=days_old, min_usage_count=min_usage_count)
    
    def get_quality_metrics(self) -> dict[str, Any]:
        """
        Возвращает метрики качества базы знаний.
        
        Returns:
            Словарь с метриками (fallback_rate, total_patterns, и т.д.)
        """
        return get_quality_metrics(self.db)
    
    def build_clusters(self, force_rebuild: bool = False) -> list[TopicCluster]:
        """
        Строит тематические кластеры из базы данных.
        
        Args:
            force_rebuild: Принудительно перестроить кластеры
        
        Returns:
            Список кластеров
        """
        if self._clusters is None or force_rebuild:
            self._clusters = build_clusters_from_db(self.db)
            logger.info(f"Построено {len(self._clusters)} тематических кластеров")
        return self._clusters
    
    def get_related_questions(self, question: str, max_results: int = 5) -> list[str]:
        """
        Возвращает связанные вопросы на основе тематической кластеризации.
        
        Args:
            question: Вопрос пользователя
            max_results: Максимальное количество результатов
        
        Returns:
            Список связанных вопросов
        """
        if not self.use_clustering:
            return []
        
        clusters = self.build_clusters()
        return get_related_questions(question, clusters, max_results=max_results)
    
    def get_user_profile(self) -> dict[str, Any] | None:
        """
        Возвращает профиль текущего пользователя.
        
        Returns:
            Словарь с данными профиля или None
        """
        if not self.use_personalization or not self.personalization or not self.user_id:
            return None
        
        profile = self.personalization.get_profile(self.user_id)
        return profile.to_dict()
    
    def get_personalized_suggestions(self, question: str, max_suggestions: int = 3) -> list[str]:
        """
        Возвращает персонализированные предложения для пользователя.
        
        Args:
            question: Текущий вопрос
            max_suggestions: Максимальное количество предложений
        
        Returns:
            Список предложений
        """
        if not self.use_personalization or not self.personalization or not self.user_id:
            return []
        
        return self.personalization.get_personalized_suggestions(self.user_id, question, max_suggestions)
    
    def get_user_stats(self) -> dict[str, Any] | None:
        """
        Возвращает статистику текущего пользователя.
        
        Returns:
            Словарь со статистикой или None
        """
        if not self.user_manager or not self.user_id:
            return None
        
        return self.user_manager.get_user_stats(self.user_id)
    
    def get_user_history(self, limit: int = 10) -> list[dict[str, Any]]:
        """
        Возвращает историю диалогов текущего пользователя.
        
        Args:
            limit: Максимальное количество записей
        
        Returns:
            Список диалогов
        """
        if not self.user_manager or not self.user_id:
            return []
        
        return self.user_manager.get_user_history(self.user_id, limit=limit)
    
    def add_user_memory(self, key: str, value: str) -> None:
        """
        Добавляет важный факт в память пользователя.
        
        Args:
            key: Ключ факта (например, "имя", "профессия")
            value: Значение факта
        """
        if self.user_manager and self.user_id:
            self.user_manager.add_context_memory(self.user_id, key, value)
    
    def get_user_memory(self, key: str | None = None) -> str | dict[str, Any] | None:
        """
        Получает память пользователя.
        
        Args:
            key: Ключ факта (если None, возвращает все факты)
        
        Returns:
            Значение факта или все факты
        """
        if not self.user_manager or not self.user_id:
            return None
        
        return self.user_manager.get_context_memory(self.user_id, key)
    
    def get_cache_stats(self) -> dict[str, Any]:
        """
        Возвращает статистику кэша.
        
        Returns:
            Словарь со статистикой кэша
        """
        return self.cache.get_stats()
    
    def clear_cache(self) -> None:
        """Очищает кэш ответов."""
        self.cache.clear()
        logger.info("Кэш ответов очищен")
    
    def get_clarifying_questions(self, question: str, confidence: float) -> list[str]:
        """
        Возвращает уточняющие вопросы, если уверенность низкая.
        
        Args:
            question: Вопрос пользователя
            confidence: Уверенность в ответе
        
        Returns:
            Список уточняющих вопросов
        """
        return generate_clarifying_questions(question, confidence)
    
    def run_maintenance(self, force: bool = False) -> dict[str, Any]:
        """
        Запускает автоматическое обслуживание системы.
        
        Args:
            force: Принудительно запустить, даже если не прошло достаточно времени
        
        Returns:
            Словарь с результатами обслуживания
        """
        if force or self.auto_maintenance.should_run_maintenance():
            results = self.auto_maintenance.run_full_maintenance()
            improvements = self.auto_maintenance.auto_improve()
            
            # Автоматически создаем вариации вопросов из успешных ответов
            try:
                variations_count = self.learning_improvement.auto_create_variations_from_successful_answers()
                results["variations_created"] = variations_count
            except Exception as e:
                logger.warning(f"Ошибка при автоматическом создании вариаций: {e}")
                results["variations_created"] = 0
            
            self.save()
            return {**results, **improvements}
        return {}
    
    def get_context_summary(self) -> str:
        """
        Возвращает краткое резюме текущего диалога.
        
        Returns:
            Резюме диалога или пустая строка
        """
        if hasattr(self.context, 'get_summary'):
            return self.context.get_summary()
        return ""
    
    def get_context_key_facts(self) -> list[str]:
        """
        Извлекает ключевые факты из текущего диалога.
        
        Returns:
            Список ключевых фактов
        """
        if hasattr(self.context, 'get_key_facts'):
            return self.context.get_key_facts()
        return []

    def remember_user_input(self, user_input: str) -> None:
        memory.remember_user_input(self.db, user_input)

    def save(self) -> None:
        """Сохраняет базу данных, профили пользователей и данные пользователей."""
        if self.use_personalization and self.personalization:
            self.personalization.save_profiles()
        if self.user_manager and self.user_id:
            self.user_manager.save_user(self.user_id)
        storage.save_db(self.db)

    def export_state(self) -> dict[str, Any]:
        return {
            "meta": {
                "fallback_answers": list(self.fallback_answers),
            },
            "db": self.db,
        }

    def reset_cache(self) -> None:
        self.db = storage.load_db()

    def _retriever_candidates(self, user_input: str) -> list[retrieval.CandidateAnswer]:
        if not self.retriever:
            return []

        chunks: Iterable[RetrievedChunk] = self.retriever.query(user_input, top_k=3)
        candidates: list[retrieval.CandidateAnswer] = []
        for chunk in chunks:
            if not chunk.content:
                continue
            score = max(chunk.score, 0.0)
            if score <= 0:
                score = 0.01
            
            # Confidence для RAG: нормализуем score чанка (обычно от 0 до 1)
            # Чем выше score, тем выше confidence
            confidence = min(score * 1.2, 1.0) if score < 1.0 else 1.0
            
            source = f"retriever:{chunk.source}" if chunk.source else "retriever"
            candidates.append(
                retrieval.CandidateAnswer(
                    score=score,
                    answer=chunk.content,
                    source=source,
                    confidence=confidence,
                )
            )
        return candidates

    def _build_rag_context(self, candidates: list[retrieval.CandidateAnswer], max_length: int = 1000) -> str:
        """Строит контекст из RAG кандидатов для передачи в LLM."""
        if not candidates:
            return ""
        
        context_parts = []
        total_length = 0
        for candidate in candidates[:3]:  # Берем топ-3
            if total_length + len(candidate.answer) > max_length:
                break
            context_parts.append(candidate.answer)
            total_length += len(candidate.answer)
        
        return "\n\n".join(context_parts)

