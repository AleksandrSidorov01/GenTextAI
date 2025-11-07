"""Telegram-бот для GenTextAI с inline-кнопками (aiogram)."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv
    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv не установлен, используем только системные переменные

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from gntx.context import DialogueContext
from gntx.logging_config import setup_logging
from gntx.pipeline import GenTextAI
from gntx.rag import load_retriever, resolve_index_path
from gntx.generator import create_generator


logger = logging.getLogger("GenTextAI.Telegram")


LIKE_CB = "fb_like"
DISLIKE_CB = "fb_dislike"
IMPROVE_CB = "fb_improve"


def feedback_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="👍 Нравится", callback_data=LIKE_CB),
                InlineKeyboardButton(text="👎 Не нравится", callback_data=DISLIKE_CB),
                InlineKeyboardButton(text="✍️ Улучшить", callback_data=IMPROVE_CB),
            ]
        ]
    )


@dataclass
class DialogueEntry:
    question: str
    answer: str
    source: str
    timestamp: float


class BotState:
    """Состояние бота с движками для каждого пользователя."""
    
    def __init__(self) -> None:
        self.engines: dict[int, GenTextAI] = {}  # Движки по chat_id (каждый со своим контекстом)
        self.last_question_by_chat: dict[int, str] = {}
        self.last_answer_by_chat: dict[int, str] = {}  # Последний ответ для обновления профиля
        self.last_pattern_name_by_chat: dict[int, str | None] = {}  # Имя паттерна последнего ответа для фидбека
        self.awaiting_improvement: set[int] = set()  # chat_id, которые ждут улучшенный ответ
        self.dialogue_history: dict[int, list[DialogueEntry]] = {}  # история диалогов по chat_id
    
    def get_engine(self, chat_id: int) -> GenTextAI:
        """Получает или создаёт engine для пользователя."""
        if chat_id not in self.engines:
            user_id = str(chat_id)  # Используем chat_id как user_id
            self.engines[chat_id] = build_engine(user_id=user_id)
        return self.engines[chat_id]


def build_engine(context: DialogueContext | None = None, user_id: str | None = None) -> GenTextAI:
    retriever = load_retriever(resolve_index_path(), allow_missing=True)
    
    # Создаём генератор если указана модель
    generator = None
    model_name = os.environ.get("GENTEXTAI_LLM_MODEL")
    if model_name:
        try:
            generator = create_generator(model_name=model_name, generator_type="transformers")
            logger.info(f"Инициализирован LLM-генератор: {model_name}")
        except Exception as e:
            logger.warning(f"Не удалось загрузить LLM-модель {model_name}: {e}. Бот будет работать без генерации.")
    else:
        logger.info("LLM-модель не указана (GENTEXTAI_LLM_MODEL). Бот работает без генерации.")
    
    return GenTextAI(
        retriever=retriever,
        generator=generator,
        use_generation=generator is not None,
        context=context or DialogueContext(),
        use_sentiment=True,
        use_clustering=True,
        use_personalization=True,
        user_id=user_id,
        use_web_search=False,  # Веб-поиск отключен
    )


async def on_start(event_loop: asyncio.AbstractEventLoop) -> BotState:
    return BotState()


def format_answer(answer: str, source: str) -> str:
    """Форматирует ответ для пользователя (без технических деталей)."""
    return answer


def improve_instruction() -> str:
    return "Напиши, как бы ты хотел, чтобы я ответил на предыдущий вопрос:"


def ensure_token() -> str:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN в переменных окружения")
    return token


def create_app() -> tuple[Bot, Dispatcher, BotState]:
    token = ensure_token()
    bot = Bot(token=token, default=DefaultBotProperties(parse_mode="HTML"))
    dp = Dispatcher()
    state = BotState()
    return bot, dp, state


def register_handlers(dp: Dispatcher, state: BotState) -> None:
    @dp.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(
            "Привет! Я GenTextAI — твой умный помощник.\n\n"
            "Просто напиши мне что-нибудь, и я отвечу!\n\n"
            "Доступные команды:\n"
            "/help - справка\n"
            "/reset - начать новый диалог")

    @dp.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        help_text = (
            "<b>📖 Справка</b>\n\n"
            "<b>Как использовать:</b>\n"
            "Просто напиши мне что-нибудь, и я отвечу!\n\n"
            "<b>Команды:</b>\n"
            "/start - приветствие\n"
            "/reset - начать новый диалог\n\n"
            "<b>Обратная связь:</b>\n"
            "После каждого ответа ты можешь:\n"
            "👍 Нравится - если ответ хороший\n"
            "👎 Не нравится - если ответ не подошёл\n"
            "✍️ Улучшить - предложить свой вариант\n\n"
            "<i>Я учусь на твоих ответах и становлюсь умнее!</i>"
        )
        await message.answer(help_text)

    @dp.message(Command("reset"))
    async def cmd_reset(message: Message) -> None:
        chat_id = message.chat.id
        engine = state.get_engine(chat_id)
        engine.clear_context()
        await message.answer("✅ Начинаем новый диалог!")

    @dp.message()
    async def on_message(message: Message) -> None:
        text = (message.text or "").strip()
        if not text:
            return

        chat_id = message.chat.id
        engine = state.get_engine(chat_id)

        # Если пользователь в режиме улучшения ответа
        if chat_id in state.awaiting_improvement:
            last_q = state.last_question_by_chat.get(chat_id)
            if last_q:
                engine.feedback(last_q, text)
                engine.save()
                state.awaiting_improvement.discard(chat_id)
                await message.answer("Спасибо! Я запомнил и учту твой вариант в будущем.")
                return

        # Обычное сообщение - обрабатываем как вопрос
        state.last_question_by_chat[chat_id] = text
        engine.remember_user_input(text)
        candidate = engine.process(text)
        state.last_answer_by_chat[chat_id] = candidate.answer  # Сохраняем для обновления профиля
        state.last_pattern_name_by_chat[chat_id] = candidate.pattern_name  # Сохраняем для фидбека
        engine.save()
        
        # Сохраняем в историю
        if chat_id not in state.dialogue_history:
            state.dialogue_history[chat_id] = []
        state.dialogue_history[chat_id].append(
            DialogueEntry(
                question=text,
                answer=candidate.answer,
                source=candidate.source,
                timestamp=time.time()
            )
        )
        # Ограничиваем историю последними 100 записями
        if len(state.dialogue_history[chat_id]) > 100:
            state.dialogue_history[chat_id] = state.dialogue_history[chat_id][-100:]
        
        # Добавляем уточняющие вопросы, если уверенность низкая (только если это fallback)
        answer_text = format_answer(candidate.answer, candidate.source)
        if candidate.confidence < 0.3 and candidate.source == "fallback":
            answer_text += "\n\n<i>Можешь уточнить свой вопрос? Так я смогу ответить точнее.</i>"
        
        await message.answer(answer_text, reply_markup=feedback_keyboard())

    @dp.callback_query(F.data == LIKE_CB)
    async def on_like(callback: CallbackQuery) -> None:
        # Проверяем, что кнопки еще не были удалены (защита от повторных нажатий)
        if callback.message.reply_markup is None:
            await callback.answer("Оценка уже была учтена", show_alert=False)
            return
        
        chat_id = callback.message.chat.id
        engine = state.get_engine(chat_id)
        last_answer = state.last_answer_by_chat.get(chat_id)
        last_pattern_name = state.last_pattern_name_by_chat.get(chat_id)
        user_id = str(chat_id)
        
        if last_answer:
            # Добавляем фидбек в систему
            try:
                from gntx.feedback import add_feedback
                add_feedback(engine.db, last_answer, last_pattern_name, user_id, liked=True)
            except ImportError:
                pass
            
            # Сохраняем оценку пользователя
            if engine.user_manager:
                engine.user_manager.add_user_feedback(user_id, last_answer, last_pattern_name, liked=True)
            
            # Обновляем профиль пользователя (лайк)
            if engine.use_personalization and engine.personalization:
                last_question = state.last_question_by_chat.get(chat_id)
                if last_question:
                    engine.personalization.update_interaction(user_id, last_question, last_answer, liked=True)
            
            engine.save()
        
        # Удаляем кнопки сразу после обработки
        await callback.message.edit_reply_markup(reply_markup=None)
        await callback.answer("Спасибо за оценку! 👍", show_alert=False)

    @dp.callback_query(F.data == DISLIKE_CB)
    async def on_dislike(callback: CallbackQuery) -> None:
        # Проверяем, что кнопки еще не были удалены (защита от повторных нажатий)
        if callback.message.reply_markup is None:
            await callback.answer("Оценка уже была учтена", show_alert=False)
            return
        
        chat_id = callback.message.chat.id
        engine = state.get_engine(chat_id)
        last_answer = state.last_answer_by_chat.get(chat_id)
        last_pattern_name = state.last_pattern_name_by_chat.get(chat_id)
        user_id = str(chat_id)
        
        if last_answer:
            # Добавляем фидбек в систему
            try:
                from gntx.feedback import add_feedback
                add_feedback(engine.db, last_answer, last_pattern_name, user_id, liked=False)
            except ImportError:
                pass
            
            # Сохраняем оценку пользователя
            if engine.user_manager:
                engine.user_manager.add_user_feedback(user_id, last_answer, last_pattern_name, liked=False)
            
            # Обновляем профиль пользователя (дизлайк)
            if engine.use_personalization and engine.personalization:
                last_question = state.last_question_by_chat.get(chat_id)
                if last_question:
                    engine.personalization.update_interaction(user_id, last_question, last_answer, liked=False)
            
            engine.save()
        
        # Удаляем кнопки сразу после обработки
        await callback.message.edit_reply_markup(reply_markup=None)
        await callback.answer("Понял. Нажми '✍️ Улучшить', чтобы предложить свой вариант.", show_alert=False)

    @dp.callback_query(F.data == IMPROVE_CB)
    async def on_improve(callback: CallbackQuery) -> None:
        state.awaiting_improvement.add(callback.message.chat.id)
        await callback.message.answer(improve_instruction())
        await callback.answer()


async def run_polling() -> None:
    setup_logging(console=True)
    logger.info("Запуск Telegram-бота GenTextAI")
    bot, dp, state = create_app()
    register_handlers(dp, state)
    logger.info("Бот готов к работе")
    
    try:
        await dp.start_polling(bot)
    finally:
        # Сохраняем всех пользователей при завершении
        logger.info("Сохранение данных пользователей...")
        for engine in state.engines.values():
            if engine.user_manager:
                engine.user_manager.save_all_users()
        logger.info("Данные сохранены")


if __name__ == "__main__":
    asyncio.run(run_polling())


