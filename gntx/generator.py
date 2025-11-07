"""Модуль для генерации ответов с помощью LLM поверх RAG контекста."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("GenTextAI.Generator")


@dataclass
class GenerationConfig:
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True


class BaseLLMGenerator:
    """Базовый класс для генераторов ответов."""

    def generate(self, prompt: str, context: Optional[str] = None, config: Optional[GenerationConfig] = None) -> str:
        """
        Генерирует ответ на основе промпта и опционального контекста.

        Args:
            prompt: Вопрос пользователя
            context: Дополнительный контекст (например, из RAG)
            config: Параметры генерации

        Returns:
            Сгенерированный ответ
        """
        raise NotImplementedError


class TransformersGenerator(BaseLLMGenerator):
    """Генератор на базе transformers (локальные модели)."""

    def __init__(self, model_name: str, device: str = "auto") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load_model(self) -> None:
        """Ленивая загрузка модели."""
        if self._model is not None:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info(f"Загрузка модели {self.model_name}...")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=self.device,
                torch_dtype="auto",
            )
            logger.info("Модель загружена успешно")
        except ImportError:
            raise RuntimeError("Требуется пакет transformers. Установи: pip install transformers")
        except Exception as e:
            raise RuntimeError(f"Не удалось загрузить модель {self.model_name}: {e}")

    def generate(self, prompt: str, context: Optional[str] = None, config: Optional[GenerationConfig] = None) -> str:
        self._load_model()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Модель не загружена")

        cfg = config or GenerationConfig()

        # Формируем промпт с контекстом
        if context:
            full_prompt = f"Контекст:\n{context}\n\nВопрос: {prompt}\n\nОтвет:"
        else:
            full_prompt = f"Вопрос: {prompt}\n\nОтвет:"

        inputs = self._tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=512)
        if hasattr(inputs, "to"):
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        with self._model.device.type if hasattr(self._model, "device") else None:
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                do_sample=cfg.do_sample,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )

        generated_text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Извлекаем только ответ (после "Ответ:")
        if "Ответ:" in generated_text:
            answer = generated_text.split("Ответ:")[-1].strip()
        else:
            answer = generated_text[len(full_prompt):].strip()

        return answer or "Не удалось сгенерировать ответ."


class SimpleTemplateGenerator(BaseLLMGenerator):
    """Простой генератор на основе шаблонов (fallback, когда LLM недоступна)."""

    def generate(self, prompt: str, context: Optional[str] = None, config: Optional[GenerationConfig] = None) -> str:
        if context:
            return f"На основе предоставленного контекста: {context[:200]}...\n\nВот что я могу сказать по вопросу '{prompt}': [Ответ требует настройки LLM-модели]"
        return f"Вопрос: {prompt}\n\n[Для генерации ответа требуется настроить LLM-модель]"


def create_generator(model_name: Optional[str] = None, generator_type: str = "auto") -> BaseLLMGenerator:
    """
    Создаёт генератор ответов.

    Args:
        model_name: Имя или путь к модели (для transformers)
        generator_type: Тип генератора ("transformers", "simple", "auto")

    Returns:
        Экземпляр генератора
    """
    if generator_type == "simple" or (generator_type == "auto" and not model_name):
        return SimpleTemplateGenerator()

    if generator_type == "transformers" or generator_type == "auto":
        if not model_name:
            logger.warning("Модель не указана, используется простой шаблонный генератор")
            return SimpleTemplateGenerator()
        return TransformersGenerator(model_name)

    raise ValueError(f"Неизвестный тип генератора: {generator_type}")

