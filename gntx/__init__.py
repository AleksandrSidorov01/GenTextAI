"""GenTextAI core package."""

from .context import DialogueContext, adapt_tone_to_sentiment, analyze_sentiment
from .generator import BaseLLMGenerator, GenerationConfig, create_generator
from .pipeline import GenTextAI

__all__ = [
    "GenTextAI",
    "BaseLLMGenerator",
    "GenerationConfig",
    "create_generator",
    "DialogueContext",
    "analyze_sentiment",
    "adapt_tone_to_sentiment",
]

