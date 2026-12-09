"""TTS engine adapters for Apple Silicon MLX."""

from .chatterbox import (
    DEFAULT_CHATTERBOX_MODEL,
    DEFAULT_CHATTERBOX_REVISION,
    load_chatterbox_model,
    run_chatterbox_engine,
    synthesize_chatterbox_text,
)
from .qwen import (
    DEFAULT_QWEN_MODEL,
    DEFAULT_QWEN_REVISION,
    DEFAULT_VOICE_DESIGN_MODEL,
    DEFAULT_VOICE_DESIGN_REVISION,
    MIN_BEAT_AUDIO_SECONDS,
    GenerationCancelled,
    load_qwen_model,
    load_voice_design_model,
    run_qwen_engine,
    synthesize_qwen_text,
)

__all__ = [
    "DEFAULT_CHATTERBOX_MODEL",
    "DEFAULT_CHATTERBOX_REVISION",
    "DEFAULT_QWEN_MODEL",
    "DEFAULT_QWEN_REVISION",
    "DEFAULT_VOICE_DESIGN_MODEL",
    "DEFAULT_VOICE_DESIGN_REVISION",
    "GenerationCancelled",
    "MIN_BEAT_AUDIO_SECONDS",
    "load_chatterbox_model",
    "load_qwen_model",
    "load_voice_design_model",
    "run_chatterbox_engine",
    "run_qwen_engine",
    "synthesize_chatterbox_text",
    "synthesize_qwen_text",
]
