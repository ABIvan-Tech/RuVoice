"""RuVoice Python core package for Russian TTS preprocessing and MLX synthesis."""

from .audio import apply_smooth_fades, check_segment_audio, trim_edge_silence
from .chunker import (
    capitalize_beat,
    split_paragraphs_for_qwen,
    split_sentence_into_beats,
    split_sentences_for_chatterbox,
    split_words_naturally,
)
from .dehyphenator import dehyphenate_stressed
from .download import (
    delete_hf_model_cache,
    ensure_hf_model_downloaded,
    is_hf_model_cached,
    resolve_hf_model_path,
)
from .numerals import normalize_numbers_for_russian_tts
from .paths import DATA_DIR, DEFAULT_RULES_FILE, DEFAULT_VOICE_SAMPLES_ROOT, ROOT, SCRIPTS_DIR
from .stress import (
    apply_stress_accents,
    get_accentizer,
    load_pronunciation_rules,
    normalize_text,
    prepare_text_for_chatterbox,
    prepare_text_for_qwen,
)
from .voices import (
    VoiceSampleInfo,
    WHISPER_REVISION,
    ensure_russian_transcript,
    find_character_voice_sample,
    normalize_key,
    read_sample_transcript,
    read_text_with_fallback,
    scan_voice_folder,
)
from .yoficator import load_yo_dict, yoficate_text

__all__ = [
    "DATA_DIR",
    "DEFAULT_RULES_FILE",
    "DEFAULT_VOICE_SAMPLES_ROOT",
    "ROOT",
    "SCRIPTS_DIR",
    "VoiceSampleInfo",
    "WHISPER_REVISION",
    "apply_smooth_fades",
    "check_segment_audio",
    "trim_edge_silence",
    "apply_stress_accents",
    "delete_hf_model_cache",
    "capitalize_beat",
    "dehyphenate_stressed",
    "ensure_hf_model_downloaded",
    "ensure_russian_transcript",
    "find_character_voice_sample",
    "get_accentizer",
    "is_hf_model_cached",
    "load_pronunciation_rules",
    "load_yo_dict",
    "normalize_key",
    "normalize_numbers_for_russian_tts",
    "normalize_text",
    "prepare_text_for_chatterbox",
    "prepare_text_for_qwen",
    "read_sample_transcript",
    "read_text_with_fallback",
    "resolve_hf_model_path",
    "scan_voice_folder",
    "split_paragraphs_for_qwen",
    "split_sentence_into_beats",
    "split_sentences_for_chatterbox",
    "split_words_naturally",
    "yoficate_text",
]
