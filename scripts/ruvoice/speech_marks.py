"""Speech mark tag handling and engine-specific sanitization."""

import re

SPEECH_MARK_TAGS: tuple[str, ...] = (
    "laugh",
    "sigh",
    "whisper",
    "sad",
    "happy",
    "slow",
    "fast",
)

CHATTERBOX_SUPPORTED_MARKS: frozenset[str] = frozenset({"laugh", "sigh"})
QWEN_SUPPORTED_MARKS: frozenset[str] = frozenset()

_SPEECH_MARK_RE = re.compile(
    r"\[(" + "|".join(re.escape(t) for t in SPEECH_MARK_TAGS) + r")\]",
    re.IGNORECASE,
)


def sanitize_speech_marks(text: str, engine: str) -> str:
    """Keep speech marks supported by the target engine and strip unsupported ones."""
    if not text:
        return text
    supported = CHATTERBOX_SUPPORTED_MARKS if engine == "chatterbox" else QWEN_SUPPORTED_MARKS

    def _replace(match: re.Match[str]) -> str:
        tag = match.group(1).lower()
        return f"[{tag}]" if tag in supported else ""

    cleaned = _SPEECH_MARK_RE.sub(_replace, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()
