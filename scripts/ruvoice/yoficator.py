"""Russian ё-restoration using the bundled MIT eyo_safe dictionary."""

import re
import threading
from pathlib import Path

from .paths import DATA_DIR

_yo_dict: dict[str, str] | None = None
_yo_lock = threading.Lock()
_PATTERN_RE = re.compile(r"^([^\(]+)\(([^)]+)\)$")


def _parse_eyo_safe(path: Path) -> dict[str, str]:
    loaded: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PATTERN_RE.match(line)
        if match:
            stem, alts = match.group(1), match.group(2).split("|")
            forms = (stem + alt for alt in alts)
        else:
            forms = (line,)
        for yo_word in forms:
            yo_lower = yo_word.lower()
            e_lower = yo_lower.replace("ё", "е")
            if e_lower != yo_lower:
                loaded[e_lower] = yo_lower
    return loaded


def load_yo_dict() -> dict[str, str]:
    """Load the ё-ficator dictionary once and cache it (thread-safe)."""
    global _yo_dict
    if _yo_dict is None:
        with _yo_lock:
            if _yo_dict is None:
                eyo_path = DATA_DIR / "eyo_safe.txt"
                if eyo_path.exists():
                    loaded = _parse_eyo_safe(eyo_path)
                    print(
                        f"📖 Loaded {len(loaded):,} Russian ё-ficator dictionary entries from {eyo_path.name}"
                    )
                    _yo_dict = loaded
                else:
                    _yo_dict = {}
    return _yo_dict


def yoficate_text(text: str) -> str:
    """Restore 'ё' in Russian words before stress placement, preserving case."""
    yo_dict = load_yo_dict()
    if not yo_dict:
        return text

    def replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower in yo_dict:
            yo_val = yo_dict[lower]
            if word.isupper():
                return yo_val.upper()
            if word[0].isupper():
                return yo_val.capitalize()
            return yo_val
        return word

    return re.sub(r"[а-яА-ЯёЁ]+", replace_word, text)
