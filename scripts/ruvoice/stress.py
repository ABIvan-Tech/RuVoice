"""Russian stress placement (Silero Stress + custom pronunciation rules)."""

import json
import re
import threading
from pathlib import Path

from .dehyphenator import dehyphenate_stressed
from .numerals import normalize_numbers_for_russian_tts
from .paths import DEFAULT_RULES_FILE
from .yoficator import yoficate_text

VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")

_accentizer = None
_init_lock = threading.Lock()
_dict_lock = threading.Lock()
_phrase_replacements: list[tuple[str, str]] = []
_qwen_replacements: list[tuple[str, str]] = []
_custom_stress_dict: dict[str, str] = {}
_user_dictionary: list[dict] = []


def _normalize_pronunciation_marks(text: str) -> str:
    """Convert '+vowel' markers to 'vowel + U+0301' and clean duplicate marks."""
    res = re.sub(r"\+([аеиоуыэюяАЕИОУЫЭЮЯ])", r"\g<1>" + "\u0301", text)
    res = res.replace("+", "")
    res = re.sub(r"\u0301+", "\u0301", res)
    res = re.sub(r"([ёЁ])\u0301", r"\1", res)
    return res


def set_user_dictionary(entries: list[dict]) -> list[dict]:
    """Validate and store user pronunciation dictionary entries in memory."""
    cleaned: list[dict] = []
    seen: set[tuple[str, bool]] = set()
    for raw in entries:
        if not isinstance(raw, dict):
            continue
        word = str(raw.get("word") or "").strip()
        pron = _normalize_pronunciation_marks(str(raw.get("pronunciation") or "").strip())
        stem = bool(raw.get("stem", False))
        if not word or not pron:
            continue
        key = (word.lower(), stem)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"word": word, "pronunciation": pron, "stem": stem})
    # Longer words/stems first so more specific rules win.
    cleaned.sort(key=lambda e: (not e["stem"], len(e["word"])), reverse=True)
    with _dict_lock:
        _user_dictionary.clear()
        _user_dictionary.extend(cleaned)
    return list(cleaned)


def get_user_dictionary() -> list[dict]:
    with _dict_lock:
        return [dict(e) for e in _user_dictionary]


def _apply_stress_at_offset(word: str, vowel_char_idx: int) -> str:
    """Insert U+0301 after the character at vowel_char_idx in plain word, if it's a vowel."""
    plain = word.replace("\u0301", "")
    if vowel_char_idx < 0 or vowel_char_idx >= len(plain):
        return plain
    ch = plain[vowel_char_idx]
    if ch not in VOWELS or ch in ("ё", "Ё"):
        return plain
    return plain[: vowel_char_idx + 1] + "\u0301" + plain[vowel_char_idx + 1 :]


def _match_user_entry(word: str, entries: list[dict]) -> str | None:
    """Return replacement with U+0301 if word matches any user dictionary entry."""
    plain = word.replace("\u0301", "")
    plain_low = plain.lower()
    for entry in entries:
        src = entry["word"].replace("\u0301", "")
        src_low = src.lower()
        pron = entry["pronunciation"]
        pron_plain_low = pron.replace("\u0301", "").lower()
        is_stem = bool(entry.get("stem"))
        matched = (
            plain_low == src_low
            or (pron_plain_low != src_low and plain_low == pron_plain_low)
            or (
                is_stem
                and (
                    plain_low.startswith(src_low)
                    or (pron_plain_low != src_low and plain_low.startswith(pron_plain_low))
                )
            )
        )
        if not matched:
            continue
        if pron_plain_low == src_low:
            # Stress-only rule: transfer U+0301 offset onto matched word while keeping its casing/suffix.
            acute_pos = pron.find("\u0301")
            if acute_pos > 0:
                return _apply_stress_at_offset(plain, acute_pos - 1)
            return plain
        # Phonetic replacement (e.g. GitHub -> гитха́б)
        prefix_len = (
            len(pron_plain_low)
            if (pron_plain_low != src_low and plain_low.startswith(pron_plain_low))
            else len(src)
        )
        suffix = plain[prefix_len:] if is_stem else ""
        if plain[:1].isupper() and pron[:1].islower():
            pron = pron[:1].upper() + pron[1:]
        return pron + suffix
    return None


def find_unknown_words(raw_text: str, stressed_text: str) -> list[str]:
    """Find multi-syllable Cyrillic words without stress/ё and Latin words not in user dict."""
    entries = get_user_dictionary()
    unknown: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r"[а-яА-ЯёЁ\u0301]+|[a-zA-Z]{2,}", stressed_text):
        tok = m.group(0)
        plain = tok.replace("\u0301", "")
        low = plain.lower()
        if low in seen:
            continue
        if _match_user_entry(plain, entries) is not None:
            continue
        if re.fullmatch(r"[a-zA-Z]{2,}", plain):
            seen.add(low)
            unknown.append(plain)
            continue
        if "\u0301" in tok or "ё" in low:
            continue
        vowels_count = sum(1 for ch in plain if ch in VOWELS)
        if vowels_count >= 2:
            seen.add(low)
            unknown.append(plain)
    return unknown


def load_pronunciation_rules(
    rules_file: Path | None = None,
) -> tuple[dict[str, str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Load built-in pronunciation overrides and optional local JSON overrides."""
    custom_dict = {
        "занавес": "з+анавес",
        "Занавес": "З+анавес",
        "ржавчина": "рж+авчина",
        "Ржавчина": "Рж+авчина",
        "накрест": "н+акрест",
        "Накрест": "Н+акрест",
        "крест-накрест": "кр+ест-н+акрест",
        "замолчанных": "зам+олчанных",
        "Замолчанных": "Зам+олчанных",
        "проветрена": "пров+етрена",
        "Проветрена": "Пров+етрена",
        "яруса": "+яруса",
        "ярусе": "+ярусе",
        "висках": "виск+ах",
        "гнездо": "гнезд+о",
        "титульном": "т+итульном",
        "черновиками": "черновик+ами",
        "доски": "д+оски",
        "Доски": "Д+оски",
        "скобы": "ск+обы",
        "Скобы": "Ск+обы",
        "скобой": "скоб+ой",
        "котлам": "к+отлам",
        "Котлам": "К+отлам",
        "стены": "ст+ены",
        "Стены": "Ст+ены",
        "маше": "маш+е",
        "Маше": "Маш+е",
        "папье-маше": "папь+е-маш+е",
        "Папье-маше": "Папь+е-маш+е",
        "полусожженный": "полусожжённый",
        "Полусожженный": "Полусожжённый",
        "полусожженные": "полусожжённые",
        "Полусожженные": "Полусожжённые",
        "полусожженная": "полусожжённая",
        "Полусожженная": "Полусожжённая",
        "полусожженную": "полусожжённую",
        "Полусожженную": "Полусожжённую",
        "сожженный": "сожжённый",
        "сожженные": "сожжённые",
        "плесени": "пл+есени",
        "Плесени": "Пл+есени",
        "плесенью": "пл+есенью",
        "Плесенью": "Пл+есенью",
        "плесень": "пл+есень",
        "осени": "+осени",
        "Осени": "+Осени",
        "осень": "+осень",
        "Осень": "+Осень",
        "осенью": "+осенью",
        "Осенью": "+Осенью",
        "стрелка": "стр+елка",
        "Стрелка": "Стр+елка",
        "стрелки": "стр+елки",
        "Стрелки": "Стр+елки",
        "стрелку": "стр+елку",
        "Стрелку": "Стр+елку",
        "стрелке": "стр+елке",
        "Стрелке": "Стр+елке",
        "компас": "к+омпас",
        "Компас": "К+омпас",
        "компаса": "к+омпаса",
        "Компаса": "К+омпаса",
        "компасу": "к+омпасу",
        "Компасу": "К+омпасу",
        "компасом": "к+омпасом",
        "Компасом": "К+омпасом",
        "компасе": "к+омпасе",
        "Компасе": "К+омпасе",
        "отель": "от+эль",
        "Отель": "От+эль",
        "отеля": "от+эля",
        "Отеля": "От+эля",
        "отеле": "от+эле",
        "Отеле": "От+эле",
        "отелю": "от+элю",
        "Отелю": "От+элю",
        "отелем": "от+элем",
        "Отелем": "От+элем",
        "отели": "от+эли",
        "Отели": "От+эли",
        "отелей": "от+элей",
        "Отелей": "От+элей",
        "мотель": "мот+эль",
        "Мотель": "Мот+эль",
        "мотеля": "мот+эля",
        "Мотеля": "Мот+эля",
        "разрезали": "разр+езали",
        "Разрезали": "Разр+езали",
        "сумасшедшим": "сумасшедшим",
        "Сумасшедшим": "Сумасшедшим",
        "сумасшедший": "сумасшедший",
        "Сумасшедший": "Сумасшедший",
        "сумасшедшего": "сумасшедшего",
        "Сумасшедшего": "Сумасшедшего",
        "сумасшедшему": "сумасшедшему",
        "Сумасшедшему": "Сумасшедшему",
        "сумасшедшем": "сумасшедшем",
        "Сумасшедшем": "Сумасшедшем",
        "сумасшедшие": "сумасшедшие",
        "Сумасшедшие": "Сумасшедшие",
        "сумасшедших": "сумасшедших",
        "Сумасшедших": "Сумасшедших",
        "сумасшедшими": "сумасшедшими",
        "Сумасшедшими": "Сумасшедшими",
    }
    replacements: list[tuple[str, str]] = [
        ("666", "шестьсот шестьдесят шесть"),
        ("№ 666", "номер шестьсот шестьдесят шесть"),
        ("№666", "номер шестьсот шестьдесят шесть"),
        ("Номер 666", "Номер шестьсот шестьдесят шесть"),
    ]
    qwen_reps: list[tuple[str, str]] = [
        ("сумасше́дшим", "сумасшедшим"),
        ("Сумасше́дшим", "Сумасшедшим"),
        ("сумасше́дший", "сумасшедший"),
        ("Сумасше́дший", "Сумасшедший"),
        ("сумасше́дшего", "сумасшедшего"),
        ("Сумасше́дшего", "Сумасшедшего"),
        ("сумасше́дшему", "сумасшедшему"),
        ("Сумасше́дшему", "Сумасшедшему"),
        ("сумасше́дшем", "сумасшедшем"),
        ("Сумасше́дшем", "Сумасшедшем"),
        ("сумасше́дшие", "сумасшедшие"),
        ("Сумасше́дшие", "Сумасшедшие"),
        ("сумасше́дших", "сумасшедших"),
        ("Сумасше́дших", "Сумасшедших"),
        ("сумасше́дшими", "сумасшедшими"),
        ("Сумасше́дшими", "Сумасшедшими"),
        ("сумасше́дшая", "сумасшедшая"),
        ("Сумасше́дшая", "Сумасшедшая"),
        ("сумасше́дшую", "сумасшедшую"),
        ("Сумасше́дшую", "Сумасшедшую"),
        ("сумасше́дшей", "сумасшедшей"),
        ("Сумасше́дшей", "Сумасшедшей"),
        ("сумасше́дшее", "сумасшедшее"),
        ("Сумасше́дшее", "Сумасшедшее"),
    ]
    target = rules_file or DEFAULT_RULES_FILE
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            custom_dict.update(data.get("dictionary", {}))
            if "phrase_replacements" in data:
                replacements.extend(tuple(p) for p in data["phrase_replacements"])
            if "qwen_replacements" in data:
                qwen_reps.extend(tuple(p) for p in data["qwen_replacements"])
        except Exception as e:
            print(f"Warning: could not load {target}: {e}")
    return custom_dict, replacements, qwen_reps


def get_accentizer():
    """Initialize and cache Silero Stress along with pronunciation rules (thread-safe)."""
    global _accentizer, _phrase_replacements, _qwen_replacements, _custom_stress_dict
    if _accentizer is None:
        with _init_lock:
            if _accentizer is None:
                from silero_stress import load_accentor

                _custom_stress_dict, _phrase_replacements, _qwen_replacements = load_pronunciation_rules()
                print(
                    f"🔊 Initializing Silero Stress (4M words + homographs, {len(_custom_stress_dict)} manual overrides)..."
                )
                _accentizer = load_accentor()
                # Also warm ё-dict under the same initialization flow.
                yoficate_text("")
    return _accentizer


def normalize_text(text: str) -> str:
    """Apply phrase replacements and punctuation normalization for natural pauses."""
    get_accentizer()
    text = text.replace("…", "...")
    for pattern, replacement in _phrase_replacements:
        if re.fullmatch(r"[А-Яа-яЁё0-9]+", pattern):
            text = re.sub(r"(?<![\w])" + re.escape(pattern) + r"(?![\w])", replacement, text)
        else:
            text = text.replace(pattern, replacement)
    text = re.sub(r"(?<=[^\n,;:!?.])\s+—\s+", r", — ", text)
    return text


def apply_stress_accents(text: str) -> str:
    """Format Russian text with explicit combining acute accents (U+0301) for TTS."""
    normalized = normalize_text(text)

    # Preserve user-supplied U+0301 stress marks at their exact occurrence
    # (tracking unstressed occurrences as None so an earlier unstressed homograph
    # never steals a later manual stress mark).
    user_stressed_queues: dict[str, list[str | None]] = {}
    has_user_stress = False

    def _extract_user_stress(match: re.Match[str]) -> str:
        nonlocal has_user_stress
        word = match.group(0)
        if "\u0301" not in word:
            user_stressed_queues.setdefault(word.lower().replace("ё", "е"), []).append(None)
            return word
        has_user_stress = True
        cleaned_user = re.sub(r"\u0301+", "\u0301", word)
        cleaned_user = re.sub(r"([ёЁ])\u0301", r"\1", cleaned_user)
        plain = cleaned_user.replace("\u0301", "")
        user_stressed_queues.setdefault(plain.lower().replace("ё", "е"), []).append(cleaned_user)
        return plain

    clean_for_model = re.sub(r"[а-яА-ЯёЁ\u0301]+", _extract_user_stress, normalized)
    user_entries = get_user_dictionary()
    # Apply phonetic replacements for non-Cyrillic or rewritten words before yoficator/Silero.
    if user_entries:
        def _pre_dict(match: re.Match[str]) -> str:
            tok = match.group(0)
            for entry in user_entries:
                src = entry["word"].replace("\u0301", "")
                pron_plain = entry["pronunciation"].replace("\u0301", "")
                if pron_plain.lower() == src.lower():
                    continue
                is_stem = bool(entry.get("stem"))
                if tok.lower() == src.lower() or (is_stem and tok.lower().startswith(src.lower())):
                    suffix = tok[len(src):] if is_stem else ""
                    rep = pron_plain + suffix
                    if tok[:1].isupper() and rep[:1].islower():
                        rep = rep[:1].upper() + rep[1:]
                    return rep
            return tok

        clean_for_model = re.sub(r"[а-яА-ЯёЁa-zA-Z]+", _pre_dict, clean_for_model)

    yoficated = yoficate_text(clean_for_model)

    for raw_word, manual_stress in _custom_stress_dict.items():
        pattern = r"\b" + re.escape(raw_word) + r"\b"
        yoficated = re.sub(pattern, manual_stress, yoficated)

    accentor = get_accentizer()
    stressed = accentor(yoficated)

    for raw_word, manual_stress in _custom_stress_dict.items():
        pattern = r"\b" + r"\+?".join(list(re.escape(raw_word))) + r"\b"
        stressed = re.sub(pattern, manual_stress, stressed)

    stressed = dehyphenate_stressed(stressed)

    def clean_monosyllabic(match: re.Match[str]) -> str:
        word = match.group(0)
        vowels_count = sum(1 for ch in word if ch in VOWELS)
        if vowels_count <= 1:
            return word.replace("+", "")
        return word

    cleaned = re.sub(r"[а-яА-ЯёЁ+]+", clean_monosyllabic, stressed)
    cleaned = re.sub(r"\+([ёЁ])", r"\1", cleaned)
    acute_text = re.sub(r"\+([аеиоуыэюяАЕИОУЫЭЮЯ])", r"\g<1>" + "\u0301", cleaned)
    acute_text = re.sub(r"([ёЁ])\u0301", r"\1", acute_text)
    acute_text = acute_text.replace("+", "")

    if user_entries:
        def _apply_user_dict(match: re.Match[str]) -> str:
            tok = match.group(0)
            rep = _match_user_entry(tok, user_entries)
            return rep if rep is not None else tok

        acute_text = re.sub(r"[а-яА-ЯёЁa-zA-Z\u0301]+", _apply_user_dict, acute_text)

    if has_user_stress:
        def _restore_user_stress(match: re.Match[str]) -> str:
            word = match.group(0)
            key = word.replace("\u0301", "").lower().replace("ё", "е")
            q = user_stressed_queues.get(key)
            if q:
                override = q.pop(0)
                if override is not None:
                    return override
            return word

        acute_text = re.sub(r"[а-яА-ЯёЁ\u0301]+", _restore_user_stress, acute_text)

    return acute_text


def prepare_text_for_qwen(text: str) -> str:
    """Preprocess Russian text for Qwen3-TTS with numeral expansion and U+0301 stress."""
    num_norm = normalize_numbers_for_russian_tts(text)
    stressed = apply_stress_accents(num_norm)
    for pattern, replacement in _qwen_replacements:
        stressed = stressed.replace(pattern, replacement)
    return stressed


def prepare_text_for_chatterbox(text: str) -> str:
    """Preprocess Russian text for Chatterbox with U+0301 stress."""
    return apply_stress_accents(text)
