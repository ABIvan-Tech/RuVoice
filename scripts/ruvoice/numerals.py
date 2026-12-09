"""Russian numeral expansion for TTS normalization.

Numbers are expanded to words in the grammatical form the phrase context
requires, so Silero Stress accents them cleanly and the acoustic model does not
guess ambiguous digits.
"""

import re

_CARD_UNITS_M = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_CARD_UNITS_F = ["ноль", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_CARD_TEENS = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
_CARD_TENS = [
    "", "", "двадцать", "тридцать", "сорок", "пятьдесят",
    "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
]
_CARD_HUNDREDS = [
    "", "сто", "двести", "триста", "четыреста",
    "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот",
]
_ORD_NOM = {
    1: "первый", 2: "второй", 3: "третий", 4: "четвертый", 5: "пятый", 6: "шестой",
    7: "седьмой", 8: "восьмой", 9: "девятый",
    10: "десятый", 11: "одиннадцатый", 12: "двенадцатый", 13: "тринадцатый",
    14: "четырнадцатый", 15: "пятнадцатый", 16: "шестнадцатый", 17: "семнадцатый",
    18: "восемнадцатый", 19: "девятнадцатый",
    20: "двадцатый", 30: "тридцатый", 40: "сороковой", 50: "пятидесятый",
    60: "шестидесятый", 70: "семидесятый", 80: "восьмидесятый", 90: "девяностый",
    100: "сотый", 200: "двухсотый", 300: "трехсотый", 400: "четырехсотый",
    500: "пятисотый", 600: "шестисотый", 700: "семисотый", 800: "восьмисотый",
    900: "девятисотый",
    1000: "тысячный", 2000: "двухтысячный", 3000: "трехтысячный",
    4000: "четырехтысячный", 5000: "пятитысячный", 6000: "шеститысячный",
    7000: "семитысячный", 8000: "восьмитысячный", 9000: "девятитысячный",
}
_ORD_THIRD = {
    "nom": "третий", "gen": "третьего", "dat": "третьему",
    "ins": "третьим", "prep": "третьем",
}

_YEAR_CASES = {"год": "nom", "года": "gen", "году": "prep", "годом": "ins", "годе": "prep"}
_YEAR_SUFFIX_CASES = {"й": "nom", "м": "prep", "го": "gen", "му": "dat"}
_MONTHS_RE = r"(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)"


def _thousand_word(k: int) -> str:
    """тысяча/тысячи/тысяч for a count of thousands (k >= 1)."""
    last, digit = k % 100, k % 10
    if 11 <= last <= 14 or digit not in (1, 2, 3, 4):
        return "тысяч"
    return "тысяча" if digit == 1 else "тысячи"


def _cardinal_words(n: int, feminine: bool = False) -> list[str]:
    """Cardinal numeral in the nominative case (0..999999)."""
    units = _CARD_UNITS_F if feminine else _CARD_UNITS_M
    if n == 0:
        return ["ноль"]
    parts: list[str] = []
    thousands, rem = divmod(n, 1000)
    if thousands:
        if thousands == 1:
            parts.append("тысяча")
        else:
            parts.extend(_cardinal_words(thousands, feminine=True))
            parts.append(_thousand_word(thousands))
    hundreds, rest = divmod(rem, 100)
    if hundreds:
        parts.append(_CARD_HUNDREDS[hundreds])
    if rest:
        if rest < 10:
            parts.append(units[rest])
        elif rest < 20:
            parts.append(_CARD_TEENS[rest - 10])
        else:
            tens, digit = divmod(rest, 10)
            parts.append(_CARD_TENS[tens])
            if digit:
                parts.append(units[digit])
    return parts


def _ordinal_form(nominal: str, case: str) -> str:
    """Decline an ordinal nominative masculine form into the requested case."""
    if nominal == "третий":
        return _ORD_THIRD[case]
    if nominal.endswith("ый") or nominal.endswith("ой"):
        stem, nom_ending = nominal[:-2], nominal[-2:]
    else:
        return nominal
    return stem + {
        "nom": nom_ending, "gen": "ого", "dat": "ому",
        "ins": "ым", "prep": "ом",
    }[case]


def _ordinal_words(n: int, case: str = "nom") -> str:
    """Ordinal numeral: only the last component inflects, the rest stay cardinal."""
    if n <= 0:
        return "нулевой"
    parts: list[str] = []
    thousands, rem = divmod(n, 1000)
    if thousands:
        if rem == 0:
            if (thousands * 1000) in _ORD_NOM:
                return _ordinal_form(_ORD_NOM[thousands * 1000], case)
            if thousands == 1000:
                return _ordinal_form("миллионный", case)
            # Fallback for >= 10000: render cardinal prefix + тысячный.
            if thousands == 1:
                return _ordinal_form("тысячный", case)
            prefix = " ".join(_cardinal_words(thousands, feminine=True))
            return f"{prefix} {_ordinal_form('тысячный', case)}"
        if thousands == 1:
            parts.append("тысяча")
        else:
            parts.extend(_cardinal_words(thousands, feminine=True))
            parts.append(_thousand_word(thousands))
    hundreds, rest = divmod(rem, 100)
    if hundreds:
        if rest == 0:
            parts.append(_ordinal_form(_ORD_NOM[hundreds * 100], case))
            return " ".join(parts)
        parts.append(_CARD_HUNDREDS[hundreds])
    if rest:
        if rest < 20:
            parts.append(_ordinal_form(_ORD_NOM[rest], case))
        else:
            tens, digit = divmod(rest, 10)
            if digit == 0:
                parts.append(_ordinal_form(_ORD_NOM[tens * 10], case))
            else:
                parts.append(_CARD_TENS[tens])
                parts.append(_ordinal_form(_ORD_NOM[digit], case))
    return " ".join(parts)


def normalize_numbers_for_russian_tts(text: str) -> str:
    """Expand numerical expressions into Russian words in the required grammatical form."""
    t = text
    # Years written with «год» in any common case form.
    t = re.sub(
        r"\b(\d{4})\s+(год|года|году|годом|годе)\b",
        lambda m: _ordinal_words(int(m.group(1)), _YEAR_CASES[m.group(2).lower()]) + " " + m.group(2),
        t,
        flags=re.I,
    )
    # Years with a suffix: 1954-й, 2024-м, 1954-го, 1954-му.
    t = re.sub(
        r"\b(\d{4})-(й|м|го|му)\b",
        lambda m: _ordinal_words(int(m.group(1)), _YEAR_SUFFIX_CASES[m.group(2).lower()]),
        t,
        flags=re.I,
    )
    # Dates: day + month -> genitive ordinal + month.
    t = re.sub(
        r"\b(\d{1,2})\s+" + _MONTHS_RE + r"\b",
        lambda m: _ordinal_words(int(m.group(1)), "gen") + " " + m.group(2),
        t,
        flags=re.I,
    )
    # Room / dossier numbers: grammatical case follows the noun form.
    t = re.sub(
        r"\bв\s+номере\s+(\d+)\b",
        lambda m: "в номере " + _ordinal_words(int(m.group(1)), "prep"),
        t,
        flags=re.I,
    )
    t = re.sub(
        r"\bномере\s+(\d+)\b",
        lambda m: "номере " + _ordinal_words(int(m.group(1)), "prep"),
        t,
        flags=re.I,
    )
    t = re.sub(
        r"\bномером\s+(\d+)\b",
        lambda m: "номером " + _ordinal_words(int(m.group(1)), "ins"),
        t,
        flags=re.I,
    )
    t = re.sub(
        r"\bномеру\s+(\d+)\b",
        lambda m: "номеру " + _ordinal_words(int(m.group(1)), "dat"),
        t,
        flags=re.I,
    )
    # Prosody: keep the pause after «номера N» before verbs of sound.
    t = re.sub(
        r"\bномера\s+(\d+)\s+(?=доносится|стучит|звучит|раздается|слышится)\b",
        lambda m: "номера " + " ".join(_cardinal_words(int(m.group(1)))) + ", ",
        t,
        flags=re.I,
    )
    t = re.sub(
        r"\bномера\s+(\d+)\b",
        lambda m: "номера " + " ".join(_cardinal_words(int(m.group(1)))),
        t,
        flags=re.I,
    )
    t = re.sub(
        r"\bномер\s+(\d+)\b",
        lambda m: "номер " + " ".join(_cardinal_words(int(m.group(1)))),
        t,
        flags=re.I,
    )
    # «№ N» for any digit count.
    t = re.sub(
        r"№\s*(\d+)",
        lambda m: "номер " + " ".join(_cardinal_words(int(m.group(1)))),
        t,
    )
    # Context guard: «все» followed by a numeral is the plural pronoun, never «всё».
    t = re.sub(r"\b([Вв])се\s+(?=\d)", lambda m: m.group(1) + "с+е ", t)
    return t
