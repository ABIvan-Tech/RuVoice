"""Phonetic dehyphenation for single-phonetic-word Russian compound classes."""

import re

# Compass rhumbs (северо-запад, юго-восток, норд-ост, зюйд-вест).
_COMPASS_PREFIX_RE = re.compile(r"\b([сС]\+?еверо|[юЮ]\+?го|[нН]\+?орд|[зЗ]\+?юйд)-")

# по- adverbs (по-прежнему, по-старому): prefix по- is always unstressed.
_PO_ADVERB_RE = re.compile(r"\b[пП]\+?о-")

_ADJ_ENDINGS = r"(?:ый|ий|ой|ая|ое|ым|им|ом|ого|его|ому|ему|ыми|ими|ую|ей|ые|их)"

# Shade/taste compound adjectives with -о/-е linking vowel and >=4-letter first stem.
_SHADE_ADJ_RE = re.compile(
    r"\b(\+?[А-Яа-яЁё+]{4,}[оеОЕ])-(?!\1)(\+?[а-яёА-ЯЁ+]+" + _ADJ_ENDINGS + r")\b"
)


# Compound Russian prepositions (all 8 per Розенталь):
# - Proclitics (unstressed): из-за, из-под, по-за, по-над, по-под, с-под
# - With stressed second part: для-ради, за-ради
_COMPOUND_PREP_RE = re.compile(
    r"(?<![а-яА-ЯёЁ\w+])(\+?(?:[иИ]\+?з|[пП]\+?о|[сС]))-(\+?(?:з\+?а|п\+?од|н\+?ад))\b"
    r"|(?<![а-яА-ЯёЁ\w+])(\+?(?:[дД]л\+?я|[зЗ]\+?а))-(\+?р\+?ади)\b"
)


def _merge_compound_prep(match: re.Match[str]) -> str:
    if match.group(1) is not None:
        return match.group(1).replace("+", "") + match.group(2).replace("+", "")
    return match.group(3).replace("+", "") + match.group(4)


def dehyphenate_stressed(text: str) -> str:
    """Merge intra-word hyphens in single-phonetic-word classes on '+-stressed' text.

    Runs strictly AFTER stress placement so Silero dictionary double stresses survive.
    """
    text = _COMPASS_PREFIX_RE.sub(r"\1", text)
    text = _SHADE_ADJ_RE.sub(r"\1\2", text)
    text = _COMPOUND_PREP_RE.sub(_merge_compound_prep, text)
    text = _PO_ADVERB_RE.sub(lambda m: m.group(0).replace("+", "").replace("-", ""), text)
    return text
