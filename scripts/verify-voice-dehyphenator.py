#!/usr/bin/env python3
"""
verify-voice-dehyphenator.py — verification for the phonetic dehyphenator seam
in scripts/voice-scenario-mlx.py.

The dehyphenator removes intra-word hyphens in compound classes that form a single
phonetic word in Russian orthoepy (compass rhumbs, shade adjectives with -о/-е
linking vowel), strictly AFTER Silero stress placement, so dictionary stresses
survive (се́веро-за́паде -> се́вероза́паде) instead of the RNN guessing stress on a
non-word (северозапа́де).

Modes:
  --record    record the golden baseline of Qwen preprocessing over every voiced
              text in content/ into .local/voice-samples/dehyphenator-golden.json
  --check     (default) run unit tests, then compare current preprocessing against
              the baseline. Passes only if every difference is a pure
              dehyphenation/stress change (same letters after stripping hyphens
              and combining acutes); any letter-level difference fails.

Run from the repository root with the MLX venv:
  .venv-mlx/bin/python scripts/verify-voice-dehyphenator.py --record
  .venv-mlx/bin/python scripts/verify-voice-dehyphenator.py --check
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ruvoice as vs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / ".local" / "voice-samples" / "dehyphenator-golden.json"
ACUTE = "\u0301"


def load_pipeline():
    return vs


def collect_corpus() -> dict:
    """Every Russian text that can go through the voice pipeline:
    intro slides, endings, scene entry texts and message.enqueue texts."""
    texts = {}
    for sj in sorted((ROOT / "content").rglob("scenario.json")):
        sdir = sj.parent
        rel = str(sdir.relative_to(ROOT))
        try:
            data = json.loads(sj.read_text(encoding="utf-8"))
        except Exception:
            continue
        for i, slide in enumerate(data.get("presentation", {}).get("intro", {}).get("slides", []), 1):
            t = (slide.get("text") or "").strip()
            if t:
                texts[f"{rel}::intro_{i}"] = t
        for i, e in enumerate(data.get("endings", []), 1):
            t = " ".join(p for p in [(e.get("summary") or "").strip(),
                                     (e.get("hook") or "").strip()] if p)
            if t:
                texts[f"{rel}::ending_{i}"] = t
        for sf in sorted(sdir.glob("scenes/*.json")):
            srel = str(sf.relative_to(ROOT))
            try:
                sc = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            t = (sc.get("entry_text") or "").strip()
            if t:
                texts[f"{srel}::entry"] = t
            msg_i = 0
            for eff in sc.get("on_enter", []):
                if eff.get("effect") == "message.enqueue":
                    t2 = (eff.get("text") or "").strip()
                    if t2:
                        msg_i += 1
                        texts[f"{srel}::msg_{msg_i}_{eff.get('binding_id', 'x')}"] = t2
            for obj in sc.get("objectives", []):
                for ok, opt in (obj.get("option_details") or {}).items():
                    for eff in (opt or {}).get("effects", []):
                        if eff.get("effect") == "message.enqueue":
                            t3 = (eff.get("text") or "").strip()
                            if t3:
                                msg_i += 1
                                texts[f"{srel}::choice_{ok}_{msg_i}_{eff.get('binding_id', 'x')}"] = t3
    return texts


def strip_stress_and_hyphens(word: str) -> str:
    """Normalize a word for the letter-invariant comparison: drop combining
    acutes, plain '+' stress marks and intra-word hyphens."""
    return word.replace(ACUTE, "").replace("+", "").replace("-", "")


# ---------------------------------------------------------------------------
# Unit tests for dehyphenate_stressed (+tolerant regexes on stressed text)
# ---------------------------------------------------------------------------

UNIT_POSITIVE = [
    # (stressed input, expected)
    ("с+еверо-з+ападе", "с+евероз+ападе"),
    ("С+еверо-З+апад", "С+евероЗ+апад"),
    ("с+еверо-з+ападного", "с+евероз+ападного"),
    ("+юго-вост+ока", "+юговост+ока"),
    ("ю+го-з+ападнее", "ю+гоз+ападнее"),
    ("н+орд-+ост", "н+орд+ост"),
    ("з+юйд-в+есте", "з+юйдв+есте"),
    ("мол+очно-б+елый", "мол+очноб+елый"),
    ("Мол+очно-б+елого", "Мол+очноб+елого"),
    ("т+емно-с+иний", "т+емнос+иний"),
    ("м+ертвенно-б+елым", "м+ертвенноб+елым"),
    ("г+орько-сол+ёный", "г+орькосол+ёный"),
    # по- adverbs: merge AND drop the always-unstressed prefix stress
    ("п+о-пр+ежнему", "попр+ежнему"),
    ("п+о-ст+арому", "пост+арому"),
    ("п+о-челов+ечески", "почелов+ечески"),
    ("П+о-друг+ому", "Подруг+ому"),
    # compound prepositions (all 8 per Розенталь): merge to single phonetic word
    ("+из-з+а", "изза"),
    ("Из-з+а", "Изза"),
    ("+из-п+од", "изпод"),
    ("п+о-з+а", "поза"),
    ("п+о-н+ад", "понад"),
    ("п+о-п+од", "попод"),
    ("с-п+од", "спод"),
    ("дл+я-р+ади", "дляр+ади"),
    ("з+а-р+ади", "зар+ади"),
]

UNIT_NEGATIVE = [
    # particles: clean_monosyllabic must keep seeing hyphen-separated parts
    "кт+о-то",
    "гд+е-ниб+удь",
    "к+ое-к+ак",
    "Чт+о-либо",
    # noun-noun and title-like compounds: adjective-ending guard must hold
    "Слов+о-триггер",
    "шт+аб-кварт+ира",
    "шк+олы-т+юрьмы",
    "пл+ащ-пал+атка",
    "папь+е-маш+е",
    "кр+ест-н+акрест",
    # reduplication and particles with -таки
    "вс+ё-т+аки",
    "тих+о-тих+о",
    # words that merely START with по- (guard: rule requires the hyphen)
    "п+одв+одка",
    "п+олы",
    # ordinal designations: two intonation units, must stay hyphenated
    "Шест+ая-втор+ая",
    # proper names
    "Нью-Б+ёрн",
    "Юнь-ши",
    # known limitation: -я linking vowel is out of the class (шестая-вторая guard)
    "+иссиня-ч+ёрный",
]


def run_unit_tests(vs) -> tuple[int, int]:
    """Returns (failures, total)."""
    failures = 0
    total = 0
    for src, expected in UNIT_POSITIVE:
        total += 1
        got = vs.dehyphenate_stressed(src)
        if got != expected:
            failures += 1
            print(f"  ✕ UNIT positive: {src!r} -> {got!r}, expected {expected!r}")
    for src in UNIT_NEGATIVE:
        total += 1
        got = vs.dehyphenate_stressed(src)
        if got != src:
            failures += 1
            print(f"  ✕ UNIT negative: {src!r} -> {got!r}, must stay unchanged")
    # End-to-end contract on the full Qwen preprocessing path.
    total += 1
    e2e = vs.prepare_text_for_qwen("Стрелка замирает на северо-западе, молочно-белый туман.")
    if "се́вероза́паде" not in e2e or "моло́чнобе́лый" not in e2e:
        failures += 1
        print(f"  ✕ UNIT e2e: {e2e!r} lacks нормативные двойные ударения")
    total += 1
    e2e_guard = vs.prepare_text_for_qwen("Он шёл по-прежнему быстро, кто-то молчал из-за двери.")
    if "по́" in e2e_guard or "по-прежнему" in e2e_guard:
        failures += 1
        print(f"  ✕ UNIT e2e guard: {e2e_guard!r} contains по́пре́жнему regression or unmerged по-")
    return failures, total


# ---------------------------------------------------------------------------
# Unit tests for the numeral engine (normalize_numbers_for_russian_tts)
# ---------------------------------------------------------------------------

NUMERAL_CASES = [
    # years with the word «год» and with suffixes
    ("за 1954 год", "за тысяча девятьсот пятьдесят четвертый год"),
    ("1954-й", "тысяча девятьсот пятьдесят четвертый"),
    ("в октябре 1954 года", "в октябре тысяча девятьсот пятьдесят четвертого года"),
    ("1954 году", "тысяча девятьсот пятьдесят четвертом году"),
    ("1934 году", "тысяча девятьсот тридцать четвертом году"),
    ("записей смерти 2018 года", "записей смерти две тысячи восемнадцатого года"),
    ("приказа 2016 года", "приказа две тысячи шестнадцатого года"),
    ("в 2024-м", "в две тысячи двадцать четвертом"),
    ("2026 год", "две тысячи двадцать шестой год"),
    ("2000 году", "двухтысячном году"),
    # dates
    ("14 октября", "четырнадцатого октября"),
    ("3 сентября", "третьего сентября"),
    ("31 декабря", "тридцать первого декабря"),
    # room/dossier numbers and «№» in any digit count
    ("в номере 666", "в номере шестьсот шестьдесят шестом"),
    ("номере 666", "номере шестьсот шестьдесят шестом"),
    ("номер 666", "номер шестьсот шестьдесят шесть"),
    ("номера 666", "номера шестьсот шестьдесят шесть"),
    ("номер 604", "номер шестьсот четыре"),
    ("№ 44", "номер сорок четыре"),
    ("№ 4", "номер четыре"),
    ("№ 6", "номер шесть"),
    ("№ 12", "номер двенадцать"),
    ("в номере 305", "в номере триста пятом"),
    ("номером 44", "номером сорок четвертым"),
    ("номеру 666", "номеру шестьсот шестьдесят шестому"),
    # contexts that must stay untouched
    ("в 21:17", "в 21:17"),
    ("рация 6-2", "рация 6-2"),
    ("Контур 14", "Контур 14"),
    # uppercase year nouns should not crash
    ("1954 Года", "тысяча девятьсот пятьдесят четвертого Года"),
]


def run_chunker_and_voice_tests(vs_mod) -> tuple[int, int]:
    """Verify long-sentence fallback chunking and universal voice folder scanning."""
    failures = 0
    total = 0

    total += 1
    long_sent = "Первый очень длинный фрагмент без двоеточий и союзных запятых продолжает идти вперёд по коридору к старой двери у самого края."
    beats = vs_mod.split_sentence_into_beats(long_sent, max_chars=60)
    if len(beats) < 2 or any(len(b[0]) > 75 for b in beats):
        failures += 1
        print(f"  ✕ CHUNKER fallback: expected >=2 short beats, got {beats!r}")

    total += 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "narrator.wav").write_bytes(b"RIFF")
        (root / "narrator.txt").write_text("Привет мир", encoding="utf-8")
        sub = root / "algenib"
        sub.mkdir()
        (sub / "sample.mp3").write_bytes(b"ID3")
        voices = vs_mod.scan_voice_folder(root)
        by_id = {v.id: v for v in voices}
        if "narrator" not in by_id or not by_id["narrator"].has_transcript or "algenib/sample" not in by_id:
            failures += 1
            print(f"  ✕ VOICE SCANNER: unexpected scan result {voices!r}")

    total += 1
    user_stress_sample = vs_mod.prepare_text_for_qwen("Внутри был красный атла́с, а не а́тлас и замо́к.")
    if "атла́с" not in user_stress_sample or "а́тлас" not in user_stress_sample or "\u0301\u0301" in user_stress_sample or "а́тла́с" in user_stress_sample:
        failures += 1
        print(f"  ✕ USER STRESS preservation: {user_stress_sample!r}")

    return failures, total


def run_numeral_tests(vs) -> tuple[int, int]:
    """Returns (failures, total)."""
    failures = 0
    for src, expected in NUMERAL_CASES:
        got = vs.normalize_numbers_for_russian_tts(src)
        if got != expected:
            failures += 1
            print(f"  ✕ NUMERAL: {src!r} -> {got!r}, expected {expected!r}")
    return failures, len(NUMERAL_CASES)



def word_pairs(old: str, new: str) -> list[tuple[str, str]]:
    """Pair up changed words between two preprocessed strings."""
    pairs = []
    for a, b in zip(old.split(), new.split()):
        if a != b:
            pairs.append((a, b))
    return pairs


def classify_change(old_word: str, new_word: str) -> str:
    """expected  — same letters after stripping stress marks and hyphens
       unexpected — letters themselves changed (pipeline corruption)."""
    if strip_stress_and_hyphens(old_word) == strip_stress_and_hyphens(new_word):
        return "expected"
    return "unexpected"


def cmd_record(vs) -> int:
    corpus = collect_corpus()
    print(f"Recording golden baseline over {len(corpus)} voiced texts from content/ ...")
    entries = {}
    for i, (key, text) in enumerate(corpus.items(), 1):
        entries[key] = vs.prepare_text_for_qwen(text)
        if i % 25 == 0:
            print(f"  ... {i}/{len(corpus)}")
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(
        {"corpus_items": len(corpus), "entries": entries},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"✓ Baseline saved: {BASELINE} ({len(entries)} entries)")
    return 0


def cmd_check(vs) -> int:
    print("== Unit tests ==")
    failures, total = run_unit_tests(vs)
    print(f"  unit: {total - failures}/{total} passed")
    if failures:
        return 1
    num_failures, num_total = run_numeral_tests(vs)
    print(f"  numerals: {num_total - num_failures}/{num_total} passed")
    if num_failures:
        return 1
    cv_failures, cv_total = run_chunker_and_voice_tests(vs)
    print(f"  chunker & voices: {cv_total - cv_failures}/{cv_total} passed")
    if cv_failures:
        return 1

    if not BASELINE.exists():
        if not (ROOT / "content").exists():
            print("\n✓ PASS: unit tests green (no content/ corpus or baseline to diff)")
            return 0
        print(f"✕ No baseline at {BASELINE}; run --record first")
        return 1
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    print(f"\n== Golden diff vs baseline ({baseline['corpus_items']} texts) ==")
    corpus = collect_corpus()
    expected_changes = []
    unexpected = []
    missing = set(baseline["entries"]) - set(corpus)
    added = set(corpus) - set(baseline["entries"])
    for key in sorted(set(corpus) & set(baseline["entries"])):
        old = baseline["entries"][key]
        new = vs.prepare_text_for_qwen(corpus[key])
        if new == old:
            continue
        for ow, nw in word_pairs(old, new):
            cls = classify_change(ow, nw)
            if cls == "expected":
                expected_changes.append((key, ow, nw))
            else:
                unexpected.append((key, ow, nw))
    if missing:
        print(f"  ⚠ {len(missing)} baseline texts missing from corpus (content changed?)")
        for k in sorted(missing)[:5]:
            print(f"    - {k}")
    if added:
        print(f"  ⚠ {len(added)} new corpus texts not in baseline")
    print(f"\n  Expected dehyphenation changes: {len(expected_changes)}")
    for key, ow, nw in expected_changes:
        print(f"    {ow}  ->  {nw}   [{key.split('::')[0]}]")
    if unexpected:
        print(f"\n  ✗ UNEXPECTED letter-level changes: {len(unexpected)}")
        for key, ow, nw in unexpected[:20]:
            print(f"    {ow}  ->  {nw}   [{key}]")
        return 1
    if not expected_changes and not added and not missing:
        print("  (no differences — baseline already matches)")
    print("\n✓ PASS: unit tests green, every golden diff is a pure dehyphenation/stress change")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", action="store_true",
                        help="record golden baseline of preprocessing over content/")
    parser.add_argument("--check", action="store_true", default=True,
                        help="run unit tests and diff against baseline (default)")
    args = parser.parse_args()
    vs = load_pipeline()
    if args.record:
        sys.exit(cmd_record(vs))
    sys.exit(cmd_check(vs))


if __name__ == "__main__":
    main()
