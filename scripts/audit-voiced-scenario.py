#!/usr/bin/env python3
"""
audit-voiced-scenario.py — transcription audit of generated scenario voice tracks.

Transcribes every voiced track with MLX Whisper and reports word-level
differences against the authored text. Use it after a regeneration run to catch
silent synthesis failures that the pipeline cannot detect on its own:

  - a degenerate beat: MLX TTS occasionally returns a ~0.1s click instead of
    speech (run_qwen_engine retries it, but the retry may still fail), which
    Whisper renders as the hallucination «Продолжение следует»;
  - dropped phrases and wrong words caused by autoregressive drift.

The comparison is bag-of-words and number-insensitive, so expect a few false
positives from ASR formatting (word splits, «дорога»/«рога», digits vs words).
Treat the report as a review queue, not a pass/fail gate.

Usage (from the repository root, with the MLX venv):
  .venv-mlx/bin/python scripts/audit-voiced-scenario.py --scenario room_666
  .venv-mlx/bin/python scripts/audit-voiced-scenario.py --scenario room_666 --track bridge
"""

import argparse
import json
import re
import sys
from pathlib import Path

import mlx_whisper
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
VOICED_DIR = ROOT / ".local" / "voiced-scenarios"
WHISPER_CACHE = Path.home() / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo"

NUMBER_WORDS = {
    'ноль', 'один', 'два', 'три', 'четыре', 'пять', 'шесть', 'семь', 'восемь', 'девять',
    'десять', 'одиннадцать', 'двенадцать', 'тринадцать', 'четырнадцать', 'пятнадцать',
    'шестнадцать', 'семнадцать', 'восемнадцать', 'девятнадцать', 'двадцать', 'тридцать',
    'сорок', 'пятьдесят', 'шестьдесят', 'семьдесят', 'восемьдесят', 'девяносто',
    'сто', 'двести', 'триста', 'четыреста', 'пятьсот', 'шестьсот', 'семьсот', 'восемьсот',
    'девятьсот', 'тысяча', 'тысячи', 'шестом', 'шестой', 'сорока',
}
HALLUCINATION_SIGNATURE = {'продолжение', 'следует'}
ONSET_INTERJECTIONS = {'о', 'э', 'а', 'у', 'и', 'ну', 'ох', 'эх'}


def find_whisper_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    snapshots = sorted(WHISPER_CACHE.glob("snapshots/*"))
    if snapshots:
        return str(snapshots[-1])
    return "mlx-community/whisper-large-v3-turbo"


def norm_words(text: str) -> list[str]:
    text = text.lower().replace('ё', 'е')
    text = re.sub(r'[^а-яa-z0-9 ]+', ' ', text)
    return [w for w in text.split() if w]


def strip_numbers(words: list[str]) -> list[str]:
    return [w for w in words if w not in NUMBER_WORDS and not w.isdigit()]


def audit_track(wav: Path, text: str, model: str) -> dict:
    # Trim the trailing silence pad before transcribing: Whisper tends to invent
    # «Продолжение следует» and other continuation phrases over the tail silence.
    audio, sr = sf.read(str(wav), dtype="float32")
    loud = np.nonzero(np.abs(audio) > 0.01)[0]
    if len(loud):
        audio = audio[:min(len(audio), loud[-1] + int(0.1 * sr))]
    # condition_on_previous_text=False suppresses repetition/loop hallucinations.
    result = mlx_whisper.transcribe(audio, path_or_hf_repo=model, language="ru",
                                    condition_on_previous_text=False)
    src = strip_numbers(norm_words(text))
    got = strip_numbers(norm_words(result.get("text", "")))
    missing = [w for w in src if w not in got]
    extra = [w for w in got if w not in src]
    # Onset vocalization: the synthesizer occasionally prepends a breathy vowel
    # («О, вот и славно...») before the first word; Whisper renders it as an
    # interjection that is absent from the source.
    onset_artifact = bool(got and src) and got[0] in ONSET_INTERJECTIONS \
        and got[0] != src[0]
    suspicious = (bool(HALLUCINATION_SIGNATURE & set(got)) or len(missing) >= 3
                  or onset_artifact)
    return {"missing": missing, "extra": extra, "suspicious": suspicious,
            "onset_artifact": onset_artifact,
            "transcript": result.get("text", "").strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True,
                        help="scenario folder name under .local/voiced-scenarios/")
    parser.add_argument("--engine-dir", default="audio-qwen3",
                        help="engine subfolder with generated .wav files (default: audio-qwen3)")
    parser.add_argument("--track", help="audit only one track id")
    parser.add_argument("--whisper-model", help="local snapshot path or HF repo id")
    parser.add_argument("--json-out", help="write full report as JSON")
    args = parser.parse_args()

    scenario_dir = VOICED_DIR / args.scenario
    manifest_path = scenario_dir / "tracks.json"
    if not manifest_path.exists():
        sys.exit(f"✕ No tracks.json at {manifest_path}")
    tracks = json.loads(manifest_path.read_text(encoding="utf-8"))["tracks"]
    if args.track:
        tracks = [t for t in tracks if t["id"] == args.track]
        if not tracks:
            sys.exit(f"✕ No track '{args.track}' in {manifest_path}")

    model = find_whisper_model(args.whisper_model)
    wav_dir = scenario_dir / args.engine_dir
    report = []
    print(f"Auditing {len(tracks)} track(s) of '{args.scenario}' with {model} ...")
    for track in tracks:
        wav = wav_dir / f"{track['id']}.wav"
        if not wav.exists():
            print(f"  ⚠ {track['id']}: no wav at {wav}")
            continue
        row = {"id": track["id"], **audit_track(wav, track["text"], model)}
        report.append(row)
        flag = "⚠ SUSPICIOUS" if row["suspicious"] else "ok"
        print(f"  {flag:14} {track['id']}: missing={row['missing']} extra={row['extra']}")

    suspicious = [r for r in report if r["suspicious"]]
    print(f"\nAudited {len(report)} track(s); suspicious: {len(suspicious)}")
    if suspicious:
        print("Re-run those tracks (--force --track <id>) and re-audit.")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print(f"Full report: {args.json_out}")


if __name__ == "__main__":
    main()
