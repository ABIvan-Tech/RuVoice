#!/usr/bin/env python3
"""
RuVoice Unified MLX Voice Generation CLI (Apple Silicon Metal GPU).
Generates Russian speech from a JSON tracks manifest using Qwen3-TTS or Chatterbox.

Usage:
  .venv-mlx/bin/python scripts/voice-scenario-mlx.py --scenario tracks.json --dry-run
  .venv-mlx/bin/python scripts/voice-scenario-mlx.py --scenario tracks.json --engine qwen --out-dir ./out
  .venv-mlx/bin/python scripts/voice-scenario-mlx.py --scenario tracks.json --engine chatterbox --out-dir ./out
"""

import argparse
import json
import sys
from pathlib import Path

from ruvoice import (
    ROOT,
    find_character_voice_sample,
    normalize_key,
    prepare_text_for_chatterbox,
    prepare_text_for_qwen,
)
from ruvoice.engines import run_chatterbox_engine, run_qwen_engine


def load_tracks_manifest(manifest_arg: str) -> tuple[str, str, list[dict]]:
    """Load tracks from a JSON manifest file."""
    p = Path(manifest_arg)
    if not p.is_absolute():
        p_from_root = ROOT / p
        if p_from_root.exists():
            p = p_from_root
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Tracks manifest not found: {manifest_arg}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if "tracks" not in data:
        raise ValueError(f"Manifest {p} must contain a 'tracks' array")
    return data.get("scenario_id", p.stem), data.get("title", p.stem), data["tracks"]


def main():
    parser = argparse.ArgumentParser(description="RuVoice MLX Batch Voice Generation CLI")
    parser.add_argument("--scenario", required=True, help="Path to tracks.json manifest")
    parser.add_argument(
        "--engine",
        choices=["qwen", "chatterbox", "all"],
        default="qwen",
        help="TTS Engine (qwen, chatterbox, or all)",
    )
    parser.add_argument("--track", help="Filter by track ID")
    parser.add_argument("--character", help="Filter by speaker/character ID")
    parser.add_argument("--force", action="store_true", help="Force overwrite existing audio files")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan, discovered voices, and preprocessed text without generating",
    )
    parser.add_argument("--model", help="Override default Qwen model ID")
    parser.add_argument("--out-dir", help="Custom output directory")
    parser.add_argument(
        "--no-chunk",
        action="store_true",
        help="Synthesize full continuous text without sub-chunking into beats",
    )
    args = parser.parse_args()

    scenario_id, scenario_title, tracks = load_tracks_manifest(args.scenario)
    print("\n==================================================")
    print(f"  RuVoice Batch Voicing: {scenario_title} [{scenario_id}]")
    print(f"  Target Engine:         {args.engine.upper()}")
    print(f"  Total Tracks:          {len(tracks)}")
    print("==================================================")

    enriched_tracks = []
    for t in tracks:
        spk = t.get("speaker") or "narrator"
        ref_audio, ref_text = find_character_voice_sample(spk, scenario_hint=scenario_id)
        enriched_tracks.append({**t, "ref_audio": ref_audio, "ref_text": ref_text})

    if args.track:
        enriched_tracks = [t for t in enriched_tracks if t["id"] == args.track]
        if not enriched_tracks:
            print(f"✕ No track matching ID '{args.track}' found.")
            sys.exit(1)

    if args.character:
        enriched_tracks = [
            t for t in enriched_tracks if normalize_key(t["speaker"]) == normalize_key(args.character)
        ]
        if not enriched_tracks:
            print(f"✕ No tracks for character '{args.character}' found.")
            sys.exit(1)

    if args.dry_run:
        print("🔍 DRY RUN PLAN:")
        total_chars = 0
        for i, t in enumerate(enriched_tracks, 1):
            char_count = len(t["text"])
            total_chars += char_count
            prep_qwen = prepare_text_for_qwen(t["text"])[:60]
            prep_chatter = prepare_text_for_chatterbox(t["text"])[:60]
            print(f" [{i:02d}] ID: {t['id']}")
            print(f"      Title:    {t.get('title', 'N/A')}")
            print(f"      Speaker:  {t['speaker']} -> Voice: {t['ref_audio'].name}")
            print(f"      Ref Text: {t['ref_text'][:50]}..." if t["ref_text"] else "      Ref Text: (Whisper fallback)")
            print(f"      Chars:    {char_count}")
            print(f"      Qwen:     {prep_qwen}...")
            print(f"      Chatter:  {prep_chatter}...")
            print()
        print(f"Total Characters across {len(enriched_tracks)} track(s): {total_chars:,}")
        return

    engines_to_run = ["qwen", "chatterbox"] if args.engine == "all" else [args.engine]
    for eng in engines_to_run:
        if args.out_dir:
            out_dir = Path(args.out_dir)
        else:
            engine_folder = "audio-qwen3" if eng == "qwen" else f"audio-{eng}"
            out_dir = ROOT / "out" / scenario_id / engine_folder
        out_dir.mkdir(parents=True, exist_ok=True)

        if eng == "qwen":
            run_qwen_engine(enriched_tracks, out_dir, force=args.force, model_id=args.model, no_chunk=args.no_chunk)
        elif eng == "chatterbox":
            run_chatterbox_engine(enriched_tracks, out_dir, force=args.force)

        print(f"\n🎉 Finished voicing for {scenario_id} via {eng.upper()} in {out_dir}!")


if __name__ == "__main__":
    main()
