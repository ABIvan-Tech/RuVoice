"""Anchored repository paths for RuVoice (independent of CWD)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT / "scripts"
DATA_DIR = SCRIPTS_DIR / "data"
DEFAULT_VOICE_SAMPLES_ROOT = ROOT / ".local" / "voice-samples"
DEFAULT_RULES_FILE = DEFAULT_VOICE_SAMPLES_ROOT / "pronunciation_rules.json"
