"""Voice sample discovery, automatic Whisper preparation, and .txt transcript lookup."""

from dataclasses import dataclass
import gc
import hashlib
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from .download import ensure_hf_model_downloaded, resolve_hf_model_path
from .paths import DEFAULT_VOICE_SAMPLES_ROOT

WHISPER_REPO_ID = "mlx-community/whisper-large-v3-turbo"
WHISPER_REVISION = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"

SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".aac"}
WHISPER_CACHE = Path.home() / ".cache/huggingface/hub/models--mlx-community--whisper-large-v3-turbo"

KNOWN_TRANSCRIPTS = {
    "stanislav": "Стоп. Не выбирай этот голос. Здесь есть тысячи других. Но если тебе нужен голос, который будут слушать до конца, тогда, возможно, ты его уже нашёл.",
    "callum": "Слышь, начальник, ты на меня стрелки не переводи. Я там сидел, сидел, а чужой чемодан я и пальцем не трогал.",
    "fritz": "Туман не прячет мост, он ждёт, когда ты сделаешь шаг. Здесь нет обратного пути, реставратор. Только чёрная вода внизу.",
}

SPEAKER_ALIASES = {
    "narrator": ["narrator", "рассказчик", "stanislav", "narrator-voice"],
    "clerk-august": ["clerk-august", "clerk_august", "clerk", "август", "портье", "портье август", "callum", "sahir"],
    "voice-on-wire": ["voice-on-wire", "voice_on_wire", "phone", "голос", "голос в трубке", "абонент", "трубка", "fritz", "zain", "malakor", "малакор"],
    "arthur-glen": ["arthur-glen", "arthur_glen", "arthur", "артур глен", "драматург", "prince-nur", "prince_nur", "принц нур", "gogi"],
    "mira": ["mira", "мира", "guide"],
    "teo": ["teo", "тео", "pilot"],
    "lev": ["lev", "лев", "mechanic"],
    "naya": ["naya", "найя", "courier"],
    "matvey-orlov": ["matvey-orlov", "matvey_orlov", "orlov", "матвей орлов", "mentor"],
    "elena-voss": ["elena-voss", "elena_voss", "voss", "елена восс", "lead"],
    "arkady-ren": ["arkady-ren", "arkady_ren", "ren", "аркадий рен", "detective"],
    "savva-kroy": ["savva-kroy", "savva_kroy", "kroy", "савва крой", "witness"],
}


@dataclass(frozen=True)
class VoiceSampleInfo:
    id: str
    name: str
    path: Path
    has_transcript: bool
    transcript: str


def normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9а-яё]", "", name.lower())


def read_text_with_fallback(path: Path) -> str:
    """Read a text file trying UTF-8 (with BOM), CP1251, and lossy replacement."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    print(f"⚠ [Voices] Could not cleanly decode {path.name} as UTF-8 or CP1251; using replacement chars.")
    return raw.decode("utf-8", errors="replace")


def read_sample_transcript(audio_file: Path) -> str:
    """Look up a matching .txt transcript next to the audio file or in KNOWN_TRANSCRIPTS."""
    txt_same_stem = audio_file.with_suffix(".txt")
    if txt_same_stem.exists():
        return read_text_with_fallback(txt_same_stem).strip()

    txt_files = sorted(audio_file.parent.glob("*.txt"))
    # Only fall back to a single directory .txt if this is the sole audio file in that folder.
    if len(txt_files) == 1:
        sibling_audios = [
            p for p in audio_file.parent.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
        ]
        if len(sibling_audios) == 1:
            return read_text_with_fallback(txt_files[0]).strip()

    stem_key = normalize_key(audio_file.stem)
    for k, text in KNOWN_TRANSCRIPTS.items():
        if k in stem_key:
            return text
    return ""


MAX_OPTIMAL_REF_SECONDS = 12.0


def prepare_optimal_reference_clip(
    audio_file: Path,
    cache_dir: Path,
    max_seconds: float = MAX_OPTIMAL_REF_SECONDS,
) -> Path:
    """Return a <= max_seconds reference clip, picking the clearest speech window if longer."""
    try:
        info = sf.info(str(audio_file))
        duration = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
    except Exception:
        return audio_file

    if duration <= max_seconds or duration <= 0.0:
        return audio_file

    stat = audio_file.stat()
    key_raw = f"{audio_file.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{max_seconds:.2f}"
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_wav = cache_dir / f"ref_{digest}_{int(round(max_seconds))}s.wav"
    if cached_wav.is_file() and cached_wav.stat().st_size > 0:
        return cached_wav

    try:
        audio, sr = sf.read(str(audio_file), dtype="float32", always_2d=True)
    except Exception:
        return audio_file

    if sr <= 0 or len(audio) == 0:
        return audio_file

    mono = audio.mean(axis=1)
    win_samples = int(round(max_seconds * sr))
    if len(mono) <= win_samples:
        return audio_file

    step = max(1, int(round(0.5 * sr)))
    best_start = 0
    best_energy = -1.0
    for start in range(0, len(mono) - win_samples + 1, step):
        seg = mono[start : start + win_samples]
        energy = float(np.mean(seg * seg))
        if energy > best_energy:
            best_energy = energy
            best_start = start

    clipped = audio[best_start : best_start + win_samples]
    if clipped.shape[1] == 1:
        clipped = clipped[:, 0]
    sf.write(str(cached_wav), clipped, sr, format="WAV", subtype="PCM_16")
    return cached_wav


def _find_whisper_model() -> str:
    pinned_snapshot = WHISPER_CACHE / "snapshots" / WHISPER_REVISION
    if pinned_snapshot.exists():
        return str(pinned_snapshot)
    resolved = resolve_hf_model_path(WHISPER_REPO_ID, revision=WHISPER_REVISION)
    if resolved is not None:
        return str(resolved)
    return WHISPER_REPO_ID


def ensure_russian_transcript(audio_file: Path, transcriber=None, on_progress=None) -> str:
    """Prepare a Voice Sample for Qwen3-TTS.

    - Returns existing .txt transcript if present.
    - If already marked non-Russian (.nonru), returns '' so Qwen uses x-vector mode.
    - Otherwise transcribes once with MLX Whisper:
      - Russian samples get a cached .txt file for high-fidelity ICL cloning.
      - Non-Russian samples get a .nonru marker and return '' (x-vector mode).
    """
    existing = read_sample_transcript(audio_file)
    if existing:
        return existing

    nonru_marker = audio_file.with_suffix(".nonru")
    if nonru_marker.exists():
        return ""

    if transcriber is not None:
        result = transcriber(audio_file)
    else:
        import mlx_whisper

        model_ref = _find_whisper_model()
        if model_ref == WHISPER_REPO_ID:
            downloaded = ensure_hf_model_downloaded(
                WHISPER_REPO_ID,
                label="Whisper",
                revision=WHISPER_REVISION,
                required_files=("config.json", "weights.safetensors"),
                on_progress=on_progress,
            )
            model_ref = downloaded or _find_whisper_model()
        print(f"🎧 [Voice Prep] Transcribing '{audio_file.name}' with Whisper ({model_ref})...")
        result = mlx_whisper.transcribe(
            str(audio_file),
            path_or_hf_repo=model_ref,
            condition_on_previous_text=False,
        )
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass

    lang = str(result.get("language") or "").lower()
    text = str(result.get("text") or "").strip()

    if lang == "ru" and text:
        txt_path = audio_file.with_suffix(".txt")
        try:
            txt_path.write_text(text, encoding="utf-8")
            print(f"✓ [Voice Prep] Saved Russian transcript: {txt_path.name}")
        except Exception as e:
            print(f"⚠ [Voice Prep] Could not write {txt_path}: {e}")
        return text

    try:
        nonru_marker.write_text(lang or "unknown", encoding="utf-8")
        print(f"✓ [Voice Prep] Sample '{audio_file.name}' is '{lang or 'unknown'}' -> using x-vector mode")
    except Exception:
        pass
    return ""


def scan_voice_folder(folder: Path, max_depth: int = 2) -> list[VoiceSampleInfo]:
    """Scan a user-selected folder (up to max_depth) for .wav/.mp3/.aac Voice Samples."""
    root = folder.expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Voice folder does not exist: {root}")

    results: list[VoiceSampleInfo] = []
    seen_paths: set[Path] = set()

    def walk(cur: Path, depth: int) -> None:
        for entry in sorted(cur.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            resolved = entry.resolve()
            if not resolved.is_relative_to(root):
                continue
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                rel = entry.relative_to(root)
                sample_id = str(rel.with_suffix("")).replace("\\", "/")
                display_name = entry.parent.name if entry.parent != root else entry.stem
                if entry.parent != root and entry.stem.lower() not in {"sample", "voice", "ref", "audio"}:
                    display_name = f"{entry.parent.name}/{entry.stem}"
                try:
                    transcript = read_sample_transcript(resolved)
                except Exception as e:
                    print(f"⚠ [Voices] Could not read transcript for {resolved.name}: {e}")
                    transcript = ""
                results.append(
                    VoiceSampleInfo(
                        id=sample_id,
                        name=display_name,
                        path=resolved,
                        has_transcript=bool(transcript),
                        transcript=transcript,
                    )
                )
            elif entry.is_dir() and depth < max_depth:
                walk(entry, depth + 1)

    walk(root, 0)
    return results


def find_character_voice_sample(
    speaker_id: str,
    scenario_hint: str | None = None,
    samples_root: Path | None = None,
) -> tuple[Path, str]:
    """Find reference audio file and its transcript for a speaker ID or alias."""
    root = samples_root or DEFAULT_VOICE_SAMPLES_ROOT
    norm_id = normalize_key(speaker_id)

    canonical_id = speaker_id
    for can_id, aliases in SPEAKER_ALIASES.items():
        if any(normalize_key(a) == norm_id for a in aliases):
            canonical_id = can_id
            break

    search_dirs = [d for d in root.rglob("*") if d.is_dir()] if root.exists() else []

    candidates: list[tuple[int, Path]] = []
    for d in search_dirs:
        dir_norm = normalize_key(d.name)
        if dir_norm == normalize_key(canonical_id) or dir_norm == norm_id:
            score = 10
            if scenario_hint and normalize_key(scenario_hint) in normalize_key(str(d)):
                score += 50
            candidates.append((score, d))

    if not candidates:
        for d in search_dirs:
            dir_norm = normalize_key(d.name)
            if dir_norm and (dir_norm in norm_id or norm_id in dir_norm):
                candidates.append((5, d))

    candidates.sort(key=lambda x: x[0], reverse=True)

    audio_file: Path | None = None
    ref_dir: Path | None = None
    if candidates:
        ref_dir = candidates[0][1]
        for ext in [".mp3", ".wav", ".aac"]:
            files = list(ref_dir.glob(f"*{ext}"))
            if files:
                audio_file = files[0]
                break

    if not audio_file and (root / "All").exists():
        for ext in [".mp3", ".wav"]:
            for f in (root / "All").rglob(f"*{ext}"):
                if normalize_key(canonical_id) in normalize_key(f.stem):
                    audio_file = f
                    ref_dir = f.parent
                    break
            if audio_file:
                break

    if not audio_file:
        raise FileNotFoundError(
            f"Could not locate voice sample for speaker '{speaker_id}' (canonical: '{canonical_id}') in {root}"
        )

    ref_text = read_sample_transcript(audio_file)
    if not ref_text and ref_dir:
        txt_files = list(ref_dir.glob("*.txt"))
        if txt_files:
            ref_text = read_text_with_fallback(txt_files[0]).strip()

    if not ref_text:
        for k, text in KNOWN_TRANSCRIPTS.items():
            if k in normalize_key(audio_file.name) or k in normalize_key(canonical_id):
                ref_text = text
                break

    return audio_file, ref_text
