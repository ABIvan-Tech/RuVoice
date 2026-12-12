"""Chatterbox Multilingual v3 MLX engine adapter."""

import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..audio import apply_smooth_fades
from ..chunker import split_sentences_for_chatterbox
from ..download import ensure_hf_model_downloaded, resolve_hf_model_path
from ..speech_marks import sanitize_speech_marks
from ..stress import prepare_text_for_chatterbox
from .qwen import GenerationCancelled, _maybe_set_seed

DEFAULT_CHATTERBOX_MODEL = "mlx-community/chatterbox-multilingual-v3"
DEFAULT_CHATTERBOX_REVISION = "03565773edd72e949572557597af8063bb49a18a"
MIN_CHATTERBOX_BEAT_SECONDS = 0.25


def load_chatterbox_model(model_id: str | None = None, revision: str | None = None):
    """Load Chatterbox Multilingual v3 MLX model on Apple Silicon Metal GPU."""
    from mlx_audio.tts.utils import load
    try:
        from mlx_audio.tts.utils import DEFAULT_ALLOW_PATTERNS
    except ImportError:
        DEFAULT_ALLOW_PATTERNS = None

    target_id = model_id or DEFAULT_CHATTERBOX_MODEL
    target_rev = revision or (DEFAULT_CHATTERBOX_REVISION if target_id == DEFAULT_CHATTERBOX_MODEL else None)
    resolved_path = resolve_hf_model_path(target_id, revision=target_rev)
    if resolved_path is None and not Path(target_id).expanduser().exists():
        dl = ensure_hf_model_downloaded(
            target_id,
            label="Chatterbox",
            revision=target_rev,
            allow_patterns=DEFAULT_ALLOW_PATTERNS,
        )
        model_ref = dl or target_id
    else:
        model_ref = str(resolved_path) if resolved_path is not None else target_id
    print(f"\n🗣️  Loading Chatterbox Model: {target_id} ({target_rev or 'local'}) on Apple Silicon Metal GPU...")
    t0 = time.time()
    model = load(model_ref)
    print(f"✓ Model loaded in {time.time() - t0:.2f}s\n")
    return model


def synthesize_chatterbox_text(
    model,
    text: str,
    conds,
    no_chunk: bool = False,
    seed: int | None = None,
    cancel_event: threading.Event | None = None,
    on_beat: Callable[[int, int, str], None] | None = None,
) -> tuple[np.ndarray, int]:
    """Synthesize Russian text with Chatterbox (without outer 0.5s padding)."""
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled("Cancelled before synthesis")

    text = sanitize_speech_marks(text, "chatterbox")
    if no_chunk:
        chunks = [text.strip()]
    else:
        chunks = split_sentences_for_chatterbox(text)
        if not chunks:
            chunks = [text.strip()]

    audio_segments: list[np.ndarray] = []
    sr: int | None = None

    for idx, chunk in enumerate(chunks, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled("Cancelled between beats")
        if on_beat is not None:
            on_beat(idx, len(chunks), chunk)

        accented_chunk = prepare_text_for_chatterbox(chunk)
        best_arr: np.ndarray | None = None
        for attempt in range(1, 4):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled("Cancelled during retry")
            if seed is not None:
                _maybe_set_seed(seed + attempt - 1)
            gen = model.generate(
                text=accented_chunk,
                conds=conds,
                lang_code="ru",
                max_new_tokens=600,
                temperature=0.75,
            )
            res = next(gen)
            arr = np.asarray(res.audio)
            if sr is None:
                sr = res.sample_rate
            best_arr = arr
            beat_dur = len(arr) / sr if sr else 0.0
            if beat_dur >= MIN_CHATTERBOX_BEAT_SECONDS and float(np.max(np.abs(arr))) >= 1e-3:
                break
            print(f"      ⚠ Chatterbox beat {idx}/{len(chunks)} attempt {attempt} produced {beat_dur:.2f}s — retrying")

        if best_arr is not None and sr is not None:
            best_arr = apply_smooth_fades(best_arr, sr, in_ms=25.0, out_ms=35.0)
            audio_segments.append(best_arr)
            if idx < len(chunks):
                audio_segments.append(np.zeros(int(sr * 0.25), dtype=best_arr.dtype))

    if not audio_segments or sr is None:
        return np.zeros(0, dtype=np.float32), 24000
    return np.concatenate(audio_segments), sr


def run_chatterbox_engine(tracks_to_run: list[dict], out_dir: Path, force: bool) -> None:
    """Batch-synthesize tracks via Chatterbox MLX into out_dir."""
    model = load_chatterbox_model()

    conditionals_cache = {}
    needed_speakers = {t["speaker"] for t in tracks_to_run}
    for spk in needed_speakers:
        spk_track = next(t for t in tracks_to_run if t["speaker"] == spk)
        print(f"Precomputing Chatterbox conditionals for {spk} ({spk_track['ref_audio'].name})...")
        conditionals_cache[spk] = model.prepare_conditionals(str(spk_track["ref_audio"]), 24000)
    print("✓ Voice conditionals precomputed!\n")

    for t in tracks_to_run:
        out_wav = out_dir / f"{t['id']}.wav"
        if out_wav.exists() and not force:
            dur = sf.info(str(out_wav)).duration
            print(f"⏭  Skipping {t['id']} (already exists: {dur:.1f}s). Use --force to regenerate.")
            continue

        print(f"\n▶ Generating {t['id']} ({t.get('title', '')}) -> Speaker: {t['speaker']}")
        conds = conditionals_cache[t["speaker"]]

        t_start = time.time()
        body_wav, sr = synthesize_chatterbox_text(model, t["text"], conds)

        if len(body_wav) > 0:
            pad_start = np.zeros(int(sr * 0.50), dtype=body_wav.dtype)
            pad_end = np.zeros(int(sr * 0.50), dtype=body_wav.dtype)
            final_wav = np.concatenate([pad_start, body_wav, pad_end])
            final_wav = apply_smooth_fades(final_wav, sr, in_ms=40.0, out_ms=40.0)
            sf.write(str(out_wav), final_wav, sr)
            dur = len(final_wav) / sr
            elapsed = time.time() - t_start
            print(f"   ✓ Synthesized: {out_wav.name} (audio: {dur:.1f}s, elapsed: {elapsed:.1f}s, RTF: {elapsed/dur:.2f}x)")
