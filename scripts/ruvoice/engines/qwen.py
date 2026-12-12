"""Qwen3-TTS MLX engine adapter with beat chunking, lookahead ellipsis, and click-retry."""

import re
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..audio import apply_smooth_fades
from ..chunker import split_paragraphs_for_qwen
from ..download import ensure_hf_model_downloaded, resolve_hf_model_path
from ..numerals import normalize_numbers_for_russian_tts
from ..speech_marks import sanitize_speech_marks
from ..stress import prepare_text_for_qwen

DEFAULT_QWEN_MODEL = "siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
DEFAULT_QWEN_REVISION = "c16b3af3db3095120efc1ebb73f6522442bcb3b1"
DEFAULT_VOICE_DESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
DEFAULT_VOICE_DESIGN_REVISION = "f90d617701d9f7f4ca499291e0b57f2b3c2fd2ee"
# Qwen3-TTS occasionally returns a ~0.1s click instead of speech; retry shorter beats.
MIN_BEAT_AUDIO_SECONDS = 0.3


class GenerationCancelled(Exception):
    """Raised when an active synthesis job is cancelled."""


def _maybe_set_seed(seed: int | None) -> None:
    if seed is None:
        return
    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except Exception:
        pass


def _load_mlx_qwen_variant(
    target_id: str,
    target_rev: str | None,
    label: str,
):
    """Resolve/download and load a Qwen3-TTS MLX model variant."""
    from mlx_audio.tts.utils import load_model
    try:
        from mlx_audio.tts.utils import DEFAULT_ALLOW_PATTERNS
    except ImportError:
        DEFAULT_ALLOW_PATTERNS = None

    resolved_path = resolve_hf_model_path(target_id, revision=target_rev)
    if resolved_path is None and not Path(target_id).expanduser().exists():
        dl = ensure_hf_model_downloaded(
            target_id,
            label=label,
            revision=target_rev,
            allow_patterns=DEFAULT_ALLOW_PATTERNS,
        )
        model_ref = dl or target_id
    else:
        model_ref = str(resolved_path) if resolved_path is not None else target_id
    print(f"\n🚀 Loading {label} Model: {target_id} ({target_rev or 'local'}) on Apple Silicon Metal GPU...")
    t0 = time.time()
    model = load_model(model_ref)
    print(f"✓ Model loaded in {time.time() - t0:.2f}s")
    return model


def load_qwen_model(model_id: str | None = None, revision: str | None = None):
    """Load Qwen3-TTS MLX model on Apple Silicon Metal GPU."""
    target_id = model_id or DEFAULT_QWEN_MODEL
    target_rev = revision or (DEFAULT_QWEN_REVISION if target_id == DEFAULT_QWEN_MODEL else None)
    model = _load_mlx_qwen_variant(target_id, target_rev, label="Qwen3-TTS")
    t_warm = time.time()
    print("🔥 Warming up Qwen3-TTS Metal kernels...")
    try:
        for _ in model.generate(text="Проверка звука...", lang_code="ru", verbose=False):
            pass
        print(f"✓ Warmup finished in {time.time() - t_warm:.2f}s\n")
    except Exception as e:
        print(f"⚠ Warmup skipped ({e})\n")
    return model


def load_voice_design_model(model_id: str | None = None, revision: str | None = None):
    """Load Qwen3-TTS VoiceDesign MLX model on Apple Silicon Metal GPU."""
    target_id = model_id or DEFAULT_VOICE_DESIGN_MODEL
    target_rev = revision or (
        DEFAULT_VOICE_DESIGN_REVISION if target_id == DEFAULT_VOICE_DESIGN_MODEL else None
    )
    return _load_mlx_qwen_variant(target_id, target_rev, label="Qwen3-TTS VoiceDesign")


def synthesize_qwen_text(
    model,
    text: str,
    ref_audio: Path,
    ref_text: str = "",
    no_chunk: bool = False,
    max_chars: int = 110,
    seed: int | None = None,
    use_stress: bool = True,
    cancel_event: threading.Event | None = None,
    on_beat: Callable[[int, int, str], None] | None = None,
) -> tuple[np.ndarray, int]:
    """Synthesize Russian text into a single waveform (without outer 0.5s padding)."""
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled("Cancelled before synthesis")

    text = sanitize_speech_marks(text, "qwen")
    preprocessed_text = (
        prepare_text_for_qwen(text)
        if use_stress
        else normalize_numbers_for_russian_tts(text)
    )
    if no_chunk:
        chunks = [(preprocessed_text, 0.0)]
    else:
        chunks = split_paragraphs_for_qwen(
            preprocessed_text,
            sent_pause=0.45,
            clause_pause=0.35,
            para_pause=0.65,
            max_chars=max_chars,
        )
        if not chunks:
            chunks = [(preprocessed_text, 0.0)]

    audio_segments: list[np.ndarray] = []
    sr: int | None = None

    for idx, (chunk_text, pause_after) in enumerate(chunks, 1):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled("Cancelled between beats")
        if on_beat is not None:
            on_beat(idx, len(chunks), chunk_text)

        gen_text = chunk_text.strip()
        clean_text = re.sub(r"[,:;.\-—\s]+$", "", gen_text)
        gen_text = clean_text + "..."

        chunk_audios: list[np.ndarray] = []
        beat_dur = 0.0
        for attempt in range(1, 4):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled("Cancelled during retry")
            if seed is not None:
                _maybe_set_seed(seed + attempt - 1)
            gen = model.generate(
                text=gen_text,
                ref_audio=str(ref_audio),
                ref_text=ref_text if ref_text else None,
                lang_code="ru",
                verbose=False,
            )
            chunk_audios = []
            for res in gen:
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelled("Cancelled mid-beat")
                arr = np.asarray(res.audio)
                if sr is None:
                    sr = res.sample_rate
                chunk_audios.append(arr)
            beat_dur = sum(len(a) for a in chunk_audios) / sr if (chunk_audios and sr) else 0.0
            if beat_dur >= MIN_BEAT_AUDIO_SECONDS:
                break
            print(f"      ⚠ Beat {idx}/{len(chunks)} attempt {attempt} produced {beat_dur:.2f}s of audio — retrying")

        if chunk_audios and sr is not None:
            full_chunk = np.concatenate(chunk_audios)
            full_chunk = apply_smooth_fades(full_chunk, sr, in_ms=25.0, out_ms=35.0)
            audio_segments.append(full_chunk)
            if beat_dur < MIN_BEAT_AUDIO_SECONDS:
                print(f"      ⚠ Beat {idx}/{len(chunks)} kept degenerate audio ({beat_dur:.2f}s) after 3 attempts")

        if pause_after > 0 and audio_segments and sr is not None:
            pause = np.zeros(int(sr * pause_after), dtype=audio_segments[-1].dtype)
            audio_segments.append(pause)

    if not audio_segments or sr is None:
        return np.zeros(0, dtype=np.float32), 24000
    return np.concatenate(audio_segments), sr


def run_qwen_engine(
    tracks_to_run: list[dict],
    out_dir: Path,
    force: bool,
    model_id: str | None = None,
    no_chunk: bool = False,
) -> None:
    """Batch-synthesize tracks via Qwen3-TTS into out_dir."""
    model = load_qwen_model(model_id)

    for t in tracks_to_run:
        out_wav = out_dir / f"{t['id']}.wav"
        if out_wav.exists() and not force:
            dur = sf.info(str(out_wav)).duration
            print(f"⏭  Skipping {t['id']} (already exists: {dur:.1f}s). Use --force to regenerate.")
            continue

        ref_audio, ref_text = t["ref_audio"], t["ref_text"]
        print(f"\n▶ Generating {t['id']} ({t.get('title', '')}) -> Speaker: {t['speaker']}")
        print(f"   Ref Audio: {ref_audio.name}")
        print(f"   Ref Text:  {ref_text[:60]}..." if ref_text else "   Ref Text:  (automatic MLX whisper STT)")

        t_start = time.time()
        body_wav, sr = synthesize_qwen_text(
            model,
            t["text"],
            ref_audio=ref_audio,
            ref_text=ref_text,
            no_chunk=no_chunk,
        )

        if len(body_wav) > 0:
            pad_start = np.zeros(int(sr * 0.50), dtype=body_wav.dtype)
            pad_end = np.zeros(int(sr * 0.50), dtype=body_wav.dtype)
            final_wav = np.concatenate([pad_start, body_wav, pad_end])
            final_wav = apply_smooth_fades(final_wav, sr, in_ms=40.0, out_ms=40.0)
            sf.write(str(out_wav), final_wav, sr)
            dur = len(final_wav) / sr
            elapsed = time.time() - t_start
            print(f"   ✓ Synthesized: {out_wav.name} (audio: {dur:.1f}s, elapsed: {elapsed:.1f}s, RTF: {elapsed/dur:.2f}x)")
        else:
            print(f"   ✕ Failed to generate audio segments for {t['id']}")
