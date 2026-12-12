#!/usr/bin/env python3
"""
RuVoice Local HTTP/SSE Daemon (Apple Silicon MLX).
Supports Qwen3-TTS and Chatterbox Multilingual v3 with:
- Bearer token auth, Host allowlist, Content-Type enforcement, voice_root path scoping
- Exclusive batch lock & single active job execution
- Streaming WAV output to disk (zero base64 hot path)
- Job lifecycle (POST/GET/DELETE /v1/jobs, SSE events, single-segment regeneration)
- Degenerate segment detection + retries + failed segment reporting
- Bounded LRU conditionals cache, body size cap, and socket timeouts
"""

import argparse
import atexit
from collections import OrderedDict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import gc
import hashlib
import hmac
import inspect
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ruvoice import (  # noqa: E402
    WHISPER_REVISION,
    apply_smooth_fades,
    check_segment_audio,
    delete_hf_model_cache,
    ensure_hf_model_downloaded,
    ensure_russian_transcript,
    get_accentizer,
    is_hf_model_cached,
    normalize_numbers_for_russian_tts,
    prepare_text_for_chatterbox,
    prepare_text_for_qwen,
    scan_voice_folder,
    trim_edge_silence,
)
from ruvoice.audio import analyze_voice_sample  # noqa: E402
from ruvoice.denoise import (  # noqa: E402
    DPDFNET_ONNX_FILE,
    DPDFNET_REPO_ID,
    DPDFNET_REVISION,
    denoise_voice_sample,
)
from ruvoice.voices import prepare_optimal_reference_clip  # noqa: E402
from ruvoice.stress import (  # noqa: E402
    find_unknown_words,
    get_user_dictionary,
    set_user_dictionary,
)
from ruvoice.engines import (  # noqa: E402
    DEFAULT_CHATTERBOX_MODEL,
    DEFAULT_CHATTERBOX_REVISION,
    DEFAULT_QWEN_MODEL,
    DEFAULT_QWEN_REVISION,
    DEFAULT_VOICE_DESIGN_MODEL,
    DEFAULT_VOICE_DESIGN_REVISION,
    GenerationCancelled,
    load_chatterbox_model,
    load_qwen_model,
    load_voice_design_model,
    synthesize_chatterbox_text,
    synthesize_qwen_text,
)

MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_CONDITIONALS_CACHE = 8
MAX_CONCURRENT_REQUESTS = 8
SOCKET_TIMEOUT_SECONDS = 30.0
MAX_SPEAKER_CHANGE_PAUSE = 5.0
MAX_ITEM_PAUSE = 30.0
LEAD_IN_SEC = 0.50
LEAD_OUT_SEC = 0.50
DEFAULT_IDLE_UNLOAD_SECONDS = float(os.environ.get("RUVOICE_IDLE_UNLOAD_SECONDS", "600"))

_QWEN_REQUIRED_FILES = (
    "config.json", "model.safetensors", "vocab.json", "merges.txt",
    "tokenizer_config.json", "generation_config.json", "preprocessor_config.json",
    "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
    "speech_tokenizer/preprocessor_config.json", "speech_tokenizer/model.safetensors",
)

MODEL_DOWNLOADS = {
    "qwen": (DEFAULT_QWEN_MODEL, DEFAULT_QWEN_REVISION, _QWEN_REQUIRED_FILES),
    "qwen_ru_8bit": (
        "3Xj90Ibl4U/qwen3-tts-12hz-1.7b-ru-stress-cf-mlx8",
        "657c2b4448f78b9e9de2c8c9c4bd595b5ad633fd",
        _QWEN_REQUIRED_FILES,
    ),
    "qwen_ru_4bit": (
        "3Xj90Ibl4U/qwen3-tts-12hz-1.7b-ru-stress-cf-mlx4",
        "671e44b6448f7961e7669c3cf1bfad29657b5647",
        _QWEN_REQUIRED_FILES,
    ),
    "qwen_17b_base_bf16": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
        "a6eb4f68e4b056f1215157bb696209bc82a6db48",
        _QWEN_REQUIRED_FILES,
    ),
    "qwen_17b_base_8bit": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit",
        "e7dd0585652209fa0d7783659aad4e8a324de11c",
        _QWEN_REQUIRED_FILES,
    ),
    "qwen_17b_base_6bit": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit",
        "34ff5318365b59cba9c03ff729f2eee0814caf72",
        _QWEN_REQUIRED_FILES,
    ),
    "qwen_17b_base_4bit": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit",
        "37e955a1deb861c088ae5f3a67043185f3d1a60c",
        _QWEN_REQUIRED_FILES,
    ),
    "qwen_06b_base_8bit": (
        "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
        "50f45ef0047cde7e84c2ef04326acb8ada2436a7",
        _QWEN_REQUIRED_FILES,
    ),
    "voice_design": (DEFAULT_VOICE_DESIGN_MODEL, DEFAULT_VOICE_DESIGN_REVISION, _QWEN_REQUIRED_FILES),
    "voice_design_4bit": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit",
        "5c390979e4b93af5f2932f90742ca99c7dd04687",
        _QWEN_REQUIRED_FILES,
    ),
    "voice_design_6bit": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        "ffc6545dc9cb086950aa46c6cd3db490e6ece3e1",
        _QWEN_REQUIRED_FILES,
    ),
    "voice_design_bf16": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16",
        "7d3824abff87e49756bb0f83fb5411de75d160c4",
        _QWEN_REQUIRED_FILES,
    ),
    "custom_06b_8bit": (
        "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        "049ef77fe8816b536193c0c25f9a214d17921282",
        _QWEN_REQUIRED_FILES,
    ),
    "custom_17b_8bit": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit",
        "41d3337e8b7f2843a75841595fc14e4b9a7a4b96",
        _QWEN_REQUIRED_FILES,
    ),
    "custom_17b_bf16": (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
        "52f4770fd9726457eae3d3b6aa92047a25a10776",
        _QWEN_REQUIRED_FILES,
    ),
    "chatterbox": (DEFAULT_CHATTERBOX_MODEL, DEFAULT_CHATTERBOX_REVISION, (
        "config.json", "model.safetensors", "tokenizer.json", "Cangjie5_TC.json",
    )),
    "whisper": ("mlx-community/whisper-large-v3-turbo", WHISPER_REVISION, ("config.json", "weights.safetensors")),
    "dpdfnet2": (DPDFNET_REPO_ID, DPDFNET_REVISION, (DPDFNET_ONNX_FILE,)),
}

QWEN_STRESS_MODELS = {"qwen", "qwen_ru_8bit", "qwen_ru_4bit"}


def _resolve_qwen_model_key(qwen_model: str | None) -> str:
    key = (qwen_model or "qwen").strip() or "qwen"
    if (key != "qwen" and not key.startswith("qwen_")) or key not in MODEL_DOWNLOADS:
        raise InvalidRequestError(f"Неизвестная модель Qwen3-TTS '{key}'")
    return key


def model_cached(name: str) -> bool:
    repo, revision, files = MODEL_DOWNLOADS[name]
    return is_hf_model_cached(repo, revision=revision, required_files=files)


class ModelDownloads:
    def __init__(self):
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.proc: subprocess.Popen[str] | None = None
        self.state = {"model": None, "status": "idle", "downloaded_bytes": 0, "total_bytes": 0, "error": None}

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def start(self, model):
        if model not in MODEL_DOWNLOADS:
            raise InvalidRequestError("Неизвестная модель")
        with self.lock:
            if self.state["status"] in ("running", "cancelling"):
                raise JobConflictError("Загрузка модели уже выполняется")
            self.cancel = threading.Event()
            self.proc = None
            self.state = {"model": model, "status": "running", "downloaded_bytes": 0, "total_bytes": 0, "error": None}
            threading.Thread(target=self._run, args=(model, self.cancel), daemon=True).start()
            return dict(self.state)

    def stop(self):
        proc = None
        with self.lock:
            if self.state["status"] in ("running", "cancelling"):
                self.cancel.set()
                self.state["status"] = "cancelling"
                proc = self.proc
            snapshot = dict(self.state)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return snapshot

    def _run(self, model, cancel):
        repo, revision, _files = MODEL_DOWNLOADS[model]
        proc = None
        try:
            env = dict(os.environ)
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{SCRIPT_DIR}{os.pathsep}{prev_pp}" if prev_pp else str(SCRIPT_DIR)
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_HUB_DISABLE_XET"] = "1"
            cmd = [sys.executable, "-m", "ruvoice.download", repo, model, revision or ""]
            if model == "dpdfnet2":
                cmd.append(json.dumps(list(_files)))
            proc = subprocess.Popen(
                cmd,
                cwd=str(SCRIPT_DIR),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            with self.lock:
                self.proc = proc
            if cancel.is_set() and proc.poll() is None:
                proc.terminate()

            last_output: list[str] = []
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("PROGRESS:"):
                    try:
                        event = json.loads(line[len("PROGRESS:"):])
                        with self.lock:
                            self.state["downloaded_bytes"] = event.get("downloaded_bytes", 0)
                            self.state["total_bytes"] = event.get("total_bytes", 0)
                    except Exception:
                        pass
                else:
                    print(line)
                    last_output.append(line)
                    if len(last_output) > 10:
                        last_output.pop(0)
                if cancel.is_set() and proc.poll() is None:
                    proc.terminate()
                    break

            try:
                rc = proc.wait(timeout=1.5 if cancel.is_set() else None)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()

            if cancel.is_set():
                with self.lock:
                    self.state["status"] = "cancelled"
                    self.state["error"] = None
                return
            if rc != 0:
                tail = last_output[-1] if last_output else f"код выхода {rc}"
                raise RuntimeError(f"Ошибка загрузки модели: {tail}")
            if not model_cached(model):
                raise RuntimeError("Загрузка завершилась, но файлы модели неполные")
            with self.lock:
                self.state["status"] = "completed"
        except Exception as exc:
            with self.lock:
                self.state["status"] = "cancelled" if cancel.is_set() else "failed"
                self.state["error"] = None if cancel.is_set() else str(exc)
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            with self.lock:
                if self.proc is proc:
                    self.proc = None


class InvalidRequestError(ValueError):
    """Raised when client payload fails validation (HTTP 400)."""


class JobConflictError(RuntimeError):
    """Raised when starting a job while another job is active (HTTP 409)."""


class ConsentRequiredError(PermissionError):
    """Raised when cloning consent has not been granted for a voice folder (HTTP 403)."""


CLONE_CONSENT_VERSION = "2026-12-01"


def _write_silence(wav_file: sf.SoundFile, sr: int, seconds: float) -> int:
    """Write silence to an open SoundFile in <=1s chunks; return samples written."""
    total_samples = int(round(seconds * sr))
    if total_samples <= 0:
        return 0
    chunk_len = min(total_samples, sr)
    zero_buf = np.zeros(chunk_len, dtype=np.float32)
    written = 0
    while written < total_samples:
        n = min(chunk_len, total_samples - written)
        wav_file.write(zero_buf[:n])
        written += n
    return written


def _build_stitch_plan(
    items: list[dict],
    speaker_change_pause: float,
) -> list[dict]:
    """Convert raw batch items into a normalized sequence of pause/segment entries."""
    plan: list[dict] = []
    seg_idx = 0
    prev_speaker: str | None = None
    explicit_pause_pending = False

    for item in items:
        utterance_index = item.get("utterance_index")
        if utterance_index is not None and (
            isinstance(utterance_index, bool)
            or not isinstance(utterance_index, int)
            or utterance_index < 1
            or utterance_index > 100000
        ):
            raise InvalidRequestError("utterance_index must be a positive integer")
        kind = item.get("type", "segment")
        if kind == "pause":
            try:
                seconds = float(item.get("seconds", 0.0))
            except (TypeError, ValueError) as exc:
                raise InvalidRequestError("Pause seconds must be a number") from exc
            if not math.isfinite(seconds) or seconds < 0.0 or seconds > MAX_ITEM_PAUSE:
                raise InvalidRequestError(
                    f"Pause seconds must be in [0, {MAX_ITEM_PAUSE}]"
                )
            if seconds > 0.0:
                plan.append({"type": "pause", "seconds": seconds, "utterance_index": utterance_index})
                explicit_pause_pending = True
            continue

        if kind != "segment":
            raise InvalidRequestError(f"Unknown batch item type: {kind}")

        text = str(item.get("text") or "").strip()
        if not text:
            continue

        speaker_tag = str(item.get("speaker_tag") or "narrator")
        sample_path_str = str(item.get("sample_path") or "").strip()
        ref_text = str(item.get("ref_text") or "")

        if (
            prev_speaker is not None
            and speaker_tag != prev_speaker
            and not explicit_pause_pending
            and speaker_change_pause > 0.0
        ):
            plan.append({"type": "pause", "seconds": speaker_change_pause})

        explicit_pause_pending = False
        seg_idx += 1
        plan.append({
            "type": "segment",
            "segment_index": seg_idx,
            "speaker_tag": speaker_tag,
            "text": text,
            "sample_path": sample_path_str,
            "ref_text": ref_text,
            "utterance_index": utterance_index if utterance_index is not None else seg_idx,
        })
        prev_speaker = speaker_tag

    return plan


_QUALITY_CACHE: dict[tuple[str, int, int], dict] = {}


def _cached_sample_quality(path: Path) -> dict:
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return analyze_voice_sample(path)
    cached = _QUALITY_CACHE.get(key)
    if cached is not None:
        return cached
    res = analyze_voice_sample(path)
    if len(_QUALITY_CACHE) > 256:
        _QUALITY_CACHE.clear()
    _QUALITY_CACHE[key] = res
    return res


def _serialize_voice_samples(samples) -> list[dict]:
    return [
        {
            "id": s.id,
            "name": s.name,
            "path": str(s.path),
            "has_transcript": s.has_transcript,
            "needs_whisper": not s.has_transcript and not s.path.with_suffix(".nonru").exists(),
            "transcript": s.transcript,
            "quality": _cached_sample_quality(s.path),
        }
        for s in samples
    ]


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _valid_segment_wav(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return sf.info(str(path)).frames > 0
    except Exception:
        return False


def _reusable_segments(
    plan: list[dict],
    previous: dict,
    engine: str,
    segments_dir: Path,
    qwen_model: str | None = None,
) -> set[int]:
    """Find unchanged audio in a prior (completed or interrupted) job, rejecting structural changes."""
    old_plan = previous.get("input_plan")
    if previous.get("engine") != engine or not isinstance(old_plan, list):
        return set()
    if engine == "qwen":
        prev_qwen = previous.get("qwen_model")
        if not prev_qwen or prev_qwen != qwen_model:
            return set()
    old_segments = [entry for entry in old_plan if entry["type"] == "segment"]
    new_segments = [entry for entry in plan if entry["type"] == "segment"]
    if len(old_segments) != len(new_segments):
        return set()
    keys = ("speaker_tag", "sample_path", "utterance_index")
    if any(any(old.get(k) != new.get(k) for k in keys) for old, new in zip(old_segments, new_segments)):
        return set()
    prepared_segments = [entry for entry in previous.get("plan", []) if entry["type"] == "segment"]
    if len(prepared_segments) != len(old_segments):
        return set()
    for old, prepared, new in zip(old_segments, prepared_segments, new_segments):
        old_ref = old.get("ref_text", "")
        new_ref = new.get("ref_text", "")
        if old_ref != new_ref and not (not old_ref and new_ref == prepared.get("ref_text", "")):
            return set()

    old_texts = [entry["text"] for entry in old_segments]
    new_texts = [entry["text"] for entry in new_segments]
    changed = [i for i, (old, new) in enumerate(zip(old_texts, new_texts)) if old != new]
    # Text appearing at a different position may have moved. Ambiguity also forces a full run.
    old_text_set = set(old_texts)
    new_text_set = set(new_texts)
    for i in changed:
        if new_texts[i] in old_text_set or old_texts[i] in new_text_set:
            return set()
    if changed and (len(old_text_set) != len(old_texts) or len(new_text_set) != len(new_texts)):
        return set()
    if changed:
        old_words = re.findall(r"\w+", " ".join(old_texts).casefold())
        new_words = re.findall(r"\w+", " ".join(new_texts).casefold())
        removed: set[str] = set()
        inserted: set[str] = set()
        for operation, old_start, old_end, new_start, new_end in SequenceMatcher(
            None, old_words, new_words
        ).get_opcodes():
            if operation in ("delete", "replace"):
                removed.update(old_words[old_start:old_end])
            if operation in ("insert", "replace"):
                inserted.update(new_words[new_start:new_end])
        if removed & inserted:
            return set()

    def pauses(entries):
        return [(i, entry.get("utterance_index"), entry["seconds"])
                for i, entry in enumerate(entries) if entry["type"] == "pause"]

    is_complete = (segments_dir.parent / "track.wav").is_file()
    pauses_changed = pauses(old_plan) != pauses(plan)
    if not changed and not pauses_changed and is_complete:
        return set()
    changed_groups = {new_segments[i].get("utterance_index") for i in changed}
    expected = {
        i + 1 for i, entry in enumerate(new_segments)
        if entry.get("utterance_index") not in changed_groups
    }
    unchanged = {
        idx for idx in expected
        if _valid_segment_wav(segments_dir / f"seg_{idx:04d}.wav")
    }
    if is_complete and len(unchanged) < len(expected):
        return set()
    return unchanged


def _export_utterances(
    plan: list[dict],
    segments_dir: Path,
    job_dir: Path,
    sr: int,
    segments_meta: list[dict] | None = None,
) -> list[dict]:
    """Materialize each utterance, including its explicit internal pauses."""
    utterances_dir = job_dir / "utterances"
    utterances_dir.mkdir(exist_ok=True)
    meta_by_seg = {
        int(m["segment_index"]): m
        for m in (segments_meta or [])
        if "segment_index" in m
    }
    groups: dict[int, list[dict]] = {}
    for entry in plan:
        group = entry.get("utterance_index")
        if group is not None:
            groups.setdefault(int(group), []).append(entry)
    result = []
    for group, entries in groups.items():
        seg_entries = [entry for entry in entries if entry["type"] == "segment"]
        if not seg_entries:
            continue
        path = utterances_dir / f"utterance_{group:04d}.wav"
        total_frames = 0
        with sf.SoundFile(str(path), mode="w", samplerate=sr, channels=1, subtype="PCM_16", format="WAV") as output:
            for entry in entries:
                if entry["type"] == "pause":
                    total_frames += _write_silence(output, sr, float(entry["seconds"]))
                else:
                    audio, sample_rate = sf.read(str(segments_dir / f"seg_{entry['segment_index']:04d}.wav"), dtype="float32")
                    if sample_rate != sr:
                        raise RuntimeError("Utterance sample rate mismatch")
                    output.write(audio)
                    total_frames += len(audio)
        group_metas = [
            meta_by_seg[int(e["segment_index"])]
            for e in seg_entries
            if int(e["segment_index"]) in meta_by_seg
        ]
        if group_metas:
            start_ms = int(group_metas[0]["start_ms"])
            end_ms = int(group_metas[-1]["end_ms"])
        else:
            start_ms = 0
            end_ms = int((total_frames / sr) * 1000)
        speaker = str(seg_entries[0].get("speaker_tag") or "voice")
        text = " ".join(
            str(e.get("text") or "").strip()
            for e in seg_entries
            if str(e.get("text") or "").strip()
        )
        result.append({
            "id": f"utt_{group:04d}",
            "utterance_index": group,
            "speaker": speaker,
            "text": text,
            "wav_path": str(path),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": max(0, end_ms - start_ms),
        })
    return result


class EngineManager:
    """Thread-safe manager keeping at most one active TTS Engine in unified memory."""

    def __init__(
        self,
        model_loader=None,
        synthesizer=None,
        voice_preparer=None,
        data_dir: Path | None = None,
        voice_root: Path | None = None,
        idle_unload_seconds: float | None = None,
    ):
        self._lock = threading.Lock()
        self._batch_lock = threading.Lock()
        self._prep_lock = threading.Lock()
        self._voice_root_lock = threading.Lock()
        self._active_engine: str | None = None
        self._model: Any = None
        self._conditionals_cache: OrderedDict[str, Any] = OrderedDict()
        self._last_used_at: float | None = None
        self._idle_unload_seconds: float = max(
            0.0,
            float(
                DEFAULT_IDLE_UNLOAD_SECONDS
                if idle_unload_seconds is None
                else idle_unload_seconds
            ),
        )
        self._model_loader = model_loader
        self._synthesizer = synthesizer
        self._voice_preparer = voice_preparer
        self._data_dir = (
            Path(data_dir).expanduser().resolve()
            if data_dir is not None
            else Path(
                os.environ.get(
                    "RUVOICE_DATA_DIR",
                    str(Path(tempfile.gettempdir()) / "ruvoice-daemon"),
                )
            ).expanduser().resolve()
        )
        self._jobs_dir = self._data_dir / "jobs"
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._preview_dir = self._data_dir / "preview"
        self._preview_dir.mkdir(parents=True, exist_ok=True)
        self._ref_cache_dir = self._data_dir / "ref_cache"
        self._ref_cache_dir.mkdir(parents=True, exist_ok=True)
        self._preview_cancel: threading.Event | None = None
        self._consent_file = self._data_dir / "consent.json"
        self._consent_lock = threading.Lock()
        self._dict_file = self._data_dir / "pronunciation_dict.json"
        if self._dict_file.is_file():
            try:
                loaded_dict = json.loads(self._dict_file.read_text(encoding="utf-8"))
                set_user_dictionary(loaded_dict.get("entries", []))
            except Exception as exc:
                print(f"Warning: could not load {self._dict_file}: {exc}")
        self._voice_root: Path | None = (
            Path(voice_root).expanduser().resolve() if voice_root is not None else None
        )

    @property
    def active_engine(self) -> str | None:
        return self._active_engine

    @property
    def idle_unload_seconds(self) -> float:
        return self._idle_unload_seconds

    def set_idle_unload_seconds(self, seconds: float) -> float:
        value = max(0.0, float(seconds))
        self._idle_unload_seconds = value
        return value

    def idle_seconds(self) -> float | None:
        engine = self._active_engine
        last = self._last_used_at
        if engine is None or last is None:
            return None
        return round(max(0.0, time.monotonic() - last), 2)

    def touch_activity(self) -> None:
        if self._active_engine is not None:
            self._last_used_at = time.monotonic()

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def jobs_dir(self) -> Path:
        return self._jobs_dir

    @property
    def voice_root(self) -> Path | None:
        with self._voice_root_lock:
            return self._voice_root

    def set_voice_root(self, root: Path) -> Path:
        resolved = Path(root).expanduser().resolve()
        with self._voice_root_lock:
            self._voice_root = resolved
        return resolved

    def validate_sample_path(self, sample_path_str: str) -> Path:
        if not sample_path_str:
            raise InvalidRequestError("Missing sample_path for segment")
        resolved = Path(sample_path_str).expanduser().resolve()
        root = self.voice_root
        if root is None:
            raise InvalidRequestError(
                "Voice folder must be scanned before synthesis (voice_root not set)"
            )
        if not resolved.is_relative_to(root):
            raise InvalidRequestError(
                f"sample_path '{resolved}' is outside allowed voice folder '{root}'"
            )
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Voice sample not found: {resolved}")
        return resolved

    def _clear_mlx_cache(self) -> None:
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass

    def unload_locked(self) -> None:
        if self._model is not None or self._active_engine is not None:
            self._model = None
            self._conditionals_cache.clear()
            self._active_engine = None
            self._active_voice_design_key = None
            self._active_qwen_key = None
            self._last_used_at = None
            self._clear_mlx_cache()

    def unload_now(self) -> dict:
        if not self._batch_lock.acquire(blocking=False):
            raise JobConflictError("Движок занят синтезом. Дождитесь завершения перед выгрузкой модели.")
        try:
            with self._lock:
                prev = self._active_engine
                self.unload_locked()
                return {
                    "unloaded": prev is not None,
                    "previous_engine": prev,
                    "active_engine": None,
                }
        finally:
            self._batch_lock.release()

    def maybe_unload_idle(self) -> bool:
        timeout = self._idle_unload_seconds
        if timeout <= 0:
            return False
        if not self._batch_lock.acquire(blocking=False):
            return False
        try:
            with self._lock:
                if self._active_engine is None or self._last_used_at is None:
                    return False
                if (time.monotonic() - self._last_used_at) < timeout:
                    return False
                prev = self._active_engine
                print(f"💤 [Voice Daemon] Auto-unloading idle engine '{prev}' after {timeout:.0f}s.")
                self.unload_locked()
                return True
        finally:
            self._batch_lock.release()

    def ensure_engine_locked(
        self,
        engine: str,
        voice_design_key: str = "voice_design",
        qwen_key: str = "qwen",
    ) -> Any:
        if engine not in ("qwen", "chatterbox", "voice_design"):
            raise ValueError(f"Unsupported engine: {engine}")
        active_vd = getattr(self, "_active_voice_design_key", None)
        active_qwen = getattr(self, "_active_qwen_key", None)
        if (
            self._active_engine == engine
            and self._model is not None
            and (engine != "voice_design" or active_vd == voice_design_key)
            and (engine != "qwen" or active_qwen == qwen_key)
        ):
            self._last_used_at = time.monotonic()
            return self._model

        if self._active_engine is not None:
            print(f"🔄 [Voice Daemon] Unloading '{self._active_engine}' before loading '{engine}'...")
            self.unload_locked()

        if self._model_loader is not None:
            self._model = self._model_loader(engine)
            if engine == "qwen":
                self._active_qwen_key = qwen_key
        elif engine == "qwen":
            repo, revision, _ = MODEL_DOWNLOADS.get(qwen_key, MODEL_DOWNLOADS["qwen"])
            self._model = load_qwen_model(model_id=repo, revision=revision)
            self._active_qwen_key = qwen_key
        elif engine == "voice_design":
            repo, revision, _ = MODEL_DOWNLOADS.get(
                voice_design_key, MODEL_DOWNLOADS["voice_design"]
            )
            self._model = load_voice_design_model(model_id=repo, revision=revision)
            self._active_voice_design_key = voice_design_key
        else:
            self._model = load_chatterbox_model()

        self._active_engine = engine
        self._last_used_at = time.monotonic()
        return self._model

    def delete_model_cache(self, model_key: str) -> dict:
        if model_key not in MODEL_DOWNLOADS:
            raise InvalidRequestError("Неизвестная модель")
        if not self._batch_lock.acquire(blocking=False):
            raise JobConflictError("Движок занят синтезом. Дождитесь завершения перед удалением модели.")
        try:
            with self._lock:
                if (
                    (model_key == self._active_engine)
                    or (
                        self._active_engine == "voice_design"
                        and getattr(self, "_active_voice_design_key", None) == model_key
                    )
                    or (
                        self._active_engine == "qwen"
                        and getattr(self, "_active_qwen_key", None) == model_key
                    )
                ):
                    self.unload_locked()
                repo, _, _ = MODEL_DOWNLOADS[model_key]
                removed = delete_hf_model_cache(repo)
                return {
                    "deleted": removed,
                    "model": model_key,
                    "model_cache": {name: model_cached(name) for name in MODEL_DOWNLOADS},
                }
        finally:
            self._batch_lock.release()

    def generate_voice_design(
        self,
        text: str,
        instruct: str = "",
        model_key: str = "voice_design",
        speaker: str = "",
        language: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        verbose: bool = False,
        stream: bool = False,
        streaming_interval: float = 2.0,
    ) -> dict:
        is_custom = model_key.startswith("custom_")
        if (not model_key.startswith("voice_design") and not is_custom) or model_key not in MODEL_DOWNLOADS:
            raise InvalidRequestError("Неизвестная модель синтеза голоса")
        clean_text = text.strip()
        clean_instruct = instruct.strip()
        clean_speaker = speaker.strip()
        if not clean_text:
            raise InvalidRequestError("Поле 'text' обязательно для генерации голоса")
        if not is_custom and not clean_instruct:
            raise InvalidRequestError("Поле 'instruct' (описание голоса) обязательно")
        if is_custom and not clean_speaker:
            raise InvalidRequestError("Выберите диктора (speaker) для CustomVoice модели")

        if not self._batch_lock.acquire(blocking=False):
            raise JobConflictError("Движок занят основной генерацией. Дождитесь завершения или отмените её.")
        try:
            if self._model_loader is None and not model_cached(model_key):
                raise RuntimeError("Сначала скачайте выбранную модель")
            with self._lock:
                model = self.ensure_engine_locked("voice_design", voice_design_key=model_key)
                lang_norm = (language or "auto").strip().lower()
                # Original Qwen3-TTS (CustomVoice / VoiceDesign) was not trained on U+0301 stress marks;
                # only expand Russian numerals here instead of calling prepare_text_for_qwen().
                synth_text = (
                    normalize_numbers_for_russian_tts(clean_text)
                    if lang_norm in ("auto", "russian", "ru")
                    else clean_text
                )
                kwargs: dict[str, Any] = {
                    "text": synth_text,
                    "language": language or "auto",
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "verbose": bool(verbose),
                    "stream": bool(stream),
                    "streaming_interval": float(streaming_interval),
                }
                chunks: list[np.ndarray] = []
                sr = 24000
                if is_custom:
                    gen = model.generate_custom_voice(
                        speaker=clean_speaker,
                        instruct=clean_instruct or None,
                        **kwargs,
                    )
                else:
                    gen = model.generate_voice_design(
                        instruct=clean_instruct,
                        **kwargs,
                    )
                for res in gen:
                    chunk = np.asarray(res.audio, dtype=np.float32).reshape(-1)
                    if chunk.size > 0:
                        chunks.append(chunk)
                    if getattr(res, "sample_rate", None):
                        sr = int(res.sample_rate)
                if not chunks:
                    raise RuntimeError("Модель VoiceDesign не вернула аудио")
                trimmed = trim_edge_silence(np.concatenate(chunks), sr)
                audio = apply_smooth_fades(trimmed, sr)
                out_wav = self._preview_dir / f"vd_{uuid.uuid4().hex[:12]}.wav"
                sf.write(str(out_wav), audio, sr, subtype="PCM_16")
                return {
                    "wav_path": str(out_wav),
                    "text": clean_text,
                    "duration_ms": int((len(audio) / sr) * 1000),
                    "sample_rate": sr,
                }
        finally:
            self._batch_lock.release()

    def get_conditionals_locked(self, model: Any, sample_path: Path) -> Any:
        norm_path = str(sample_path.resolve())
        if norm_path in self._conditionals_cache:
            self._conditionals_cache.move_to_end(norm_path)
            return self._conditionals_cache[norm_path]

        print(f"🎙️  [Voice Daemon] Precomputing conditionals for: {norm_path}")
        conds = model.prepare_conditionals(norm_path, 24000)
        self._conditionals_cache[norm_path] = conds
        while len(self._conditionals_cache) > MAX_CONDITIONALS_CACHE:
            evicted_key, _ = self._conditionals_cache.popitem(last=False)
            print(f"🧹 [Voice Daemon] Evicted LRU conditionals for: {evicted_key}")
        return conds

    @staticmethod
    def _compute_preview_target(clean_text: str, draft: bool) -> tuple[str, bool]:
        synth_text = clean_text
        is_draft = False
        plain_len = len(re.sub(r"<pause\s*=[^>]+>", "", clean_text, flags=re.IGNORECASE).strip())
        if draft and plain_len > 110:
            first_sentence = re.split(r"(?<=[.!?…])\s+", clean_text, maxsplit=1)[0]
            if len(first_sentence) > 110:
                cut = first_sentence[:110].rsplit(" ", 1)[0] or first_sentence[:110]
                open_lt = cut.rfind("<")
                if open_lt != -1 and ">" not in cut[open_lt:]:
                    cut = cut[:open_lt].rstrip()
                synth_text = cut or first_sentence[:110]
            else:
                synth_text = first_sentence
            is_draft = synth_text != clean_text
        return synth_text, is_draft

    @staticmethod
    def _preview_cache_key(
        engine: str,
        sample_path: Path,
        synth_text: str,
        is_draft: bool,
        qwen_model: str = "qwen",
    ) -> str:
        model_id = qwen_model if engine == "qwen" else engine
        return hashlib.sha256(
            f"v2_pause|{model_id}|{sample_path}|{synth_text}|{int(is_draft)}".encode("utf-8")
        ).hexdigest()[:16]

    def _optimize_reference_clip(self, sample_path: Path, ref_text: str, engine: str) -> Path:
        if engine == "chatterbox":
            return prepare_optimal_reference_clip(sample_path, self._ref_cache_dir)
        if engine == "qwen" and not ref_text.strip() and not sample_path.with_suffix(".txt").is_file():
            return prepare_optimal_reference_clip(sample_path, self._ref_cache_dir)
        return sample_path

    def preview_utterance(
        self,
        engine: str,
        text: str,
        sample_path_str: str,
        ref_text: str = "",
        draft: bool = True,
        qwen_model: str = "qwen",
    ) -> dict:
        if engine not in ("qwen", "chatterbox"):
            raise InvalidRequestError(f"Unsupported engine '{engine}'")
        qwen_key = _resolve_qwen_model_key(qwen_model) if engine == "qwen" else "qwen"
        clean_text = text.strip()
        if not clean_text:
            raise InvalidRequestError("Field 'text' is required")
        sample_path = self.validate_sample_path(sample_path_str)
        self.require_sample_consent(sample_path)

        synth_text, is_draft = self._compute_preview_target(clean_text, draft)
        key = self._preview_cache_key(engine, sample_path, synth_text, is_draft, qwen_key)
        out_wav = self._preview_dir / f"prev_{key}.wav"
        if out_wav.is_file():
            info = sf.info(str(out_wav))
            if info.frames > 0:
                os.utime(out_wav, None)
                return {
                    "wav_path": str(out_wav),
                    "cached": True,
                    "draft": is_draft,
                    "engine": engine,
                    "duration_ms": int((info.frames / info.samplerate) * 1000),
                }

        if not self._batch_lock.acquire(blocking=False):
            raise JobConflictError("Движок занят основной генерацией. Дождитесь завершения или отмените её.")
        cancel_ev = threading.Event()
        self._preview_cancel = cancel_ev
        try:
            cache_key = qwen_key if engine == "qwen" else engine
            if self._model_loader is None and not model_cached(cache_key):
                raise RuntimeError("Сначала скачайте выбранную модель")
            with self._lock:
                resolved_ref = ref_text.strip()
                effective_sample = self._optimize_reference_clip(sample_path, resolved_ref, engine)
                if engine == "qwen" and not resolved_ref and not sample_path.with_suffix(".nonru").exists():
                    if self._voice_preparer is not None:
                        resolved_ref = self._voice_preparer(effective_sample)
                    else:
                        if not model_cached("whisper"):
                            raise RuntimeError("Для голосового сэмпла без транскрипта скачайте Whisper")
                        if self._active_engine is not None:
                            self.unload_locked()
                        resolved_ref = ensure_russian_transcript(effective_sample)
                model = self.ensure_engine_locked(engine, qwen_key=qwen_key)
                pause_pattern = re.compile(r"(<pause\s*=\s*\d+(?:[.,]\d+)?\s*>)", re.IGNORECASE)
                raw_parts = [p for p in pause_pattern.split(synth_text) if p and p.strip()]
                assembled_parts: list[tuple[str, Any]] = []
                seg_sr = 24000
                for part in raw_parts:
                    m_pause = re.fullmatch(r"<pause\s*=\s*(\d+(?:[.,]\d+)?)\s*>", part.strip(), re.IGNORECASE)
                    if m_pause:
                        pause_sec = max(0.0, min(15.0, float(m_pause.group(1).replace(",", "."))))
                        if pause_sec > 0:
                            assembled_parts.append(("pause", pause_sec))
                        continue
                    part_text = part.strip()
                    if not part_text:
                        continue
                    part_audio, part_sr, _, _ = self._synthesize_segment_with_sanity_retry(
                        model=model,
                        engine=engine,
                        text=part_text,
                        sample_path=effective_sample,
                        ref_text=resolved_ref,
                        cancel_event=cancel_ev,
                        use_stress=(qwen_key in QWEN_STRESS_MODELS),
                    )
                    seg_sr = part_sr
                    assembled_parts.append(("audio", np.asarray(part_audio, dtype=np.float32).reshape(-1)))

                chunks_out: list[np.ndarray] = []
                for kind, payload in assembled_parts:
                    if kind == "pause":
                        chunks_out.append(np.zeros(int(seg_sr * float(payload)), dtype=np.float32))
                    else:
                        chunks_out.append(payload)
                seg_audio = np.concatenate(chunks_out) if chunks_out else np.zeros(0, dtype=np.float32)
            seg_audio = np.asarray(seg_audio, dtype=np.float32).reshape(-1)
            tmp_wav = out_wav.with_suffix(".wav.tmp")
            sf.write(str(tmp_wav), seg_audio, seg_sr, format="WAV", subtype="PCM_16")
            os.replace(tmp_wav, out_wav)
            self._prune_preview_cache()
            return {
                "wav_path": str(out_wav),
                "cached": False,
                "draft": is_draft,
                "engine": engine,
                "duration_ms": int((len(seg_audio) / seg_sr) * 1000),
            }
        finally:
            if self._preview_cancel is cancel_ev:
                self._preview_cancel = None
            self._batch_lock.release()

    def _prune_preview_cache(self, max_files: int = 50, max_bytes: int = 100 * 1024 * 1024) -> int:
        """Keep preview cache bounded by file count and total bytes (LRU by mtime)."""
        entries = []
        total_bytes = 0
        for p in self._preview_dir.glob("prev_*.wav"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, p))
            total_bytes += st.st_size
        entries.sort(key=lambda x: x[0])  # oldest first
        removed = 0
        while entries and (len(entries) > max_files or total_bytes > max_bytes):
            _, size, p = entries.pop(0)
            try:
                p.unlink()
                total_bytes -= size
                removed += 1
            except OSError:
                pass
        return removed

    def clear_cache(
        self,
        job_id: str | None = None,
        text: str | None = None,
        engine: str | None = None,
        sample_path_str: str | None = None,
    ) -> dict[str, int]:
        """Clear full voice cache or only cache entries matching a selected text fragment."""
        cleared_preview = 0
        cleared_segments = 0
        clean_text = (text or "").strip()

        if clean_text:
            if sample_path_str and engine in ("qwen", "chatterbox"):
                try:
                    sample_path = self.validate_sample_path(sample_path_str)
                except (InvalidRequestError, FileNotFoundError):
                    sample_path = None
                if sample_path is not None:
                    seen_keys: set[str] = set()
                    for draft_flag in (True, False):
                        synth_text, is_draft = self._compute_preview_target(clean_text, draft_flag)
                        key = self._preview_cache_key(engine, sample_path, synth_text, is_draft)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        p = self._preview_dir / f"prev_{key}.wav"
                        if p.is_file():
                            try:
                                p.unlink()
                                cleared_preview += 1
                            except OSError:
                                pass

            if job_id and len(job_id) == 12 and all(c in "0123456789abcdef" for c in job_id):
                job_dir = self._jobs_dir / job_id
                plan_file = job_dir / "plan.json"
                segments_dir = job_dir / "segments"
                if plan_file.is_file() and segments_dir.is_dir():
                    try:
                        plan_data = json.loads(plan_file.read_text(encoding="utf-8"))
                        needle = " ".join(re.sub(r"<pause\s*=[^>]+>", " ", clean_text, flags=re.IGNORECASE).split())
                        needle_plain = needle.replace("\u0301", "").lower()
                        for entry in plan_data.get("plan", []):
                            if entry.get("type") != "segment":
                                continue
                            seg_text = " ".join(str(entry.get("text") or "").split())
                            seg_plain = seg_text.replace("\u0301", "").lower()
                            if not needle_plain or not seg_plain:
                                continue
                            if needle_plain in seg_plain or seg_plain in needle_plain:
                                seg_wav = segments_dir / f"seg_{int(entry['segment_index']):04d}.wav"
                                if seg_wav.is_file():
                                    try:
                                        seg_wav.unlink()
                                        cleared_segments += 1
                                    except OSError:
                                        pass
                    except (OSError, ValueError, KeyError, TypeError):
                        pass
        else:
            for p in self._preview_dir.glob("prev_*.wav"):
                if p.is_file():
                    try:
                        p.unlink()
                        cleared_preview += 1
                    except OSError:
                        pass
            if job_id and len(job_id) == 12 and all(c in "0123456789abcdef" for c in job_id):
                segments_dir = self._jobs_dir / job_id / "segments"
                if segments_dir.is_dir():
                    for seg_wav in segments_dir.glob("seg_*.wav"):
                        if seg_wav.is_file():
                            try:
                                seg_wav.unlink()
                                cleared_segments += 1
                            except OSError:
                                pass

        return {"cleared_preview": cleared_preview, "cleared_segments": cleared_segments}

    def _read_consent_folders_locked(self) -> list[str]:
        if not self._consent_file.is_file():
            return []
        try:
            data = json.loads(self._consent_file.read_text(encoding="utf-8"))
        except Exception:
            return []
        if data.get("version") != CLONE_CONSENT_VERSION:
            return []
        raw = data.get("folders")
        if not isinstance(raw, list):
            return []
        return [str(p) for p in raw if isinstance(p, str) and p.strip()]

    def get_consent_state(self) -> dict:
        with self._consent_lock:
            return {
                "version": CLONE_CONSENT_VERSION,
                "folders": sorted(set(self._read_consent_folders_locked())),
            }

    def grant_consent(self, voice_folder: str) -> dict:
        raw = voice_folder.strip()
        if not raw:
            raise InvalidRequestError("Field 'voice_folder' is required")
        folder = Path(raw).expanduser().resolve()
        if not folder.is_dir():
            raise InvalidRequestError(f"Voice folder does not exist: {folder}")
        with self._consent_lock:
            folders = set(self._read_consent_folders_locked())
            folders.add(str(folder))
            payload = {"version": CLONE_CONSENT_VERSION, "folders": sorted(folders)}
            tmp = self._consent_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._consent_file)
            return payload

    def require_sample_consent(self, sample_path: Path) -> None:
        demo_dir = (Path(__file__).resolve().parent / "demo_voices").resolve()
        try:
            if sample_path.resolve().is_relative_to(demo_dir):
                return
        except OSError:
            pass
        with self._consent_lock:
            folders = self._read_consent_folders_locked()
        resolved_sample = sample_path.resolve()
        for f in folders:
            try:
                if resolved_sample.is_relative_to(Path(f).resolve()):
                    return
            except OSError:
                continue
        raise ConsentRequiredError(
            f"Требуется подтверждение прав на клонирование голоса для папки: {sample_path.parent}"
        )

    def cancel_preview(self) -> bool:
        ev = self._preview_cancel
        if ev is not None:
            ev.set()
            return True
        return False

    def preprocess(self, text: str, engine: str = "qwen") -> str:
        with self._prep_lock:
            get_accentizer()
            if engine == "chatterbox":
                return prepare_text_for_chatterbox(text)
            return prepare_text_for_qwen(text)

    def preprocess_with_unknown(self, text: str, engine: str = "qwen") -> tuple[str, list[str]]:
        stressed = self.preprocess(text, engine=engine)
        unknown = find_unknown_words(text, stressed)
        return stressed, unknown

    def get_dictionary(self) -> list[dict]:
        return get_user_dictionary()

    def save_dictionary(self, entries: list[dict]) -> list[dict]:
        cleaned = set_user_dictionary(entries)
        _write_json_atomic(self._dict_file, {"entries": cleaned})
        return cleaned

    def _call_synthesizer(
        self,
        model: Any,
        engine: str,
        text: str,
        sample_path: Path,
        ref_text: str,
        on_beat=None,
        cancel_event: threading.Event | None = None,
        max_chars: int = 110,
        no_chunk: bool = False,
        seed: int | None = None,
        use_stress: bool = True,
    ) -> tuple[np.ndarray, int]:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled("Cancelled before segment synthesis")

        if self._synthesizer is not None:
            sig = inspect.signature(self._synthesizer)
            kwargs: dict[str, Any] = {}
            if "cancel_event" in sig.parameters:
                kwargs["cancel_event"] = cancel_event
            if "max_chars" in sig.parameters:
                kwargs["max_chars"] = max_chars
            if "no_chunk" in sig.parameters:
                kwargs["no_chunk"] = no_chunk
            if "seed" in sig.parameters:
                kwargs["seed"] = seed
            return self._synthesizer(model, engine, text, sample_path, ref_text, on_beat, **kwargs)

        if engine == "qwen":
            return synthesize_qwen_text(
                model,
                text,
                ref_audio=sample_path,
                ref_text=ref_text,
                no_chunk=no_chunk,
                max_chars=max_chars,
                seed=seed,
                use_stress=use_stress,
                cancel_event=cancel_event,
                on_beat=on_beat,
            )

        conds = self.get_conditionals_locked(model, sample_path)
        return synthesize_chatterbox_text(
            model,
            text,
            conds=conds,
            no_chunk=no_chunk,
            seed=seed,
            cancel_event=cancel_event,
            on_beat=on_beat,
        )

    def _synthesize_segment_with_sanity_retry(
        self,
        model: Any,
        engine: str,
        text: str,
        sample_path: Path,
        ref_text: str,
        on_beat=None,
        cancel_event: threading.Event | None = None,
        seed_offset: int = 0,
        use_stress: bool = True,
    ) -> tuple[np.ndarray, int, bool, str | None]:
        """Synthesize one segment with degenerate-output detection and alternate-strategy retries."""
        strategies = [
            {"max_chars": 110, "no_chunk": False, "seed": None if seed_offset == 0 else seed_offset},
            {"max_chars": 70, "no_chunk": False, "seed": 101 + seed_offset},
            {"max_chars": 110, "no_chunk": True, "seed": 202 + seed_offset},
        ]
        last_audio = np.zeros(0, dtype=np.float32)
        last_sr = 24000
        last_reason: str | None = None

        for attempt_idx, strat in enumerate(strategies, 1):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled("Cancelled during segment retry")

            raw_audio, seg_sr = self._call_synthesizer(
                model=model,
                engine=engine,
                text=text,
                sample_path=sample_path,
                ref_text=ref_text,
                on_beat=on_beat,
                cancel_event=cancel_event,
                max_chars=strat["max_chars"],
                no_chunk=strat["no_chunk"],
                seed=strat["seed"],
                use_stress=use_stress,
            )
            arr = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
            ok, reason = check_segment_audio(arr, seg_sr, text)
            last_audio = arr
            last_sr = seg_sr
            last_reason = reason
            if ok:
                return arr, seg_sr, False, None
            print(
                f"⚠ [Batch] Segment sanity check failed (attempt {attempt_idx}/{len(strategies)}): {reason}",
                flush=True,
            )

        # Fallback: keep non-empty audio (or short silence placeholder if completely empty) and mark failed.
        if len(last_audio) == 0:
            last_audio = np.zeros(int(last_sr * 0.1), dtype=np.float32)
        return last_audio, last_sr, True, last_reason or "Дегенеративный синтез"

    def synthesize_segment(
        self,
        engine: str,
        text: str,
        sample_path: Path,
        ref_text: str = "",
        on_beat=None,
    ) -> tuple[np.ndarray, int]:
        """Thread-safe synthesis of one Segment on the active Engine."""
        with self._lock:
            model = self.ensure_engine_locked(engine)
            return self._call_synthesizer(
                model=model,
                engine=engine,
                text=text,
                sample_path=sample_path,
                ref_text=ref_text,
                on_beat=on_beat,
            )

    def _validate_batch_inputs(
        self,
        engine: str,
        items: list[dict],
        speaker_change_pause: float,
    ) -> list[dict]:
        if engine not in ("qwen", "chatterbox"):
            raise InvalidRequestError(f"Unsupported engine '{engine}'")
        try:
            scp = float(speaker_change_pause)
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError("speaker_change_pause must be a number") from exc
        if not math.isfinite(scp) or scp < 0.0 or scp > MAX_SPEAKER_CHANGE_PAUSE:
            raise InvalidRequestError(
                f"speaker_change_pause must be in [0, {MAX_SPEAKER_CHANGE_PAUSE}]"
            )
        if not isinstance(items, list) or not items:
            raise InvalidRequestError("Field 'items' must be a non-empty array")

        plan = _build_stitch_plan(items, scp)
        seg_count = sum(1 for entry in plan if entry["type"] == "segment")
        if seg_count == 0:
            raise InvalidRequestError("Batch contains no non-empty segment items to synthesize")

        for entry in plan:
            if entry["type"] == "segment":
                resolved = self.validate_sample_path(entry["sample_path"])
                self.require_sample_consent(resolved)
                entry["sample_path"] = str(resolved)
        return plan

    def _stitch_from_plan(
        self,
        plan: list[dict],
        segments_dir: Path,
        out_wav: Path,
        sr: int,
    ) -> tuple[int, list[dict]]:
        """Assemble track.wav on disk from saved segment WAVs and pauses."""
        tmp_wav = out_wav.with_suffix(".wav.tmp")
        cursor_samples = 0
        segments_meta: list[dict] = []

        with sf.SoundFile(
            str(tmp_wav), mode="w", samplerate=sr, channels=1, subtype="PCM_16", format="WAV"
        ) as wf:
            _write_silence(wf, sr, LEAD_IN_SEC)

            for entry in plan:
                if entry["type"] == "pause":
                    cursor_samples += _write_silence(wf, sr, float(entry["seconds"]))
                    continue

                seg_idx = int(entry["segment_index"])
                seg_wav_path = segments_dir / f"seg_{seg_idx:04d}.wav"
                seg_audio, seg_sr = sf.read(str(seg_wav_path), dtype="float32")
                seg_audio = np.asarray(seg_audio, dtype=np.float32).reshape(-1)
                if seg_sr != sr:
                    raise RuntimeError(f"Segment {seg_idx} sample rate {seg_sr} != {sr}")

                start_ms = int(((cursor_samples / sr) + LEAD_IN_SEC) * 1000)
                wf.write(seg_audio)
                cursor_samples += len(seg_audio)
                end_ms = int(((cursor_samples / sr) + LEAD_IN_SEC) * 1000)
                dur_ms = int((len(seg_audio) / sr) * 1000)

                segments_meta.append({
                    "segment_index": seg_idx,
                    "utterance_index": entry.get("utterance_index", seg_idx),
                    "speaker_tag": entry["speaker_tag"],
                    "text": entry["text"],
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": dur_ms,
                    "failed": bool(entry.get("failed", False)),
                    "fail_reason": entry.get("fail_reason"),
                })

            _write_silence(wf, sr, LEAD_OUT_SEC)

        os.replace(tmp_wav, out_wav)
        total_samples = int(round(LEAD_IN_SEC * sr)) + cursor_samples + int(round(LEAD_OUT_SEC * sr))
        duration_ms = int((total_samples / sr) * 1000)
        return duration_ms, segments_meta

    def synthesize_batch(
        self,
        engine: str,
        items: list[dict],
        speaker_change_pause: float = 0.45,
        on_progress=None,
        job_id: str | None = None,
        cancel_event: threading.Event | None = None,
        previous_job_id: str | None = None,
        resume: bool = False,
        qwen_model: str = "qwen",
    ) -> dict:
        """Synthesize a batch exclusively under _batch_lock and stream WAV directly to disk."""
        reuse: set[int] = set()
        old_segments_dir = None
        qwen_key = _resolve_qwen_model_key(qwen_model) if engine == "qwen" else "qwen"

        if resume:
            if not job_id or len(job_id) != 12 or any(c not in "0123456789abcdef" for c in job_id):
                raise InvalidRequestError("Invalid job ID for resume")
            jid = job_id
            job_dir = self._jobs_dir / jid
            segments_dir = job_dir / "segments"
            segments_dir.mkdir(parents=True, exist_ok=True)
            out_wav = job_dir / "track.wav"
            tmp_wav = job_dir / "track.wav.tmp"
            plan_file = job_dir / "plan.json"
            checkpoint_file = job_dir / "checkpoint.json"
            if not plan_file.exists():
                raise FileNotFoundError(f"Job '{jid}' plan not found")
            stored = json.loads(plan_file.read_text(encoding="utf-8"))
            engine = stored["engine"]
            if engine not in ("qwen", "chatterbox"):
                raise InvalidRequestError(f"Unsupported engine '{engine}'")
            qwen_key = _resolve_qwen_model_key(stored.get("qwen_model")) if engine == "qwen" else "qwen"
            plan = stored["plan"]
            input_plan = stored.get("input_plan") or json.loads(json.dumps(plan))
            for entry in plan:
                if entry["type"] == "segment":
                    self.validate_sample_path(entry["sample_path"])
                    seg_idx = int(entry["segment_index"])
                    if not entry.get("failed") and _valid_segment_wav(segments_dir / f"seg_{seg_idx:04d}.wav"):
                        reuse.add(seg_idx)
            old_segments_dir = segments_dir
            total_segments = sum(1 for entry in plan if entry["type"] == "segment")
        else:
            plan = self._validate_batch_inputs(engine, items, speaker_change_pause)
            input_plan = json.loads(json.dumps(plan))
            total_segments = sum(1 for entry in plan if entry["type"] == "segment")
            jid = job_id or uuid.uuid4().hex[:12]
            job_dir = self._jobs_dir / jid
            segments_dir = job_dir / "segments"
            segments_dir.mkdir(parents=True, exist_ok=True)
            out_wav = job_dir / "track.wav"
            tmp_wav = job_dir / "track.wav.tmp"
            plan_file = job_dir / "plan.json"
            checkpoint_file = job_dir / "checkpoint.json"

            if previous_job_id:
                if len(previous_job_id) != 12 or any(c not in "0123456789abcdef" for c in previous_job_id):
                    raise InvalidRequestError("Invalid previous job ID")
                old_dir = self._jobs_dir / previous_job_id
                old_segments_dir = old_dir / "segments"
                try:
                    previous = json.loads((old_dir / "plan.json").read_text(encoding="utf-8"))
                    if not any(entry.get("failed") for entry in previous["plan"]):
                        reuse = _reusable_segments(
                            input_plan,
                            previous,
                            engine,
                            old_segments_dir,
                            qwen_model=qwen_key,
                        )
                        previous_segments = {
                            entry["segment_index"]: entry
                            for entry in previous["plan"] if entry["type"] == "segment"
                        }
                        for entry in plan:
                            if entry["type"] == "segment" and entry["segment_index"] in reuse and not entry["ref_text"]:
                                entry["ref_text"] = previous_segments[entry["segment_index"]].get("ref_text", "")
                except (OSError, ValueError, KeyError, TypeError):
                    reuse = set()

            _write_json_atomic(plan_file, {
                "engine": engine,
                "qwen_model": qwen_key,
                "sample_rate": None,
                "plan": plan,
                "input_plan": input_plan,
            })

        completed_indices: set[int] = set(reuse)
        _write_json_atomic(checkpoint_file, {
            "completed_segments": len(completed_indices),
            "total_segments": total_segments,
            "completed_indices": sorted(completed_indices),
        })

        with self._batch_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled("Cancelled before batch start")

            # Prepare missing Russian .txt transcripts via Whisper before loading Qwen.
            prepared_transcripts: dict[str, str] = {}
            needs_synthesis = len(reuse) != total_segments
            if engine == "qwen" and needs_synthesis:
                to_prepare: list[tuple[str, Path]] = []
                seen_samples: set[str] = set()
                for entry in plan:
                    if entry["type"] != "segment" or entry["segment_index"] in reuse:
                        continue
                    sp = entry["sample_path"]
                    rt = entry["ref_text"].strip()
                    if sp and not rt and sp not in seen_samples:
                        seen_samples.add(sp)
                        p = Path(sp)
                        if p.exists() and not p.with_suffix(".nonru").exists():
                            to_prepare.append((entry["speaker_tag"], p))

                if to_prepare and self._voice_preparer is None and not model_cached("whisper"):
                    raise RuntimeError("Для голосовых сэмплов без транскрипта скачайте Whisper или добавьте транскрипт")

                if to_prepare:
                    with self._lock:
                        if self._active_engine is not None:
                            self.unload_locked()
                        for spk_tag, spath in to_prepare:
                            if cancel_event is not None and cancel_event.is_set():
                                raise GenerationCancelled("Cancelled during voice preparation")
                            if on_progress is not None:
                                on_progress({
                                    "stage": "preparing_voice",
                                    "segment_index": 0,
                                    "total_segments": total_segments,
                                    "speaker_tag": spk_tag,
                                    "beat_index": 0,
                                    "total_beats": 1,
                                })
                            eff_spath = self._optimize_reference_clip(spath, "", engine)
                            if self._voice_preparer is not None:
                                prepared_transcripts[str(spath)] = self._voice_preparer(eff_spath)
                            else:
                                def _dl_cb(ev: dict):
                                    if on_progress is not None:
                                        ev.setdefault("segment_index", 0)
                                        ev.setdefault("total_segments", total_segments)
                                        on_progress(ev)

                                prepared_transcripts[str(spath)] = ensure_russian_transcript(
                                    eff_spath,
                                    on_progress=_dl_cb,
                                )

            cache_key = qwen_key if engine == "qwen" else engine
            if needs_synthesis and self._model_loader is None and not model_cached(cache_key):
                raise RuntimeError("Сначала скачайте выбранную модель")

            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled("Cancelled before model load")

            if needs_synthesis and on_progress is not None and (
                self._active_engine != engine
                or (engine == "qwen" and getattr(self, "_active_qwen_key", None) != qwen_key)
            ):
                on_progress({
                    "stage": "loading_model",
                    "segment_index": 0,
                    "total_segments": total_segments,
                    "speaker_tag": engine,
                    "beat_index": 0,
                    "total_beats": 1,
                })

            with self._lock:
                model = (
                    self.ensure_engine_locked(engine, qwen_key=qwen_key)
                    if needs_synthesis
                    else None
                )

                sr: int | None = None
                wav_file: sf.SoundFile | None = None
                cursor_samples = 0
                pending_silence_sec = 0.0
                segments_meta: list[dict] = []

                try:
                    for entry in plan:
                        if cancel_event is not None and cancel_event.is_set():
                            raise GenerationCancelled("Cancelled mid-batch")

                        if entry["type"] == "pause":
                            sec = float(entry["seconds"])
                            if wav_file is None or sr is None:
                                pending_silence_sec += sec
                            else:
                                cursor_samples += _write_silence(wav_file, sr, sec)
                            continue

                        seg_idx = int(entry["segment_index"])
                        speaker_tag = entry["speaker_tag"]
                        text = entry["text"]
                        sample_path = Path(entry["sample_path"])
                        ref_text = entry["ref_text"]
                        if not ref_text and str(sample_path) in prepared_transcripts:
                            ref_text = prepared_transcripts[str(sample_path)]
                            entry["ref_text"] = ref_text

                        def _beat_cb(beat_idx: int, beat_total: int, _beat_text: str, s_i=seg_idx, spk=speaker_tag):
                            if on_progress is not None:
                                on_progress({
                                    "stage": "synthesizing",
                                    "segment_index": s_i,
                                    "total_segments": total_segments,
                                    "speaker_tag": spk,
                                    "beat_index": beat_idx,
                                    "total_beats": beat_total,
                                })

                        if on_progress is not None:
                            on_progress({
                                "stage": "synthesizing",
                                "segment_index": seg_idx,
                                "total_segments": total_segments,
                                "speaker_tag": speaker_tag,
                                "beat_index": 0,
                                "total_beats": 1,
                            })

                        if seg_idx in reuse and old_segments_dir is not None:
                            seg_audio, seg_sr = sf.read(str(old_segments_dir / f"seg_{seg_idx:04d}.wav"), dtype="float32")
                            is_failed, fail_reason = False, None
                        else:
                            seg_audio, seg_sr, is_failed, fail_reason = self._synthesize_segment_with_sanity_retry(
                                model=model,
                                engine=engine,
                                text=text,
                                sample_path=sample_path,
                                ref_text=ref_text,
                                on_beat=_beat_cb,
                                cancel_event=cancel_event,
                                use_stress=(qwen_key in QWEN_STRESS_MODELS),
                            )
                        seg_audio = np.asarray(seg_audio, dtype=np.float32).reshape(-1)
                        peak = float(np.max(np.abs(seg_audio))) if len(seg_audio) else 0.0
                        status_tag = "FAILED" if is_failed else "OK"
                        print(
                            f"🎙️  [Batch {seg_idx}/{total_segments}] <{speaker_tag}> ({sample_path.name}) "
                            f"-> {len(seg_audio) / seg_sr:.2f}s (peak={peak:.3f}) [{status_tag}]",
                            flush=True,
                        )

                        if wav_file is None:
                            sr = seg_sr
                            wav_file = sf.SoundFile(
                                str(tmp_wav),
                                mode="w",
                                samplerate=sr,
                                channels=1,
                                subtype="PCM_16",
                                format="WAV",
                            )
                            _write_silence(wav_file, sr, LEAD_IN_SEC)
                            if pending_silence_sec > 0.0:
                                cursor_samples += _write_silence(wav_file, sr, pending_silence_sec)
                                pending_silence_sec = 0.0
                        elif seg_sr != sr:
                            raise RuntimeError(f"Mixed sample rates in batch: {seg_sr} != {sr}")

                        seg_wav_path = segments_dir / f"seg_{seg_idx:04d}.wav"
                        if not (old_segments_dir == segments_dir and seg_idx in reuse):
                            sf.write(str(seg_wav_path), seg_audio, sr, format="WAV", subtype="PCM_16")
                        if not is_failed:
                            completed_indices.add(seg_idx)
                            _write_json_atomic(checkpoint_file, {
                                "completed_segments": len(completed_indices),
                                "total_segments": total_segments,
                                "completed_indices": sorted(completed_indices),
                            })

                        start_ms = int(((cursor_samples / sr) + LEAD_IN_SEC) * 1000)
                        wav_file.write(seg_audio)
                        cursor_samples += len(seg_audio)
                        end_ms = int(((cursor_samples / sr) + LEAD_IN_SEC) * 1000)
                        dur_ms = int((len(seg_audio) / sr) * 1000)

                        entry["failed"] = is_failed
                        entry["fail_reason"] = fail_reason
                        segments_meta.append({
                            "segment_index": seg_idx,
                            "utterance_index": entry.get("utterance_index", seg_idx),
                            "speaker_tag": speaker_tag,
                            "text": text,
                            "start_ms": start_ms,
                            "end_ms": end_ms,
                            "duration_ms": dur_ms,
                            "failed": is_failed,
                            "fail_reason": fail_reason,
                        })

                    if wav_file is None or sr is None:
                        raise RuntimeError("No audio was generated for the provided batch")

                    _write_silence(wav_file, sr, LEAD_OUT_SEC)
                    wav_file.flush()
                    wav_file.close()
                    wav_file = None
                except Exception:
                    if wav_file is not None:
                        try:
                            wav_file.close()
                        except Exception:
                            pass
                    if tmp_wav.exists():
                        try:
                            tmp_wav.unlink()
                        except Exception:
                            pass
                    raise

            os.replace(tmp_wav, out_wav)
            _write_json_atomic(
                plan_file,
                {
                    "engine": engine,
                    "qwen_model": qwen_key,
                    "sample_rate": sr,
                    "plan": plan,
                    "input_plan": input_plan,
                },
            )
            total_samples = int(round(LEAD_IN_SEC * sr)) + cursor_samples + int(round(LEAD_OUT_SEC * sr))
            duration_ms = int((total_samples / sr) * 1000)
            failed_count = sum(1 for s in segments_meta if s.get("failed"))

            return {
                "job_id": jid,
                "engine": engine,
                "sample_rate": sr,
                "duration_ms": duration_ms,
                "wav_path": str(out_wav),
                "segments": segments_meta,
                "utterances": _export_utterances(plan, segments_dir, job_dir, sr, segments_meta=segments_meta),
                "failed_segments": failed_count,
            }

    def regenerate_segment(
        self,
        job_id: str,
        segment_index: int,
        seed_offset: int = 303,
    ) -> dict:
        """Re-synthesize a single segment of an existing job and restitch track.wav."""
        job_dir = self._jobs_dir / job_id
        plan_file = job_dir / "plan.json"
        segments_dir = job_dir / "segments"
        out_wav = job_dir / "track.wav"
        if not plan_file.exists():
            raise FileNotFoundError(f"Job '{job_id}' plan not found")

        stored = json.loads(plan_file.read_text(encoding="utf-8"))
        engine = stored["engine"]
        qwen_key = _resolve_qwen_model_key(stored.get("qwen_model")) if engine == "qwen" else "qwen"
        sr = int(stored["sample_rate"])
        plan = stored["plan"]

        target_entry = next(
            (e for e in plan if e["type"] == "segment" and int(e["segment_index"]) == segment_index),
            None,
        )
        if target_entry is None:
            raise InvalidRequestError(f"Segment {segment_index} not found in job '{job_id}'")

        sample_path = self.validate_sample_path(target_entry["sample_path"])

        with self._batch_lock:
            with self._lock:
                model = self.ensure_engine_locked(engine, qwen_key=qwen_key)
                seg_audio, seg_sr, is_failed, fail_reason = self._synthesize_segment_with_sanity_retry(
                    model=model,
                    engine=engine,
                    text=target_entry["text"],
                    sample_path=sample_path,
                    ref_text=target_entry.get("ref_text", ""),
                    seed_offset=seed_offset,
                    use_stress=(qwen_key in QWEN_STRESS_MODELS),
                )
                if seg_sr != sr:
                    raise RuntimeError(f"Sample rate mismatch during regeneration: {seg_sr} != {sr}")

                seg_wav_path = segments_dir / f"seg_{segment_index:04d}.wav"
                sf.write(str(seg_wav_path), seg_audio, sr, format="WAV", subtype="PCM_16")
                target_entry["failed"] = is_failed
                target_entry["fail_reason"] = fail_reason

            duration_ms, segments_meta = self._stitch_from_plan(plan, segments_dir, out_wav, sr)
            _write_json_atomic(plan_file, {**stored, "plan": plan})
            failed_count = sum(1 for s in segments_meta if s.get("failed"))
            return {
                "job_id": job_id,
                "engine": engine,
                "sample_rate": sr,
                "duration_ms": duration_ms,
                "wav_path": str(out_wav),
                "segments": segments_meta,
                "utterances": _export_utterances(plan, segments_dir, job_dir, sr, segments_meta=segments_meta),
                "failed_segments": failed_count,
            }


@dataclass
class JobRecord:
    job_id: str
    engine: str
    qwen_model: str = "qwen"
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: dict | None = None
    result: dict | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    events: list[tuple[str, dict]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "engine": self.engine,
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobCoordinator:
    """Tracks async synthesis jobs, SSE event fanout, and single-active-job guard."""

    def __init__(self, manager: EngineManager):
        self._manager = manager
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._active_job_id: str | None = None
        self._regen_counter = 0

    def start_job(
        self,
        engine: str,
        items: list[dict],
        speaker_change_pause: float = 0.45,
        previous_job_id: str | None = None,
        qwen_model: str = "qwen",
    ) -> JobRecord:
        # Validate inputs before creating a job or touching active state.
        self._manager._validate_batch_inputs(engine, items, speaker_change_pause)
        qwen_key = _resolve_qwen_model_key(qwen_model) if engine == "qwen" else "qwen"

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active and active.status in ("queued", "running"):
                    raise JobConflictError(
                        f"Job '{self._active_job_id}' is already {active.status}"
                    )

            job_id = uuid.uuid4().hex[:12]
            rec = JobRecord(job_id=job_id, engine=engine, qwen_model=qwen_key)
            self._jobs[job_id] = rec
            self._active_job_id = job_id

        worker = threading.Thread(
            target=self._run_job,
            args=(rec, items, speaker_change_pause, previous_job_id),
            daemon=True,
        )
        worker.start()
        return rec

    def resume_job(self, job_id: str) -> JobRecord:
        if len(job_id) != 12 or any(c not in "0123456789abcdef" for c in job_id):
            raise InvalidRequestError("Invalid job ID")
        plan_file = self._manager._jobs_dir / job_id / "plan.json"
        if not plan_file.exists():
            raise FileNotFoundError(f"Job '{job_id}' plan not found")
        stored = json.loads(plan_file.read_text(encoding="utf-8"))
        engine = str(stored.get("engine") or "qwen")
        if engine not in ("qwen", "chatterbox"):
            raise InvalidRequestError(f"Unsupported engine '{engine}'")

        qwen_key = _resolve_qwen_model_key(stored.get("qwen_model")) if engine == "qwen" else "qwen"

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active and active.status in ("queued", "running"):
                    raise JobConflictError(
                        f"Job '{self._active_job_id}' is already {active.status}"
                    )

            rec = JobRecord(job_id=job_id, engine=engine, qwen_model=qwen_key)
            self._jobs[job_id] = rec
            self._active_job_id = job_id

        worker = threading.Thread(
            target=self._run_job,
            args=(rec, [], 0.45, None, True),
            daemon=True,
        )
        worker.start()
        return rec

    def _emit(self, rec: JobRecord, event_name: str, data: dict) -> None:
        with rec.cond:
            rec.events.append((event_name, data))
            rec.updated_at = time.time()
            rec.cond.notify_all()

    def _run_job(
        self,
        rec: JobRecord,
        items: list[dict],
        speaker_change_pause: float,
        previous_job_id: str | None,
        resume: bool = False,
    ) -> None:
        with rec.cond:
            rec.status = "running"
            rec.updated_at = time.time()
            rec.cond.notify_all()

        def on_progress(p: dict) -> None:
            with rec.cond:
                rec.progress = p
                rec.events.append(("progress", p))
                rec.updated_at = time.time()
                rec.cond.notify_all()

        try:
            result = self._manager.synthesize_batch(
                engine=rec.engine,
                items=items,
                speaker_change_pause=speaker_change_pause,
                on_progress=on_progress,
                job_id=rec.job_id,
                cancel_event=rec.cancel_event,
                previous_job_id=previous_job_id,
                resume=resume,
                qwen_model=rec.qwen_model,
            )
            with rec.cond:
                rec.status = "completed"
                rec.result = result
                rec.events.append(("done", result))
                rec.updated_at = time.time()
                rec.cond.notify_all()
        except GenerationCancelled:
            with rec.cond:
                rec.status = "cancelled"
                rec.error = "Генерация отменена пользователем"
                rec.events.append(("cancelled", {"job_id": rec.job_id, "message": rec.error}))
                rec.updated_at = time.time()
                rec.cond.notify_all()
        except Exception as exc:
            with rec.cond:
                rec.status = "failed"
                rec.error = str(exc)
                rec.events.append(("error", {"job_id": rec.job_id, "message": str(exc)}))
                rec.updated_at = time.time()
                rec.cond.notify_all()
        finally:
            with self._lock:
                if self._active_job_id == rec.job_id:
                    self._active_job_id = None

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
        if rec is None:
            return None
        rec.cancel_event.set()
        return rec

    def regenerate_segment(self, job_id: str, segment_index: int) -> dict:
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active and active.status in ("queued", "running"):
                    raise JobConflictError(
                        f"Cannot regenerate while job '{self._active_job_id}' is active"
                    )
            self._regen_counter += 1
            seed_offset = 300 + self._regen_counter * 17
            rec = self._jobs.get(job_id)

        res = self._manager.regenerate_segment(job_id, segment_index, seed_offset=seed_offset)
        if rec is not None:
            with rec.cond:
                rec.result = res
                rec.updated_at = time.time()
        return res


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, max_connections: int = MAX_CONCURRENT_REQUESTS):
        self.conn_semaphore = threading.BoundedSemaphore(max_connections)
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request, client_address):
        if not self.conn_semaphore.acquire(blocking=False):
            body = b'{"error": "Too many concurrent requests"}'
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                    b"Connection: close\r\n\r\n" + body
                )
            except Exception:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.conn_semaphore.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.conn_semaphore.release()


def make_handler(
    manager: EngineManager,
    coordinator: JobCoordinator | None = None,
    auth_token: str | None = None,
):
    coord = coordinator or JobCoordinator(manager)
    expected_token = auth_token
    downloads = ModelDownloads()
    atexit.register(downloads.stop)

    class VoiceDaemonHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.request.settimeout(SOCKET_TIMEOUT_SECONDS)

        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache")
            if code >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def _check_host(self) -> bool:
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            port = self.server.server_address[1]
            allowed = {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
                f"[::1]:{port}",
            }
            if host_hdr not in allowed:
                self._send_json(403, {"error": f"Forbidden Host header: {host_hdr}"})
                return False
            return True

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            auth = (self.headers.get("Authorization") or "").strip()
            if not auth.startswith("Bearer "):
                self._send_json(401, {"error": "Unauthorized: missing Bearer token"})
                return False
            supplied = auth[len("Bearer "):].strip()
            if not hmac.compare_digest(supplied, expected_token):
                self._send_json(401, {"error": "Unauthorized: invalid Bearer token"})
                return False
            return True

        def _read_json_body(self) -> dict | None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(415, {"error": "Unsupported Media Type: expected application/json"})
                return None

            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_json(400, {"error": "Missing Content-Length header"})
                return None
            try:
                content_length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return None

            if content_length <= 0:
                self._send_json(400, {"error": "Empty request body"})
                return None
            if content_length > MAX_BODY_BYTES:
                self._send_json(
                    413,
                    {"error": f"Request body exceeds limit ({MAX_BODY_BYTES} bytes)"},
                )
                return None

            body_bytes = self.rfile.read(content_length)
            try:
                parsed = json.loads(body_bytes.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Malformed JSON: {exc}"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return None
            return parsed

        def do_GET(self):
            if not self._check_host():
                return

            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "active_engine": manager.active_engine,
                    "model_loaded": manager.active_engine is not None,
                    "idle_unload_seconds": manager.idle_unload_seconds,
                    "idle_seconds": manager.idle_seconds(),
                    "supported_engines": ["qwen", "chatterbox"],
                    "models": {
                        "qwen": DEFAULT_QWEN_MODEL,
                        "chatterbox": DEFAULT_CHATTERBOX_MODEL,
                        "voice_design": DEFAULT_VOICE_DESIGN_MODEL,
                    },
                    "model_cache": {name: model_cached(name) for name in MODEL_DOWNLOADS},
                })
                return

            if not self._check_auth():
                return

            if self.path == "/v1/models/download":
                self._send_json(200, downloads.snapshot())
                return

            if self.path == "/v1/dictionary":
                self._send_json(200, {"entries": manager.get_dictionary()})
                return

            if self.path == "/v1/consent":
                self._send_json(200, manager.get_consent_state())
                return

            if self.path == "/v1/voices":
                root = manager.voice_root
                if root is None:
                    self._send_json(200, {"folder": None, "voices": []})
                    return
                try:
                    samples = scan_voice_folder(root)
                    self._send_json(200, {
                        "folder": str(root),
                        "voices": _serialize_voice_samples(samples),
                    })
                except FileNotFoundError:
                    self._send_json(200, {"folder": str(root), "voices": []})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path.startswith("/v1/jobs/"):
                rest = self.path[len("/v1/jobs/"):]
                if rest.endswith("/events"):
                    job_id = rest[:-len("/events")].strip("/")
                    rec = coord.get_job(job_id)
                    if rec is None:
                        self._send_json(404, {"error": f"Job '{job_id}' not found"})
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-transform")
                    self.send_header("Connection", "close")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()

                    sent_idx = 0
                    try:
                        while True:
                            with rec.cond:
                                while sent_idx >= len(rec.events) and rec.status in ("queued", "running"):
                                    rec.cond.wait(timeout=5.0)
                                    if sent_idx >= len(rec.events) and rec.status in ("queued", "running"):
                                        # Release lock briefly to send SSE keepalive
                                        break
                                pending = rec.events[sent_idx:]
                                sent_idx = len(rec.events)
                                done_status = rec.status

                            if not pending and done_status in ("queued", "running"):
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue

                            for ev_name, ev_data in pending:
                                msg = f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
                                self.wfile.write(msg.encode("utf-8"))
                                self.wfile.flush()

                            if done_status in ("completed", "failed", "cancelled") and sent_idx >= len(rec.events):
                                break
                    except (BrokenPipeError, ConnectionResetError):
                        print(f"⚡ [Voice Daemon] SSE client disconnected from job {job_id}.")
                    return

                job_id = rest.strip("/")
                if "/" not in job_id and job_id:
                    rec = coord.get_job(job_id)
                    if rec is None:
                        self._send_json(404, {"error": f"Job '{job_id}' not found"})
                        return
                    self._send_json(200, rec.to_dict())
                    return

            self._send_json(404, {"error": "Route Not Found"})

        def do_DELETE(self):
            if not self._check_host():
                return
            if not self._check_auth():
                return

            if self.path == "/v1/models/download":
                self._send_json(200, downloads.stop())
                return

            if self.path.startswith("/v1/jobs/"):
                job_id = self.path[len("/v1/jobs/"):].strip("/")
                if "/" not in job_id and job_id:
                    rec = coord.cancel_job(job_id)
                    if rec is None:
                        self._send_json(404, {"error": f"Job '{job_id}' not found"})
                        return
                    self._send_json(200, {"job_id": job_id, "cancelling": True, "status": rec.status})
                    return

            self._send_json(404, {"error": "Route Not Found"})

        def do_PUT(self):
            if not self._check_host() or not self._check_auth():
                return
            if self.path == "/v1/dictionary":
                req = self._read_json_body()
                if req is None:
                    return
                entries = req.get("entries")
                if not isinstance(entries, list):
                    self._send_json(400, {"error": "Field 'entries' must be a list"})
                    return
                try:
                    saved = manager.save_dictionary(entries)
                    self._send_json(200, {"entries": saved})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            if not self._check_host():
                return
            if not self._check_auth():
                return

            if self.path == "/v1/models/download":
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    self._send_json(202, downloads.start(req.get("model")))
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                except JobConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                return

            if self.path == "/v1/voices/denoise":
                req = self._read_json_body()
                if req is None:
                    return
                sample_path_str = str(req.get("sample_path") or "").strip()
                try:
                    sample_path = manager.validate_sample_path(sample_path_str)
                    res = denoise_voice_sample(sample_path)
                    self._send_json(200, res)
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/voices/scan":
                req = self._read_json_body()
                if req is None:
                    return
                folder = str(req.get("folder") or "").strip()
                if not folder:
                    self._send_json(400, {"error": "Field 'folder' is required"})
                    return
                try:
                    resolved_root = Path(folder).expanduser().resolve()
                    samples = scan_voice_folder(resolved_root)
                    manager.set_voice_root(resolved_root)
                    self._send_json(200, {
                        "folder": str(resolved_root),
                        "voices": _serialize_voice_samples(samples),
                    })
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/preprocess":
                req = self._read_json_body()
                if req is None:
                    return
                text = str(req.get("text") or "")
                engine = str(req.get("engine") or "qwen")
                if not text.strip():
                    self._send_json(400, {"error": "Field 'text' is required"})
                    return
                if engine not in ("qwen", "chatterbox"):
                    self._send_json(400, {"error": f"Unsupported engine '{engine}'"})
                    return
                try:
                    preprocessed, unknown_words = manager.preprocess_with_unknown(text, engine=engine)
                    self._send_json(200, {
                        "engine": engine,
                        "preprocessed_text": preprocessed,
                        "unknown_words": unknown_words,
                    })
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/consent":
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    self._send_json(200, manager.grant_consent(str(req.get("voice_folder") or "")))
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if self.path == "/v1/preview/cancel":
                self._send_json(200, {"cancelled": manager.cancel_preview()})
                return

            if self.path == "/v1/models/unload":
                try:
                    self._send_json(200, manager.unload_now())
                except JobConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                return

            if self.path == "/v1/settings/idle-unload":
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    secs = float(req.get("seconds", 600))
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "Field 'seconds' must be a number"})
                    return
                updated = manager.set_idle_unload_seconds(secs)
                self._send_json(200, {"idle_unload_seconds": updated})
                return

            if self.path == "/v1/models/delete":
                req = self._read_json_body()
                if req is None:
                    return
                model_key = str(req.get("model") or "")
                dl_state = downloads.snapshot()
                if dl_state.get("status") in ("running", "cancelling") and dl_state.get("model") == model_key:
                    self._send_json(409, {"error": "Сначала отмените активное скачивание этой модели"})
                    return
                try:
                    self._send_json(200, manager.delete_model_cache(model_key))
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                except JobConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/voice-design":
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    def _opt_float(key: str) -> float | None:
                        val = req.get(key)
                        return None if val is None or val == "" else float(val)

                    def _opt_int(key: str) -> int | None:
                        val = req.get(key)
                        return None if val is None or val == "" else int(val)

                    res = manager.generate_voice_design(
                        text=str(req.get("text") or ""),
                        instruct=str(req.get("instruct") or ""),
                        model_key=str(req.get("model_key") or "voice_design"),
                        speaker=str(req.get("speaker") or ""),
                        language=str(req.get("language") or "auto"),
                        temperature=_opt_float("temperature"),
                        max_tokens=_opt_int("max_tokens"),
                        top_k=_opt_int("top_k"),
                        top_p=_opt_float("top_p"),
                        repetition_penalty=_opt_float("repetition_penalty"),
                        verbose=bool(req.get("verbose", False)),
                        stream=bool(req.get("stream", False)),
                        streaming_interval=float(req.get("streaming_interval", 2.0)),
                    )
                    self._send_json(200, res)
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                except JobConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/cache/clear":
                req = self._read_json_body()
                if req is None:
                    return
                res = manager.clear_cache(
                    job_id=req.get("job_id"),
                    text=req.get("text"),
                    engine=req.get("engine"),
                    sample_path_str=req.get("sample_path"),
                )
                self._send_json(200, res)
                return

            if self.path == "/v1/preview":
                req = self._read_json_body()
                if req is None:
                    return
                try:
                    res = manager.preview_utterance(
                        engine=str(req.get("engine") or "qwen"),
                        text=str(req.get("text") or ""),
                        sample_path_str=str(req.get("sample_path") or ""),
                        ref_text=str(req.get("ref_text") or ""),
                        draft=bool(req.get("draft", True)),
                        qwen_model=str(req.get("qwen_model") or "qwen"),
                    )
                    self._send_json(200, res)
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                except ConsentRequiredError as exc:
                    self._send_json(403, {"error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": str(exc)})
                except JobConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/v1/jobs":
                req = self._read_json_body()
                if req is None:
                    return
                engine = str(req.get("engine") or "qwen")
                items = req.get("items")
                speaker_change_pause = req.get("speaker_change_pause", 0.45)
                try:
                    rec = coord.start_job(
                        engine=engine,
                        items=items,
                        speaker_change_pause=speaker_change_pause,
                        previous_job_id=req.get("previous_job_id"),
                        qwen_model=str(req.get("qwen_model") or "qwen"),
                    )
                    self._send_json(202, {"job_id": rec.job_id, "status": rec.status})
                except InvalidRequestError as exc:
                    self._send_json(400, {"error": str(exc)})
                except ConsentRequiredError as exc:
                    self._send_json(403, {"error": str(exc)})
                except FileNotFoundError as exc:
                    self._send_json(400, {"error": str(exc)})
                except JobConflictError as exc:
                    self._send_json(409, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path.startswith("/v1/jobs/") and self.path.endswith("/resume"):
                parts = self.path.strip("/").split("/")
                if len(parts) == 4 and parts[0] == "v1" and parts[1] == "jobs" and parts[3] == "resume":
                    job_id = parts[2]
                    try:
                        rec = coord.resume_job(job_id)
                        self._send_json(202, {"job_id": rec.job_id, "status": rec.status})
                    except InvalidRequestError as exc:
                        self._send_json(400, {"error": str(exc)})
                    except FileNotFoundError as exc:
                        self._send_json(404, {"error": str(exc)})
                    except JobConflictError as exc:
                        self._send_json(409, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(500, {"error": str(exc)})
                    return

            if self.path.startswith("/v1/jobs/") and self.path.endswith("/regenerate"):
                parts = self.path.strip("/").split("/")
                # Expected: ["v1", "jobs", "<job_id>", "segments", "<seg_idx>", "regenerate"]
                if len(parts) == 6 and parts[0] == "v1" and parts[1] == "jobs" and parts[3] == "segments":
                    req = self._read_json_body()
                    if req is None:
                        return
                    job_id = parts[2]
                    try:
                        seg_idx = int(parts[4])
                    except ValueError:
                        self._send_json(400, {"error": "Invalid segment_index"})
                        return
                    try:
                        updated = coord.regenerate_segment(job_id, seg_idx)
                        self._send_json(200, updated)
                    except InvalidRequestError as exc:
                        self._send_json(400, {"error": str(exc)})
                    except FileNotFoundError as exc:
                        self._send_json(404, {"error": str(exc)})
                    except JobConflictError as exc:
                        self._send_json(409, {"error": str(exc)})
                    except Exception as exc:
                        self._send_json(500, {"error": str(exc)})
                    return

            if self.path == "/v1/synthesize/batch":
                req = self._read_json_body()
                if req is None:
                    return
                engine = str(req.get("engine") or "qwen")
                items = req.get("items")
                speaker_change_pause = req.get("speaker_change_pause", 0.45)

                try:
                    manager._validate_batch_inputs(engine, items, speaker_change_pause)
                except (InvalidRequestError, FileNotFoundError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                def send_sse(event_name: str, data: dict) -> None:
                    msg = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()

                try:
                    result = manager.synthesize_batch(
                        engine=engine,
                        items=items,
                        speaker_change_pause=float(speaker_change_pause),
                        on_progress=lambda p: send_sse("progress", p),
                    )
                    send_sse("done", result)
                except (BrokenPipeError, ConnectionResetError):
                    print("⚡ [Voice Daemon] Client disconnected mid-batch.")
                except Exception as exc:
                    try:
                        send_sse("error", {"message": str(exc)})
                    except Exception:
                        pass
                return

            self._send_json(404, {"error": "Route Not Found"})

    return VoiceDaemonHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 0,
    manager: EngineManager | None = None,
    coordinator: JobCoordinator | None = None,
    auth_token: str | None = None,
) -> BoundedThreadingHTTPServer:
    mgr = manager or EngineManager()
    coord = coordinator or JobCoordinator(mgr)
    token = auth_token if auth_token is not None else os.environ.get("RUVOICE_DAEMON_TOKEN")
    return BoundedThreadingHTTPServer(
        (host, port),
        make_handler(mgr, coordinator=coord, auth_token=token),
    )


def run_daemon(
    host: str = "127.0.0.1",
    port: int = 4324,
    preload: str | None = None,
    data_dir: Path | None = None,
) -> None:
    mgr = EngineManager(data_dir=data_dir)
    if preload in ("qwen", "chatterbox"):
        with mgr._lock:
            mgr.ensure_engine_locked(preload)

    # Warm accentizer in background on startup so first preview/synthesis has zero cold lag
    # and never races with batch synthesis.
    threading.Thread(target=get_accentizer, daemon=True).start()

    def _watch_idle():
        while True:
            interval = 15.0
            if mgr.idle_unload_seconds > 0:
                interval = min(15.0, max(0.5, mgr.idle_unload_seconds / 2.0))
            time.sleep(interval)
            try:
                mgr.maybe_unload_idle()
            except Exception:
                pass

    threading.Thread(target=_watch_idle, daemon=True).start()

    token = os.environ.get("RUVOICE_DAEMON_TOKEN") or secrets.token_hex(32)
    server = create_server(host=host, port=port, manager=mgr, auth_token=token)
    actual_port = server.server_address[1]
    daemon_info_file = mgr.data_dir / "daemon.json"
    _write_json_atomic(daemon_info_file, {"port": actual_port, "token": token, "pid": os.getpid()})
    try:
        os.chmod(daemon_info_file, 0o600)
    except OSError:
        pass
    print(f"RUVOICE_DAEMON_PORT={actual_port}", flush=True)
    print(f"🔊 RuVoice Daemon running on http://{host}:{actual_port}", flush=True)

    def shutdown_signal(_sig, _frame):
        try:
            print("\nStopping RuVoice Daemon...")
        except Exception:
            pass
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_signal)
    signal.signal(signal.SIGTERM, shutdown_signal)

    # Exit automatically if the parent Tauri/launcher process dies (e.g. Ctrl+C or Force Quit).
    initial_ppid = os.getppid()
    if initial_ppid > 1:
        def _watch_parent():
            while True:
                time.sleep(2.0)
                if os.getppid() != initial_ppid:
                    # stdout may already be a closed pipe (parent force-quit/crash):
                    # never let a broken print strand the daemon and its model in memory.
                    try:
                        print("👋 Parent process exited — stopping RuVoice Daemon.", flush=True)
                    except Exception:
                        pass
                    threading.Thread(target=server.shutdown, daemon=True).start()
                    # Hard deadline: do not wait forever for an in-flight request.
                    time.sleep(3.0)
                    os._exit(0)

        threading.Thread(target=_watch_parent, daemon=True).start()

    try:
        server.serve_forever()
    finally:
        try:
            if daemon_info_file.is_file():
                info = json.loads(daemon_info_file.read_text(encoding="utf-8"))
                if info.get("pid") == os.getpid():
                    daemon_info_file.unlink()
        except Exception:
            pass
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RuVoice Local HTTP/SSE Synthesis Daemon")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SPEECH_DAEMON_PORT", 4324)),
        help="Bind port (use 0 for an ephemeral free port)",
    )
    parser.add_argument(
        "--preload",
        choices=["qwen", "chatterbox"],
        default=None,
        help="Optionally preload an engine on startup",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory for jobs and runtime artifacts",
    )
    args = parser.parse_args()
    run_daemon(
        host=args.host,
        port=args.port,
        preload=args.preload,
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )
