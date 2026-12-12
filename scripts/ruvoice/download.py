"""HuggingFace model cache inspection and progress-aware download helpers."""

import fnmatch
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable


def hf_model_cache_dir(repo_id: str) -> Path:
    """Return the HuggingFace hub cache directory for a given repo_id."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        base = Path(HF_HUB_CACHE)
    except Exception:
        base = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    return base / f"models--{repo_id.replace('/', '--')}"


def delete_hf_model_cache(repo_id: str) -> bool:
    """Delete cached HuggingFace snapshot directory for repo_id. Returns True if removed."""
    if "/" not in repo_id:
        return False
    cache_dir = hf_model_cache_dir(repo_id)
    if not cache_dir.exists():
        return False
    shutil.rmtree(cache_dir)
    return True


def is_hf_model_cached(
    repo_id: str,
    revision: str | None = None,
    required_files: tuple[str, ...] = ("config.json", "model.safetensors"),
) -> bool:
    """Return True if a local path exists or required files are in HF cache."""
    local = Path(repo_id).expanduser()
    if local.exists():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        for fname in required_files:
            cached = try_to_load_from_cache(repo_id, fname, revision=revision)
            if not isinstance(cached, str) or not Path(cached).exists():
                return False
        return True
    except Exception:
        return False


def resolve_hf_model_path(
    repo_id: str,
    revision: str | None = None,
) -> Path | None:
    """Resolve a cached local snapshot directory for a pinned HF revision."""
    local = Path(repo_id).expanduser()
    if local.exists():
        return local
    try:
        from huggingface_hub import snapshot_download

        path_str = snapshot_download(repo_id, revision=revision, local_files_only=True)
        return Path(path_str)
    except Exception:
        return None


def ensure_hf_model_downloaded(
    repo_id: str,
    label: str,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    required_files: tuple[str, ...] = ("config.json", "model.safetensors"),
    cancel_event=None,
) -> str | None:
    """Download a HuggingFace model snapshot if not cached, reporting byte progress."""
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Загрузка отменена")
    if is_hf_model_cached(repo_id, revision=revision, required_files=required_files):
        resolved = resolve_hf_model_path(repo_id, revision=revision)
        return str(resolved) if resolved is not None else None

    if on_progress is not None:
        on_progress({
            "stage": "downloading_model",
            "speaker_tag": label,
            "model_id": repo_id,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "beat_index": 0,
            "total_beats": 100,
        })

    print(f"⬇️  [Download] First-run download of {label} ({repo_id})...")

    from huggingface_hub import snapshot_download
    from tqdm.auto import tqdm as base_tqdm

    last_emit = [0.0]
    last_pct = [-1]
    tqdm_max_bytes = [0]
    repo_total_bytes = [0]

    if on_progress is not None and "/" in repo_id:
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
            siblings = info.siblings or []
            if allow_patterns:
                siblings = [
                    s for s in siblings
                    if any(fnmatch.fnmatch(getattr(s, "rfilename", "") or "", pat) for pat in allow_patterns)
                ]
            repo_total_bytes[0] = sum(int(getattr(s, "size", 0) or 0) for s in siblings)
            if repo_total_bytes[0] > 0:
                on_progress({
                    "stage": "downloading_model",
                    "speaker_tag": label,
                    "model_id": repo_id,
                    "downloaded_bytes": 0,
                    "total_bytes": repo_total_bytes[0],
                    "beat_index": 0,
                    "total_beats": 100,
                })
        except Exception:
            pass

    class _ProgressTqdm(base_tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            description = str(getattr(self, "desc", "") or "")
            # Recent huggingface_hub supplies separate transfer and reconstruction
            # bars. Reconstruction includes resumed bytes and represents the
            # complete model; do not interleave it with transfer progress.
            self._track_bytes = getattr(self, "unit", None) == "B" and "Downloading bytes" not in description

        def update(self, n=1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Загрузка отменена")
            res = super().update(n)
            if self._track_bytes and on_progress is not None:
                total = int(self.total or 0) or repo_total_bytes[0]
                done = int(self.n or 0)
                if done > tqdm_max_bytes[0]:
                    tqdm_max_bytes[0] = done
                pct = int(round((done / total) * 100)) if total > 0 else 0
                now = time.monotonic()
                if (now - last_emit[0] >= 0.25) or (pct != last_pct[0] and pct >= 100):
                    last_emit[0] = now
                    last_pct[0] = pct
                    on_progress({
                        "stage": "downloading_model",
                        "speaker_tag": label,
                        "model_id": repo_id,
                        "downloaded_bytes": done,
                        "total_bytes": total,
                        "beat_index": min(100, max(0, pct)),
                        "total_beats": 100,
                    })
            return res

        def close(self):
            if self._track_bytes and on_progress is not None and (self.total or 0) > 0:
                total = int(self.total or 0)
                done = int(self.n or 0)
                if done >= total and last_pct[0] < 100:
                    last_pct[0] = 100
                    on_progress({
                        "stage": "downloading_model",
                        "speaker_tag": label,
                        "model_id": repo_id,
                        "downloaded_bytes": total,
                        "total_bytes": total,
                        "beat_index": 100,
                        "total_beats": 100,
                    })
            return super().close()

    stop_monitor = threading.Event()

    def _monitor_blobs() -> None:
        if on_progress is None or "/" not in repo_id:
            return
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            blobs_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "blobs"
        except Exception:
            blobs_dir = Path(os.path.expanduser("~/.cache/huggingface/hub")) / f"models--{repo_id.replace('/', '--')}" / "blobs"
        last_blob_bytes = -1
        while not stop_monitor.wait(0.4):
            if cancel_event is not None and cancel_event.is_set():
                return
            if tqdm_max_bytes[0] > 0:
                continue
            try:
                if not blobs_dir.is_dir():
                    continue
                blob_bytes = sum(f.stat().st_size for f in blobs_dir.iterdir() if f.is_file())
            except Exception:
                continue
            if blob_bytes != last_blob_bytes:
                last_blob_bytes = blob_bytes
                total = repo_total_bytes[0]
                pct = int(round((blob_bytes / total) * 100)) if total > 0 else 0
                on_progress({
                    "stage": "downloading_model",
                    "speaker_tag": label,
                    "model_id": repo_id,
                    "downloaded_bytes": blob_bytes,
                    "total_bytes": total,
                    "beat_index": min(100, max(0, pct)),
                    "total_beats": 100,
                })

    monitor_thread = threading.Thread(target=_monitor_blobs, daemon=True)
    monitor_thread.start()
    try:
        result = snapshot_download(
            repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            tqdm_class=_ProgressTqdm,
        )
    finally:
        stop_monitor.set()
        monitor_thread.join(timeout=1.0)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Загрузка отменена")
    return result


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 3:
        sys.exit(2)
    _repo = sys.argv[1]
    _label = sys.argv[2]
    _rev = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
    _allow = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None

    def _emit(ev: dict[str, Any]) -> None:
        print("PROGRESS:" + json.dumps(ev, ensure_ascii=False), flush=True)

    ensure_hf_model_downloaded(
        _repo,
        label=_label,
        revision=_rev,
        allow_patterns=_allow,
        on_progress=_emit,
    )
