"""Normalize all WAV files in a folder to target LUFS using one shared gain."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ruvoice.audio import measure_lufs  # noqa: E402


def normalize_folder(
    wav_dir: Path,
    target_lufs: float = -16.0,
    max_peak_db: float = -1.0,
    extra_files: list[Path] | None = None,
) -> dict:
    wav_files = sorted(p for p in wav_dir.glob("*.wav") if p.is_file())
    seen = {p.resolve() for p in wav_files}
    for p in extra_files or []:
        if p.is_file() and p.resolve() not in seen:
            wav_files.append(p)
            seen.add(p.resolve())
    if not wav_files:
        return {"files": 0, "gain_db": 0.0, "measured_lufs": -70.0}

    chunks: list[np.ndarray] = []
    sr_ref: int | None = None
    peak = 0.0
    for p in wav_files:
        data, sr = sf.read(str(p), dtype="float32")
        arr = np.asarray(data, dtype=np.float32).reshape(-1)
        if sr_ref is None:
            sr_ref = sr
        if len(arr):
            peak = max(peak, float(np.max(np.abs(arr))))
            chunks.append(arr)

    if not chunks or sr_ref is None or peak <= 1e-6:
        return {"files": len(wav_files), "gain_db": 0.0, "measured_lufs": -70.0}

    combined = np.concatenate(chunks)
    measured = measure_lufs(combined, sr_ref)
    if measured <= -69.0:
        return {"files": len(wav_files), "gain_db": 0.0, "measured_lufs": measured}

    desired_gain_db = target_lufs - measured
    max_peak_linear = 10.0 ** (max_peak_db / 20.0)
    max_gain_linear = max_peak_linear / peak
    gain_linear = min(10.0 ** (desired_gain_db / 20.0), max_gain_linear)
    gain_db = 20.0 * float(np.log10(max(gain_linear, 1e-12)))

    for p in wav_files:
        data, sr = sf.read(str(p), dtype="float32")
        scaled = np.clip(np.asarray(data, dtype=np.float32) * gain_linear, -0.999, 0.999)
        sf.write(str(p), scaled, sr, format="WAV", subtype="PCM_16")

    return {"files": len(wav_files), "gain_db": round(gain_db, 2), "measured_lufs": round(measured, 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize WAV folder with shared LUFS gain")
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument("--extra", type=Path, action="append", default=[])
    args = parser.parse_args()
    res = normalize_folder(args.wav_dir, target_lufs=args.target_lufs, extra_files=args.extra)
    print(f"Normalized {res['files']} files (measured={res['measured_lufs']} LUFS, gain={res['gain_db']} dB)")
