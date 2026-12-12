"""DPDFNet2 (Ceva, Apache-2.0) CPU audio denoiser for reference voice samples."""

from __future__ import annotations

import math
import shutil
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .audio import analyze_voice_sample

DPDFNET_REPO_ID = "Ceva-IP/DPDFNet"
DPDFNET_REVISION = "dd6818d00f50c836fed43a6243ebe49116de5964"
DPDFNET_ONNX_FILE = "onnx/dpdfnet2_48khz_hr.onnx"
DPDFNET_RATE = 48000

_lock = threading.Lock()
_cached_model: tuple[Path, "_DPDFNetModel"] | None = None


def resolve_dpdfnet_model() -> Path:
    """Resolve cached DPDFNet2 ONNX model or download it from HuggingFace."""
    from huggingface_hub import hf_hub_download

    try:
        local = hf_hub_download(
            repo_id=DPDFNET_REPO_ID,
            filename=DPDFNET_ONNX_FILE,
            revision=DPDFNET_REVISION,
            local_files_only=True,
        )
        return Path(local)
    except Exception:
        downloaded = hf_hub_download(
            repo_id=DPDFNET_REPO_ID,
            filename=DPDFNET_ONNX_FILE,
            revision=DPDFNET_REVISION,
        )
        return Path(downloaded)


class _DPDFNetModel:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        ins, outs = self.session.get_inputs(), self.session.get_outputs()
        self.names = (ins[0].name, ins[1].name, outs[0].name, outs[1].name)
        meta = self.session.get_modelmeta().custom_metadata_map
        erb = int(meta["erb_norm_state_size"])
        spec = int(meta["spec_norm_state_size"])
        self.init_state = np.zeros(int(meta["state_size"]), dtype=np.float32)
        self.init_state[:erb] = [float(v) for v in meta["erb_norm_init"].split(",")]
        self.init_state[erb : erb + spec] = [float(v) for v in meta["spec_norm_init"].split(",")]
        self.win = (int(ins[0].shape[-2]) - 1) * 2
        self.hop = self.win // 2
        s = np.sin(0.5 * np.pi * (np.arange(self.win) + 0.5) / self.hop)
        self.window = np.sin(0.5 * np.pi * s * s).astype(np.float32)
        self.delay = self.win * 2


def _get_model(path: Path) -> _DPDFNetModel:
    global _cached_model
    with _lock:
        if _cached_model is not None and _cached_model[0] == path:
            return _cached_model[1]
        model = _DPDFNetModel(path)
        _cached_model = (path, model)
        return model


def _resample_1d(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(x) == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return resample_poly(x, up, down).astype(np.float32)


def denoise_audio_array(audio: np.ndarray, sr: int, model_path: Path | None = None) -> tuple[np.ndarray, int]:
    """Denoise a 1D or 2D audio array using DPDFNet2 and return (cleaned_audio, sr)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if len(arr) == 0 or sr <= 0:
        return arr, sr

    m_path = model_path or resolve_dpdfnet_model()
    m = _get_model(m_path)

    x_48k = _resample_1d(arr, sr, DPDFNET_RATE)
    target_len_48k = len(x_48k)

    padded = np.concatenate([x_48k, np.zeros(m.delay + m.win, dtype=np.float32)])
    state = m.init_state.copy()
    overlap = np.zeros(m.win, dtype=np.float32)
    out_chunks: list[np.ndarray] = []

    spec_in, state_in, spec_out, state_out = m.names
    n_frames = (len(padded) - m.win) // m.hop + 1 if len(padded) >= m.win else 0
    for i in range(n_frames):
        frame_in = padded[i * m.hop : i * m.hop + m.win] * m.window
        f = np.fft.rfft(frame_in)
        spec = np.stack([f.real, f.imag], axis=-1).astype(np.float32)[None, None]
        e, state = m.session.run([spec_out, state_out], {spec_in: spec, state_in: state})
        frame_out = np.fft.irfft(e[0, 0, :, 0] + 1j * e[0, 0, :, 1], n=m.win).astype(np.float32) * m.window
        overlap += frame_out
        out_chunks.append(overlap[: m.hop].copy())
        overlap = np.concatenate([overlap[m.hop :], np.zeros(m.hop, dtype=np.float32)])

    y_48k = np.concatenate(out_chunks) if out_chunks else np.zeros(0, dtype=np.float32)
    y_48k = y_48k[m.delay : m.delay + target_len_48k]
    if len(y_48k) < target_len_48k:
        y_48k = np.pad(y_48k, (0, target_len_48k - len(y_48k))).astype(np.float32)

    if sr == DPDFNET_RATE:
        return y_48k, sr
    y_out = _resample_1d(y_48k, DPDFNET_RATE, sr)
    if len(y_out) > len(arr):
        y_out = y_out[: len(arr)]
    elif len(y_out) < len(arr):
        y_out = np.pad(y_out, (0, len(arr) - len(y_out))).astype(np.float32)
    return y_out, sr


def denoise_voice_sample(
    sample_path: Path,
    model_path: Path | None = None,
    output_path: Path | None = None,
) -> dict:
    """Clean a voice sample file with DPDFNet2 and save a *_clean.wav copy + transcript."""
    before_quality = analyze_voice_sample(sample_path)
    audio, sr = sf.read(str(sample_path), dtype="float32", always_2d=False)
    cleaned, out_sr = denoise_audio_array(audio, sr, model_path=model_path)

    dest = output_path or sample_path.with_name(f"{sample_path.stem}_clean.wav")
    sf.write(str(dest), cleaned, out_sr, format="WAV", subtype="PCM_16")

    src_txt = sample_path.with_suffix(".txt")
    dst_txt = dest.with_suffix(".txt")
    if src_txt.is_file() and not dst_txt.exists():
        try:
            shutil.copy2(src_txt, dst_txt)
        except OSError:
            pass

    after_quality = analyze_voice_sample(dest)
    return {
        "input_path": str(sample_path),
        "output_path": str(dest),
        "before_quality": before_quality,
        "quality": after_quality,
    }
