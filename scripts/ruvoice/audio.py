"""Audio post-processing and sanity-checking helpers."""

import re

import numpy as np

MIN_PEAK_AMPLITUDE = 1e-3
MAX_SILENCE_RATIO = 0.92
SILENCE_SAMPLE_THRESHOLD = 0.002


def apply_smooth_fades(
    chunk: np.ndarray,
    sr: int,
    in_ms: float = 25.0,
    out_ms: float = 35.0,
) -> np.ndarray:
    """Apply raised cosine (Hann) fade-in and fade-out to eliminate boundary clicks."""
    if len(chunk) == 0:
        return chunk
    chunk = chunk.copy()
    in_len = min(len(chunk) // 2, int((in_ms / 1000.0) * sr))
    out_len = min(len(chunk) // 2, int((out_ms / 1000.0) * sr))

    if in_len > 0:
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, in_len)))
        chunk[:in_len] *= fade_in

    if out_len > 0:
        fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, out_len)))
        chunk[-out_len:] *= fade_out

    return chunk


def trim_edge_silence(
    audio: np.ndarray,
    sr: int,
    lead_ms: float = 60.0,
    tail_ms: float = 150.0,
) -> np.ndarray:
    """Trim leading and trailing low-energy silence while preserving a natural edge pad."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or sr <= 0:
        return arr

    peak = float(np.max(np.abs(arr)))
    if peak < MIN_PEAK_AMPLITUDE:
        return arr

    win = max(1, int(round(0.02 * sr)))
    n_frames = (len(arr) + win - 1) // win
    padded = np.pad(arr, (0, n_frames * win - len(arr)))
    frame_peaks = np.max(np.abs(padded.reshape(n_frames, win)), axis=1)

    eff_threshold = min(peak * 0.5, max(SILENCE_SAMPLE_THRESHOLD * 2.5, peak * 0.015))
    active = np.flatnonzero(frame_peaks >= eff_threshold)
    if len(active) == 0:
        return arr

    lead_samples = max(0, int(round((lead_ms / 1000.0) * sr)))
    tail_samples = max(0, int(round((tail_ms / 1000.0) * sr)))
    start = max(0, int(active[0]) * win - lead_samples)
    end = min(len(arr), (int(active[-1]) + 1) * win + tail_samples)
    return arr[start:end]


def check_segment_audio(audio: np.ndarray, sr: int, text: str) -> tuple[bool, str | None]:
    """Validate synthesized segment audio for degenerate clicks, clipping silence, or truncation.

    Expected Russian speech rate is ~12-16 chars/sec (using 14 chars/sec baseline).
    Returns (is_ok, fail_reason_or_none).
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or sr <= 0:
        return False, "Пустой аудиосегмент"

    dur_sec = len(arr) / float(sr)
    peak = float(np.max(np.abs(arr)))
    if peak < MIN_PEAK_AMPLITUDE:
        return False, f"Тишина вместо речи (peak={peak:.5f})"

    silence_ratio = float(np.mean(np.abs(arr) < SILENCE_SAMPLE_THRESHOLD))
    if silence_ratio > MAX_SILENCE_RATIO:
        return False, f"Почти сплошная тишина ({silence_ratio * 100:.0f}%)"

    spoken_chars = len(re.sub(r"[^a-zA-Zа-яА-ЯёЁ0-9]", "", text))
    expected_sec = max(0.3, spoken_chars / 14.0)
    min_dur = max(0.3, expected_sec * 0.35) if spoken_chars >= 8 else max(0.15, expected_sec * 0.35)

    if dur_sec < min_dur:
        return (
            False,
            f"Дегенеративный короткий синтез ({dur_sec:.2f}с при ожидаемых >= {min_dur:.2f}с)",
        )

    return True, None


def _k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770-4 K-weighting pre-filter using scipy bilinear transform."""
    from scipy.signal import bilinear, lfilter

    # Stage 1: high-shelf (+4 dB above ~1.5 kHz)
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = [
        (Vh + Vb * K / Q + K * K) / a0,
        2.0 * (K * K - Vh) / a0,
        (Vh - Vb * K / Q + K * K) / a0,
    ]
    a1 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    y = lfilter(b1, a1, audio)

    # Stage 2: high-pass (RLB)
    f0_hp = 38.13547087602444
    Q_hp = 0.5003270373238773
    K_hp = np.tan(np.pi * f0_hp / sr)
    a0_hp = 1.0 + K_hp / Q_hp + K_hp * K_hp
    b2 = [1.0 / a0_hp, -2.0 / a0_hp, 1.0 / a0_hp]
    a2 = [1.0, 2.0 * (K_hp * K_hp - 1.0) / a0_hp, (1.0 - K_hp / Q_hp + K_hp * K_hp) / a0_hp]
    _ = bilinear  # keep standard scipy import tidy
    return lfilter(b2, a2, y)


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Measure integrated loudness (LUFS) per ITU-R BS.1770-4."""
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if len(arr) == 0 or sr <= 0:
        return -70.0
    weighted = _k_weight(arr, sr)
    block_len = max(1, int(round(0.4 * sr)))
    step = max(1, int(round(0.1 * sr)))
    if len(weighted) < block_len:
        ms = float(np.mean(weighted ** 2))
        return -0.691 + 10.0 * np.log10(max(ms, 1e-12))

    powers = [
        float(np.mean(weighted[i : i + block_len] ** 2))
        for i in range(0, len(weighted) - block_len + 1, step)
    ]
    lufs_blocks = [-0.691 + 10.0 * np.log10(max(p, 1e-12)) for p in powers]
    ungated = [p for p, l in zip(powers, lufs_blocks) if l > -70.0]
    if not ungated:
        return -70.0
    rel_thresh = -0.691 + 10.0 * np.log10(max(float(np.mean(ungated)), 1e-12)) - 10.0
    gated = [p for p, l in zip(powers, lufs_blocks) if l > -70.0 and l > rel_thresh]
    if not gated:
        return -70.0
    return -0.691 + 10.0 * np.log10(max(float(np.mean(gated)), 1e-12))


def analyze_voice_sample(path) -> dict:
    """Analyze a reference voice sample for duration, clipping, loudness, noise floor, and silence."""
    import soundfile as sf

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return {
            "status": "bad",
            "duration_sec": 0.0,
            "peak_db": -90.0,
            "rms_db": -90.0,
            "snr_db": 0.0,
            "issues": ["Не удалось прочитать аудиофайл"],
            "advice": "Проверьте формат файла (.wav или .mp3).",
        }

    if sr <= 0 or len(audio) == 0:
        return {
            "status": "bad",
            "duration_sec": 0.0,
            "peak_db": -90.0,
            "rms_db": -90.0,
            "snr_db": 0.0,
            "issues": ["Пустой аудиофайл"],
            "advice": "Выберите файл с записью речи от 5 секунд.",
        }

    mono = audio.mean(axis=1)
    duration_sec = round(len(mono) / float(sr), 2)
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak_db = round(20.0 * float(np.log10(max(peak, 1e-9))), 1)
    rms_db = round(20.0 * float(np.log10(max(rms, 1e-9))), 1)

    frame_len = max(1, int(round(0.025 * sr)))
    n_frames = len(mono) // frame_len
    if n_frames >= 4:
        frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-9))
        noise_floor_db = float(np.percentile(frame_db, 10))
        speech_db = float(np.percentile(frame_db, 90))
        snr_db = round(max(0.0, speech_db - noise_floor_db), 1)
        silence_ratio = float(np.mean(frame_db < -50.0))
    else:
        speech_db = rms_db
        snr_db = 0.0
        silence_ratio = 1.0 if rms_db < -50.0 else 0.0

    issues: list[str] = []
    advice_parts: list[str] = []
    status = "ok"

    if duration_sec < 3.0:
        status = "bad"
        issues.append(f"Слишком короткий ({duration_sec:.1f} с)")
        advice_parts.append("Желательно 5–15 с чистой речи.")
    if peak_db > -0.3:
        if status != "bad":
            status = "warn"
        issues.append("Есть клиппинг")
        advice_parts.append("Уменьшите уровень записи или нормализуйте файл.")
    if rms_db < -34.0:
        if status != "bad":
            status = "warn"
        issues.append("Слишком тихо")
        advice_parts.append("Говорите ближе к микрофону или поднимите громкость.")
    if speech_db > -45.0 and snr_db < 15.0:
        if status != "bad":
            status = "warn"
        issues.append(f"Фоновый шум (SNR {snr_db:.0f} дБ)")
        advice_parts.append("Запишите сэмпл в более тихом помещении.")
    if silence_ratio > 0.65:
        if status != "bad":
            status = "warn"
        issues.append("Много тишины")
        advice_parts.append("Обрежьте длинные паузы в начале или конце.")

    return {
        "status": status,
        "duration_sec": duration_sec,
        "peak_db": peak_db,
        "rms_db": rms_db,
        "snr_db": snr_db,
        "issues": issues,
        "advice": " ".join(advice_parts) if advice_parts else "Хорошее качество для клонирования.",
    }
