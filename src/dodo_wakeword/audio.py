"""Audio loading, canonicalization, and safe augmentation helpers."""
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa


def load_audio(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != sample_rate:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=sample_rate)
    return np.asarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)


def normalize_peak(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    maximum = float(np.max(np.abs(x))) if x.size else 0.0
    return x if maximum < 1e-8 else np.asarray(x * (peak / maximum), dtype=np.float32)


def validate_audio(audio: np.ndarray, sample_rate: int = 16000, min_seconds: float = 0.12,
                   max_seconds: float = 8.0) -> None:
    if audio.ndim != 1:
        raise ValueError("Audio must be mono")
    seconds = len(audio) / sample_rate
    if not min_seconds <= seconds <= max_seconds:
        raise ValueError(f"Audio duration {seconds:.3f}s outside [{min_seconds}, {max_seconds}]s")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains non-finite samples")


def save_audio(path: str | Path, audio: np.ndarray, sample_rate: int = 16000) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")


def augment(audio: np.ndarray, rng: np.random.Generator, noise: np.ndarray | None = None,
            sample_rate: int = 16000, target_samples: int = 32000) -> np.ndarray:
    """Pad/crop, time shift, gain, optional noise mix, and optional short synthetic reverb."""
    x = np.asarray(audio, dtype=np.float32).copy()
    if len(x) > target_samples:
        start = int(rng.integers(0, len(x) - target_samples + 1))
        x = x[start:start + target_samples]
    else:
        x = np.pad(x, (0, target_samples - len(x)))
    shift = int(rng.integers(-sample_rate // 4, sample_rate // 4 + 1))
    x = np.roll(x, shift)
    x *= float(rng.uniform(0.35, 1.0))
    if noise is not None and noise.size:
        n = np.resize(noise, target_samples).astype(np.float32)
        n *= float(rng.uniform(0.005, 0.08)) / max(float(np.sqrt(np.mean(n * n))), 1e-5)
        x += n
    if rng.random() < 0.25:
        taps = np.zeros(int(sample_rate * 0.12), dtype=np.float32)
        taps[0] = 1.0
        for delay in (int(.025 * sample_rate), int(.047 * sample_rate), int(.083 * sample_rate)):
            taps[delay] = rng.uniform(.04, .13)
        x = np.convolve(x, taps, mode="full")[:target_samples]
    return np.asarray(np.clip(x, -1.0, 1.0), dtype=np.float32)
