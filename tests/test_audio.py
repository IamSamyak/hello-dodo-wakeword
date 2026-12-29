from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dodo_wakeword.audio import augment, normalize_peak, validate_audio

def test_normalization_and_validation():
    audio = normalize_peak(np.array([0.0, 0.2, -0.4], dtype=np.float32))
    assert np.max(np.abs(audio)) == pytest.approx(.95)
    validate_audio(np.zeros(16000, dtype=np.float32))

def test_invalid_duration_rejected():
    with pytest.raises(ValueError):
        validate_audio(np.zeros(100, dtype=np.float32))

def test_augmentation_has_fixed_shape_and_is_seeded():
    audio = np.ones(8000, dtype=np.float32) * .1
    a = augment(audio, np.random.default_rng(7), target_samples=32000)
    b = augment(audio, np.random.default_rng(7), target_samples=32000)
    assert a.shape == (32000,)
    assert np.array_equal(a, b)
