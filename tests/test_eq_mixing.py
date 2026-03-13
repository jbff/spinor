"""Tests for EQ mixing functionality."""

import pytest
from pydub import AudioSegment
from unittest.mock import MagicMock, patch

from autodj.engines.pydub_engine import PydubAudioEngine
from autodj.models import TrackMetadata


@pytest.fixture
def engine():
    """Create PydubAudioEngine instance."""
    return PydubAudioEngine()


@pytest.fixture
def short_audio():
    """Create a short audio segment for testing."""
    # Create a 1-second sine wave audio
    import numpy as np
    from pydub import AudioSegment

    # Generate a simple tone
    sample_rate = 44100
    duration = 1.0
    frequency = 440

    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    samples = np.sin(2 * np.pi * frequency * t)

    # Add some harmonics for more realistic audio
    samples += 0.5 * np.sin(2 * np.pi * 2 * frequency * t)
    samples += 0.25 * np.sin(2 * np.pi * 4 * frequency * t)

    # Normalize
    samples = samples / np.max(np.abs(samples)) * 0.9

    # Convert to 16-bit integers
    samples = (samples * 32767).astype(np.int16)

    # Create AudioSegment
    audio = AudioSegment(
        samples.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1
    )
    return audio


def test_apply_low_cut_returns_audiosegment(engine, short_audio):
    """apply_low_cut returns an AudioSegment."""
    result = engine.apply_low_cut(short_audio, cutoff_hz=100.0)
    assert isinstance(result, AudioSegment)


def test_apply_high_cut_returns_audiosegment(engine, short_audio):
    """apply_high_cut returns an AudioSegment."""
    result = engine.apply_high_cut(short_audio, cutoff_hz=8000.0)
    assert isinstance(result, AudioSegment)


def test_apply_low_cut_preserves_duration(engine, short_audio):
    """apply_low_cut preserves audio duration."""
    result = engine.apply_low_cut(short_audio, cutoff_hz=100.0)
    # Allow some tolerance for processing
    assert abs(len(result) - len(short_audio)) < 50


def test_apply_high_cut_preserves_duration(engine, short_audio):
    """apply_high_cut preserves audio duration."""
    result = engine.apply_high_cut(short_audio, cutoff_hz=8000.0)
    assert abs(len(result) - len(short_audio)) < 50


def test_eq_crossfade_returns_audiosegment(engine, short_audio):
    """eq_crossfade returns an AudioSegment."""
    result = engine.eq_crossfade(short_audio, short_audio, duration_ms=500)
    assert isinstance(result, AudioSegment)


def test_eq_crossfade_duration(engine, short_audio):
    """eq_crossfade creates output with expected duration."""
    # Two 1-second audio files with 500ms crossfade
    result = engine.eq_crossfade(short_audio, short_audio, duration_ms=500)

    # Result should be approximately 2 * 1000ms - 500ms = 1500ms
    # (track1 main + crossfade section + track2 remaining)
    # Note: EQ crossfade may add extra padding for filter effects
    expected_duration = len(short_audio) + len(short_audio) - 500
    # Allow more tolerance for EQ processing overhead
    assert abs(len(result) - expected_duration) < 200


def test_eq_crossfade_handles_short_duration(engine, short_audio):
    """eq_crossfade handles duration longer than track."""
    # Request crossfade longer than track
    result = engine.eq_crossfade(short_audio, short_audio, duration_ms=5000)
    assert isinstance(result, AudioSegment)


def test_apply_low_cut_different_cutoffs(engine, short_audio):
    """apply_low_cut works with different cutoff frequencies."""
    result_100 = engine.apply_low_cut(short_audio, cutoff_hz=100.0)
    result_200 = engine.apply_low_cut(short_audio, cutoff_hz=200.0)

    # Both should return AudioSegments
    assert isinstance(result_100, AudioSegment)
    assert isinstance(result_200, AudioSegment)

    # Different cutoffs should produce different results
    # (though hard to verify without spectral analysis)
    assert len(result_100) == len(result_200)


def test_apply_high_cut_different_cutoffs(engine, short_audio):
    """apply_high_cut works with different cutoff frequencies."""
    result_4k = engine.apply_high_cut(short_audio, cutoff_hz=4000.0)
    result_8k = engine.apply_high_cut(short_audio, cutoff_hz=8000.0)

    assert isinstance(result_4k, AudioSegment)
    assert isinstance(result_8k, AudioSegment)
    assert len(result_4k) == len(result_8k)


def test_eq_crossfade_bass_cutoff_variations(engine, short_audio):
    """eq_crossfade works with different bass cutoffs."""
    result_80 = engine.eq_crossfade(short_audio, short_audio, duration_ms=500, bass_cutoff=80.0)
    result_120 = engine.eq_crossfade(short_audio, short_audio, duration_ms=500, bass_cutoff=120.0)

    assert isinstance(result_80, AudioSegment)
    assert isinstance(result_120, AudioSegment)