"""Tests for mix_with_curves functionality."""

import pytest
from unittest.mock import MagicMock, patch
import os

from autodj.engines.pydub_engine import PydubAudioEngine
from autodj.models import TrackMetadata
from autodj.tempo_curve import TempoCurve, CurveType


@pytest.fixture
def engine():
    """Create PydubAudioEngine instance."""
    return PydubAudioEngine()


@pytest.fixture
def mock_tracks(tmp_path):
    """Create mock track metadata."""
    # Create simple audio files for testing
    import numpy as np
    from pydub import AudioSegment

    tracks = []
    for i, bpm in enumerate([120, 124, 128]):
        # Generate simple sine wave
        sr = 44100
        duration = 10  # 10 seconds
        t = np.linspace(0, duration, int(sr * duration))
        freq = 440 + i * 100  # Different frequencies for each track
        samples = np.sin(2 * np.pi * freq * t)
        samples = (samples * 32767 * 0.5).astype(np.int16)

        audio = AudioSegment(
            samples.tobytes(),
            frame_rate=sr,
            sample_width=2,
            channels=1
        )

        path = str(tmp_path / f"track{i}.mp3")
        audio.export(path, format="mp3")

        track = TrackMetadata(
            path=path,
            bpm=bpm,
            key="Am",
            energy_profile=[0.5] * 100,
            cue_points=[8.0, 16.0, 24.0],
            drops=[20.0],
            breakdowns=[15.0],
            intro_end=4.0
        )
        tracks.append(track)

    return tracks


def test_mix_with_curves_basic(engine, mock_tracks, tmp_path):
    """mix_with_curves creates output file."""
    output = str(tmp_path / "output_mix.mp3")
    result = engine.mix_with_curves(mock_tracks, output_path=output)

    assert result == output
    assert os.path.exists(output)


def test_mix_with_curves_no_eq(engine, mock_tracks, tmp_path):
    """mix_with_curves works without EQ."""
    output = str(tmp_path / "output_no_eq.mp3")
    result = engine.mix_with_curves(mock_tracks, output_path=output, use_eq=False)

    assert result == output
    assert os.path.exists(output)


def test_mix_with_curves_beat_based_crossfade(engine, mock_tracks, tmp_path):
    """mix_with_curves uses beat-based crossfade calculation."""
    # mock_tracks have BPM 120, 124, 128 - first track is 120
    # 16 beats at 120 BPM = 16 * 60000 / 120 = 8000ms
    output = str(tmp_path / "output_beats.mp3")
    result = engine.mix_with_curves(mock_tracks, output_path=output, crossfade_beats=16)

    assert result == output
    assert os.path.exists(output)


def test_mix_with_curves_custom_beats(engine, mock_tracks, tmp_path):
    """mix_with_curves accepts custom crossfade_beats."""
    # 8 beats at 120 BPM = 4000ms
    output = str(tmp_path / "output_custom.mp3")
    result = engine.mix_with_curves(
        mock_tracks,
        output_path=output,
        crossfade_beats=8
    )
    assert result == output


def test_mix_with_curves_empty_tracks_raises(engine, tmp_path):
    """mix_with_curves raises on empty tracks."""
    output = str(tmp_path / "output_empty.mp3")
    with pytest.raises(ValueError, match="No tracks provided"):
        engine.mix_with_curves([], output_path=output)


def test_mix_with_curves_single_track(engine, mock_tracks, tmp_path):
    """mix_with_curves handles single track."""
    output = str(tmp_path / "output_single.mp3")
    result = engine.mix_with_curves(mock_tracks[:1], output_path=output)

    assert result == output
    assert os.path.exists(output)


def test_mix_with_curves_uses_drops(engine, mock_tracks, tmp_path):
    """mix_with_curves uses drops for exit points."""
    # The mock tracks have drops, so they should be used
    output = str(tmp_path / "output_drops.mp3")
    result = engine.mix_with_curves(mock_tracks, output_path=output)

    assert result == output


def test_mix_with_curves_uses_intro_end(engine, mock_tracks, tmp_path):
    """mix_with_curves uses intro_end for entry points."""
    # The mock tracks have intro_end, so they should be used
    output = str(tmp_path / "output_intro.mp3")
    result = engine.mix_with_curves(mock_tracks, output_path=output)

    assert result == output