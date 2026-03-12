import pytest
from unittest.mock import MagicMock, patch
import numpy as np
from autodj.providers.librosa_provider import LibrosaFeatureProvider

@pytest.fixture
def provider():
    return LibrosaFeatureProvider()

def test_analyze(provider):
    # Setup mocks with stereo audio (2 channels, 100 samples)
    mock_y = np.zeros((2, 100))
    mock_sr = 22050
    mock_tempo = 120.0
    mock_beat_frames = np.array([0, 10, 20])
    
    # Major Key Mock: Root C (idx 0), Major 3rd E (idx 4)
    mock_chroma = np.zeros((12, 10))
    mock_chroma[0, :] = 1.0  # Dominant C
    mock_chroma[4, :] = 0.5  # Major third
    
    mock_rms = np.array([[0.1, 0.2, 0.1]])
    mock_beat_times = np.array([0.0, 0.5, 1.0])

    with patch('librosa.load', return_value=(mock_y, mock_sr)) as mock_load:
        with patch('librosa.beat.beat_track', return_value=(mock_tempo, mock_beat_frames)) as mock_beat:
            with patch('librosa.feature.chroma_stft', return_value=mock_chroma):
                with patch('librosa.feature.rms', return_value=mock_rms):
                    with patch('librosa.frames_to_time', return_value=mock_beat_times):
                        metadata = provider.analyze("dummy.mp3")

                        assert metadata.path == "dummy.mp3"
                        assert metadata.bpm == 120.0
                        assert metadata.key == "C"
                        assert len(metadata.energy_profile) == 100
                        assert metadata.cue_points == [0.0]
                        
                        # Verify mono=False was passed to librosa.load
                        mock_load.assert_called_once_with("dummy.mp3", mono=False)
                        # Verify y passed to beat_track is 1D (mono)
                        args, kwargs = mock_beat.call_args
                        assert kwargs['y'].ndim == 1

def test_analyze_minor(provider):
    # Setup mocks
    mock_y = np.zeros(100)
    mock_sr = 22050
    mock_tempo = 120.0
    mock_beat_frames = np.array([0, 10, 20])
    
    # Minor Key Mock: Root C (idx 0), Minor 3rd Eb/D# (idx 3)
    mock_chroma = np.zeros((12, 10))
    mock_chroma[0, :] = 1.0  # Dominant C
    mock_chroma[3, :] = 0.5  # Minor third
    
    mock_rms = np.array([[0.1, 0.2, 0.1]])
    mock_beat_times = np.array([0.0, 0.5, 1.0])

    with patch('librosa.load', return_value=(mock_y, mock_sr)):
        with patch('librosa.beat.beat_track', return_value=(mock_tempo, mock_beat_frames)):
            with patch('librosa.feature.chroma_stft', return_value=mock_chroma):
                with patch('librosa.feature.rms', return_value=mock_rms):
                    with patch('librosa.frames_to_time', return_value=mock_beat_times):
                        metadata = provider.analyze("dummy.mp3")

                        assert metadata.key == "Cm"
