import pytest
import io
import numpy as np
from unittest.mock import MagicMock, patch, ANY
from autodj.engines.pydub_engine import PydubAudioEngine
from autodj.models import TrackMetadata

@pytest.fixture
def engine():
    return PydubAudioEngine()

def test_mix_basic(engine):
    # Mock track data
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[0.0, 10.0, 20.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[0.0, 10.0, 30.0])
    ]

    # Mock librosa.load
    with patch('librosa.load') as mock_load:
        # Return dummy numpy array and sample rate
        mock_load.return_value = (np.zeros(44100), 44100)
        
        # Mock soundfile.write
        with patch('soundfile.write') as mock_sf_write:
            
            # Mock pydub.AudioSegment.from_file
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg1 = MagicMock()
                mock_seg2 = MagicMock()
                # Simulate segments of length 30s and 40s
                mock_seg1.__len__.return_value = 30000
                mock_seg2.__len__.return_value = 40000
                
                # Mock normalization and append
                mock_seg1.normalize.return_value = mock_seg1
                mock_seg2.normalize.return_value = mock_seg2
                
                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined
                
                # Mock slicing - returning self for simplicity
                mock_seg1.__getitem__.return_value = mock_seg1
                
                mock_from_file.side_effect = [mock_seg1, mock_seg2]
                
                output_path = engine.mix(tracks)
                
                assert output_path == "mix.mp3"
                # Verify export was called
                mock_combined.export.assert_called_once_with("mix.mp3", format="mp3")
                # Verify append was called for the second track with correct crossfade
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=5000)
                # Verify it sliced at exit point (20s) + crossfade (5s) = 25s
                mock_seg1.__getitem__.assert_called_with(slice(None, 25000, None))

def test_mix_tempo_matching(engine):
    # Mock track data with different BPMs
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=128.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load') as mock_load:
        mock_load.return_value = (np.zeros(44100), 44100)
        
        with patch('librosa.effects.time_stretch') as mock_stretch:
            mock_stretch.return_value = np.zeros(44100)
            
            with patch('soundfile.write'):
                with patch('pydub.AudioSegment.from_file') as mock_from_file:
                    mock_seg1 = MagicMock()
                    mock_seg2 = MagicMock()
                    mock_seg1.__len__.return_value = 30000
                    mock_seg2.__len__.return_value = 40000
                    mock_seg1.normalize.return_value = mock_seg1
                    mock_seg2.normalize.return_value = mock_seg2
                    mock_seg1.__getitem__.return_value = mock_seg1
                    mock_from_file.side_effect = [mock_seg1, mock_seg2]
                    
                    engine.mix(tracks)
                    
                    # Verify time_stretch was called for track 2
                    # rate = target_bpm / track.bpm = 120 / 128
                    mock_stretch.assert_called_once_with(ANY, rate=120.0/128.0)

def test_mix_no_tracks(engine):
    with pytest.raises(ValueError, match="No tracks provided for mixing."):
        engine.mix([])
