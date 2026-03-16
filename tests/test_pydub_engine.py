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

                output_path = engine.mix(tracks, output_path="custom.mp3")

                assert output_path == "custom.mp3"
                # Verify export was called
                mock_combined.export.assert_called_once_with("custom.mp3", format="mp3")
                # Verify append was called for the second track with correct crossfade
                # Default is 16 beats at 120 BPM = 8000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=8000)
                # Exit point is fallback at 70% of 30s = 21s, plus 8s crossfade = 29s
                mock_seg1.__getitem__.assert_called_with(slice(None, 29000, None))

def test_mix_stereo(engine):
    # Mock track data
    tracks = [
        TrackMetadata(path="stereo.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load') as mock_load:
        # Return dummy 2-channel numpy array (channels, samples)
        mock_load.return_value = (np.zeros((2, 44100)), 44100)
        
        with patch('soundfile.write') as mock_sf_write:
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg = MagicMock()
                mock_seg.__len__.return_value = 10000
                mock_seg.normalize.return_value = mock_seg
                mock_from_file.return_value = mock_seg
                
                engine.mix(tracks)
                
                # Verify mono=False
                mock_load.assert_called_once_with("stereo.mp3", sr=None, mono=False)
                
                # Verify transposition: (2, 44100) -> (44100, 2)
                args, kwargs = mock_sf_write.call_args
                assert args[1].shape == (44100, 2)

def test_mix_short_track_crossfade(engine):
    # Mock track data: track 1 ends at 10s, but we want crossfade to start at 9s.
    # Track 2 is only 1s long.
    tracks = [
        TrackMetadata(path="t1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[9.0]),
        TrackMetadata(path="t2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[])
    ]

    with patch('librosa.load') as mock_load:
        mock_load.return_value = (np.zeros(44100), 44100)
        
        with patch('soundfile.write'):
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg1 = MagicMock()
                mock_seg2 = MagicMock()
                mock_seg1.__len__.return_value = 10000 # 10s
                mock_seg2.__len__.return_value = 1000 # 1s
                
                mock_seg1.normalize.return_value = mock_seg1
                mock_seg2.normalize.return_value = mock_seg2
                
                # Mock combined_mix behavior
                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined
                mock_seg1.__getitem__.return_value = mock_seg1
                
                mock_from_file.side_effect = [mock_seg1, mock_seg2]
                
                engine.mix(tracks)
                
                # exit_point_in_mix_ms = 9000
                # available_after_exit = 10000 - 9000 = 1000
                # actual_crossfade = min(5000, 1000, 1000) = 1000
                
                # Verify it sliced at 9000 + 1000 = 10000
                mock_seg1.__getitem__.assert_called_with(slice(None, 10000, None))
                # Verify append with 1s crossfade
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=1000)

def test_mix_output_path(engine):
    tracks = [TrackMetadata(path="t1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[])]
    with patch('librosa.load', return_value=(np.zeros(100), 44100)):
        with patch('soundfile.write'):
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg = MagicMock()
                mock_seg.__len__.return_value = 1000
                mock_seg.normalize.return_value = mock_seg
                mock_from_file.return_value = mock_seg
                
                custom_path = "custom_mix.mp3"
                output = engine.mix(tracks, output_path=custom_path)
                
                assert output == custom_path
                mock_seg.export.assert_called_once_with(custom_path, format="mp3")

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

def test_mix_beat_based_crossfade(engine):
    """mix() uses beat-based crossfade calculation."""
    # 16 beats at 120 BPM = 16 * 60000 / 120 = 8000ms
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load', return_value=(np.zeros(44100), 44100)):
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

                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined

                engine.mix(tracks, crossfade_beats=16)

                # 16 beats at 120 BPM = 8000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=8000)

def test_mix_custom_beat_count(engine):
    """mix() respects custom crossfade_beats parameter."""
    # 8 beats at 120 BPM = 8 * 60000 / 120 = 4000ms
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load', return_value=(np.zeros(44100), 44100)):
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

                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined

                engine.mix(tracks, crossfade_beats=8)

                # 8 beats at 120 BPM = 4000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=4000)

def test_mix_zero_beats_fallback(engine):
    """mix() falls back to default 16 beats when crossfade_beats <= 0."""
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load', return_value=(np.zeros(44100), 44100)):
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

                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined

                engine.mix(tracks, crossfade_beats=0)

                # Falls back to 16 beats at 120 BPM = 8000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=8000)
