import pytest
import os
import json
from unittest.mock import MagicMock
from autodj.scanner import Scanner
from autodj.models import TrackMetadata

@pytest.fixture
def test_env(tmp_path):
    test_dir = tmp_path / "test_music"
    test_dir.mkdir()
    
    subdir = test_dir / "subdir"
    subdir.mkdir()
    
    audio_files = [
        test_dir / "track1.mp3",
        test_dir / "track2.wav",
        subdir / "track3.flac",
    ]
    non_audio = test_dir / "not_audio.txt"
    
    for f in audio_files + [non_audio]:
        f.write_text("dummy content")
        
    return test_dir, audio_files

@pytest.fixture
def mock_provider():
    provider = MagicMock()
    provider.analyze.side_effect = lambda path: TrackMetadata(
        path=str(path), bpm=120.0, key="C", energy_profile=[0.1]*100, cue_points=[0.0, 1.0]
    )
    return provider

def test_find_audio_files(test_env, mock_provider):
    test_dir, expected_audio_files = test_env
    scanner = Scanner(provider=mock_provider)
    
    found_files = scanner.find_audio_files(str(test_dir))
    
    assert len(found_files) == 3
    # Use str() for comparison since found_files are absolute paths as strings
    expected_paths = sorted([str(f) for f in expected_audio_files])
    assert sorted(found_files) == expected_paths

def test_scan_directory(test_env, mock_provider, tmp_path):
    test_dir, _ = test_env
    output_file = tmp_path / "test_metadata.json"
    scanner = Scanner(provider=mock_provider)
    
    scanner.scan_directory(str(test_dir), str(output_file))
    
    assert output_file.exists()
    with open(output_file, 'r') as f:
        data = json.load(f)
    
    assert len(data) == 3
    assert data[0]['bpm'] == 120.0
    assert data[0]['key'] == "C"
    assert "path" in data[0]
    assert "energy_profile" in data[0]
    assert "cue_points" in data[0]
