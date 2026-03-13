"""Tests for Scanner with database integration."""

import pytest
import os
import json
import tempfile
from unittest.mock import MagicMock, patch

from autodj.scanner import Scanner
from autodj.models import TrackMetadata
from autodj.database import Database


@pytest.fixture
def test_env(tmp_path):
    """Create test environment with audio files."""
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
    """Create mock feature provider."""
    provider = MagicMock()
    provider.analyze.side_effect = lambda path: TrackMetadata(
        path=str(path),
        bpm=120.0,
        key="C",
        energy_profile=[0.1] * 100,
        cue_points=[0.0, 1.0]
    )
    return provider


@pytest.fixture
def test_db(tmp_path):
    """Create test database."""
    db_path = tmp_path / "test.db"
    db = Database(str(db_path))
    yield db
    db.close()


def test_find_audio_files(test_env, mock_provider):
    """Scanner finds all audio files recursively."""
    test_dir, expected_audio_files = test_env
    scanner = Scanner(provider=mock_provider)

    found_files = scanner.find_audio_files(str(test_dir))

    assert len(found_files) == 3
    expected_paths = sorted([str(f) for f in expected_audio_files])
    assert sorted(found_files) == expected_paths


def test_scan_directory_json_output(test_env, mock_provider, tmp_path):
    """Scanner can output to JSON file (backward compatibility)."""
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


def test_scan_with_database(test_env, mock_provider, test_db):
    """Scanner stores results in database."""
    test_dir, _ = test_env
    scanner = Scanner(provider=mock_provider, database=test_db)

    results = scanner.scan_directory(str(test_dir))

    assert len(results) == 3
    assert test_db.count() == 3


def test_incremental_scan(test_env, mock_provider, test_db):
    """Scanner skips unchanged files on subsequent scans."""
    test_dir, _ = test_env
    scanner = Scanner(provider=mock_provider, database=test_db)

    # First scan - all files analyzed
    results1 = scanner.scan_directory(str(test_dir))
    assert len(results1) == 3
    assert mock_provider.analyze.call_count == 3

    # Verify files are in database
    assert test_db.count() == 3

    # Reset mock for second scan
    mock_provider.analyze.reset_mock()

    # Second scan - files unchanged, should skip
    # Need to ensure mtime matches what we stored
    # Force mtime to match by using stored values from DB
    results2 = scanner.scan_directory(str(test_dir))

    # No new files should be analyzed (they're all in DB with matching hash)
    assert mock_provider.analyze.call_count == 0  # No calls to analyze


def test_force_reanalyze(test_env, mock_provider, test_db):
    """Force reanalyze processes all files regardless of cache."""
    test_dir, _ = test_env
    scanner = Scanner(provider=mock_provider, database=test_db)

    # First scan
    results1 = scanner.scan_directory(str(test_dir))
    assert len(results1) == 3

    # Reset mock
    mock_provider.analyze.reset_mock()

    # Second scan with force
    results2 = scanner.scan_directory(str(test_dir), force_reanalyze=True)
    assert len(results2) == 3
    assert mock_provider.analyze.call_count == 3


def test_file_hash_detection(test_env, mock_provider, test_db):
    """Scanner detects modified files via hash change."""
    test_dir, audio_files = test_env
    scanner = Scanner(provider=mock_provider, database=test_db)

    # Initial scan
    scanner.scan_directory(str(test_dir))

    # Modify a file - this changes the hash
    import time
    time.sleep(0.1)  # Ensure mtime is different
    audio_files[0].write_text("modified content for different hash")

    # Reset mock
    mock_provider.analyze.reset_mock()

    # Scan again - modified file should be re-analyzed
    results = scanner.scan_directory(str(test_dir))
    assert len(results) == 1  # Only one file modified


def test_get_all_tracks_with_database(test_env, mock_provider, test_db):
    """get_all_tracks returns database contents."""
    test_dir, _ = test_env
    scanner = Scanner(provider=mock_provider, database=test_db)

    scanner.scan_directory(str(test_dir))

    tracks = scanner.get_all_tracks()
    assert len(tracks) == 3


def test_get_all_tracks_without_database_raises():
    """get_all_tracks raises error without database."""
    scanner = Scanner(provider=MagicMock())

    with pytest.raises(RuntimeError, match="No database configured"):
        scanner.get_all_tracks()


def test_get_file_hash(test_env, mock_provider):
    """_get_file_hash computes consistent hash."""
    test_dir, audio_files = test_env
    scanner = Scanner(provider=mock_provider)

    hash1 = scanner._get_file_hash(str(audio_files[0]))
    hash2 = scanner._get_file_hash(str(audio_files[0]))

    assert hash1 == hash2
    assert len(hash1) == 32  # MD5 hex length


def test_file_mtime_tracking(test_env, mock_provider):
    """Scanner tracks file modification times."""
    test_dir, audio_files = test_env
    scanner = Scanner(provider=mock_provider)

    mtime = scanner._get_file_mtime(str(audio_files[0]))
    assert isinstance(mtime, float)
    assert mtime > 0