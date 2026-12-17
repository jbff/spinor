"""Tests for CLI database commands."""

import pytest
import os
import tempfile
from unittest.mock import patch, MagicMock

from autodj.cli import cmd_db, _cmd_db_stats, _cmd_db_list, _cmd_db_search, _cmd_db_prune
from autodj.database import Database
from autodj.models import TrackMetadata


@pytest.fixture
def test_db(tmp_path):
    """Create a test database with sample tracks."""
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)

    # Add some sample tracks
    tracks = [
        TrackMetadata(path="/music/track1.mp3", bpm=120.0, key="Am", energy_profile=[0.5]*100, cue_points=[0.0]),
        TrackMetadata(path="/music/track2.mp3", bpm=128.0, key="C", energy_profile=[0.6]*100, cue_points=[0.0]),
        TrackMetadata(path="/music/track3.mp3", bpm=126.0, key="G", energy_profile=[0.4]*100, cue_points=[0.0]),
    ]

    for track in tracks:
        db.insert(track)

    yield db
    db.close()


class TestDbStats:
    """Tests for db stats command."""

    def test_stats_shows_count(self, test_db, capsys):
        """Stats command shows track count."""
        _cmd_db_stats(test_db)
        captured = capsys.readouterr()
        assert "Total tracks: 3" in captured.out

    def test_stats_shows_bpm_range(self, test_db, capsys):
        """Stats command shows BPM range."""
        _cmd_db_stats(test_db)
        captured = capsys.readouterr()
        assert "BPM Range:" in captured.out
        assert "120" in captured.out
        assert "128" in captured.out

    def test_stats_shows_key_distribution(self, test_db, capsys):
        """Stats command shows key distribution."""
        _cmd_db_stats(test_db)
        captured = capsys.readouterr()
        assert "Key Distribution:" in captured.out


class TestDbList:
    """Tests for db list command."""

    def test_list_all_tracks(self, test_db, capsys):
        """List command shows all tracks."""
        args = MagicMock(key=None, bpm_min=None, bpm_max=None, limit=20)
        _cmd_db_list(test_db, args)
        captured = capsys.readouterr()
        assert "Found 3 tracks" in captured.out

    def test_list_filter_by_key(self, test_db, capsys):
        """List command filters by key."""
        args = MagicMock(key="Am", bpm_min=None, bpm_max=None, limit=20)
        _cmd_db_list(test_db, args)
        captured = capsys.readouterr()
        assert "Found 1 tracks" in captured.out

    def test_list_filter_by_bpm_range(self, test_db, capsys):
        """List command filters by BPM range."""
        args = MagicMock(key=None, bpm_min=125.0, bpm_max=127.0, limit=20)
        _cmd_db_list(test_db, args)
        captured = capsys.readouterr()
        assert "Found 1 tracks" in captured.out  # Only track3 at 126 BPM

    def test_list_limit(self, test_db, capsys):
        """List command respects limit."""
        args = MagicMock(key=None, bpm_min=None, bpm_max=None, limit=2)
        _cmd_db_list(test_db, args)
        captured = capsys.readouterr()
        assert "Found 3 tracks" in captured.out
        assert "and 1 more" in captured.out


class TestDbSearch:
    """Tests for db search command."""

    def test_search_by_name(self, test_db, capsys):
        """Search command finds tracks by name."""
        args = MagicMock(query="track1", limit=20)
        _cmd_db_search(test_db, args)
        captured = capsys.readouterr()
        assert "Found 1 matching tracks" in captured.out
        assert "track1" in captured.out

    def test_search_no_results(self, test_db, capsys):
        """Search command handles no results."""
        args = MagicMock(query="nonexistent", limit=20)
        _cmd_db_search(test_db, args)
        captured = capsys.readouterr()
        assert "Found 0 matching tracks" in captured.out


class TestDbPrune:
    """Tests for db prune command."""

    def test_prune_dry_run(self, test_db, capsys, tmp_path):
        """Prune dry run shows what would be removed."""
        # All tracks have non-existent paths
        args = MagicMock(dry_run=True, force=False)
        _cmd_db_prune(test_db, args)
        captured = capsys.readouterr()
        assert "Would remove" in captured.out
        assert "Dry run: would remove 3 tracks" in captured.out

    def test_prune_removes_missing(self, test_db, capsys):
        """Prune removes tracks with missing files."""
        # Since paths don't exist, prune should remove them
        args = MagicMock(dry_run=False, force=True)
        _cmd_db_prune(test_db, args)
        captured = capsys.readouterr()
        assert "Removed 3 tracks" in captured.out

        # Database should now be empty
        assert test_db.count() == 0


class TestSpinnerFromDatabase:
    """Tests for Spinner.from_database."""

    def test_from_database_loads_tracks(self, test_db):
        """from_database creates Spinner with tracks from database."""
        from autodj.spinner import Spinner

        spinner = Spinner.from_database(test_db)
        assert len(spinner.tracks) == 3

    def test_from_database_creates_sequence(self, test_db):
        """from_database Spinner can create sequences."""
        from autodj.spinner import Spinner

        spinner = Spinner.from_database(test_db)
        sequence = spinner.create_sequence(start_track_path=None, count=2)
        assert len(sequence) == 2