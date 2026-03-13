# tests/test_database.py
import pytest
import tempfile
import os
import json
from autodj.database import Database
from autodj.models import TrackMetadata


def test_database_initialization():
    """Database creates file and tables on init."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)

        assert os.path.exists(db_path)
        db.close()


def test_database_insert_track():
    """Database can insert a track."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)

        track = TrackMetadata(
            path="/music/track.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5, 0.6],
            cue_points=[0.0, 16.0]
        )

        db.insert(track)
        tracks = db.get_all()
        assert len(tracks) == 1
        assert tracks[0]["path"] == "/music/track.mp3"
        db.close()


def test_database_update_track():
    """Database can update an existing track."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)

        track = TrackMetadata(
            path="/music/track.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[0.0]
        )
        db.insert(track)

        # Update with same path (upsert behavior)
        track2 = TrackMetadata(
            path="/music/track.mp3",
            bpm=130.0,
            key="Am",
            energy_profile=[0.7],
            cue_points=[0.0]
        )
        db.insert(track2)  # Should update, not duplicate

        tracks = db.get_all()
        assert len(tracks) == 1
        assert tracks[0]["bpm"] == 130.0
        db.close()


def test_database_get_by_key():
    """Database can filter tracks by key."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)

        track1 = TrackMetadata(path="/a.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[])
        track2 = TrackMetadata(path="/b.mp3", bpm=126.0, key="C", energy_profile=[], cue_points=[])
        db.insert(track1)
        db.insert(track2)

        am_tracks = db.get_by_key("Am")
        assert len(am_tracks) == 1
        assert am_tracks[0]["key"] == "Am"
        db.close()


def test_database_needs_analysis():
    """Database tracks which files need re-analysis."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = Database(db_path)

        track = TrackMetadata(
            path="/music/track.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[],
            cue_points=[]
        )
        db.insert(track, file_mtime=1000.0, file_hash="abc123")

        # Same hash = should NOT need re-scan (mtime doesn't matter)
        needs_scan = db.needs_analysis("/music/track.mp3", 1001.0, "abc123")
        assert needs_scan is False

        # Different hash = needs scan
        needs_scan = db.needs_analysis("/music/track.mp3", 1000.0, "different_hash")
        assert needs_scan is True

        # New file = needs scan
        needs_scan = db.needs_analysis("/music/new.mp3", 1000.0, "abc123")
        assert needs_scan is True

        db.close()