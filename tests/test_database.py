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


def track(path="/music/a.mp3", **kw):
    return TrackMetadata(path=path, bpm=kw.pop("bpm", 128.0), key="Am", energy_profile=[0.5], cue_points=[], **kw)


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "t.db"))
    yield database
    database.close()


def test_every_field_survives_storage(db):
    original = TrackMetadata(
        path="/a.mp3", bpm=128.1, key="A", energy_profile=[0.1, 0.2], cue_points=[1.0], bpm_confidence=0.9,
        key_confidence=0.0, key_mode="minor", danceability=1.2, drops=[60.0], breakdowns=[45.0], intro_end=15.0,
        outro_start=200.0, duration=240.0, music_start=0.2, music_end=238.0, beat_offset=0.31, loudness=-8.4,
        energy=11.5, analyzer="essentia-2", file_mtime=5.0, file_size=99, file_hash="h")
    db.insert(original)
    assert db.load_tracks() == [original]


def test_unchanged_file_is_recognized_without_its_hash(db):
    db.insert(track(analyzer="x-1", file_mtime=5.0, file_size=10, file_hash="h"))
    assert db.find_unchanged("/music/a.mp3", 5.0, 10) == "x-1"
    assert db.find_unchanged("/music/a.mp3", 6.0, 10) is None
    assert db.find_unchanged("/music/a.mp3", 5.0, 11) is None
    assert db.find_unchanged("/music/b.mp3", 5.0, 10) is None


def test_touched_file_is_recognized_by_its_hash(db):
    db.insert(track(analyzer="x-1", file_mtime=5.0, file_size=10, file_hash="h"))
    assert db.find_unchanged("/music/a.mp3", 6.0, 10, "other") is None
    assert db.find_unchanged("/music/a.mp3", 6.0, 10, "h") == "x-1"
    assert db.find_unchanged("/music/a.mp3", 6.0, 10) == "x-1"   # The new time is remembered


def test_failures_are_remembered_until_the_file_is_analyzed(db):
    db.record_failure("/bad.mp3", 5.0, 10, "x-1", "broken")
    assert db.find_failure("/bad.mp3", 5.0, 10) == ("x-1", "broken")
    assert db.find_failure("/bad.mp3", 6.0, 10) is None
    db.insert(track("/bad.mp3"))
    assert db.find_failure("/bad.mp3", 5.0, 10) is None


def test_databases_of_earlier_versions_are_upgraded(tmp_path):
    import sqlite3
    path = str(tmp_path / "old.db")
    raw = sqlite3.connect(path)
    raw.executescript("""
        CREATE TABLE tracks (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, filename TEXT NOT NULL,
            bpm REAL NOT NULL, bpm_confidence REAL, key TEXT NOT NULL, key_confidence REAL, key_mode TEXT,
            energy_profile TEXT, danceability REAL, drop_times TEXT, breakdown_times TEXT, intro_end REAL,
            outro_start REAL, cue_points TEXT, file_mtime REAL, file_hash TEXT,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE INDEX idx_bpm ON tracks(bpm);
        INSERT INTO tracks (path, filename, bpm, bpm_confidence, key, energy_profile)
            VALUES ('/a', 'a', 120, 3.5, 'C', '[0.5]');""")
    raw.commit()
    raw.close()
    for _ in range(2):
        db = Database(path)
        [old] = db.load_tracks()
        assert old.bpm_confidence == pytest.approx(0.9)
        assert old.analyzer is None and old.loudness is None
        db.close()


def test_opening_a_missing_database_is_an_error_unless_it_may_be_created(tmp_path):
    path = tmp_path / "folder" / "typo.db"
    with pytest.raises(FileNotFoundError):
        Database(str(path), create=False)
    assert not path.parent.exists()


def test_bpm_range_ignores_tracks_without_tempo(db):
    assert db.get_bpm_range() == (None, None)
    for i, bpm in enumerate((0.0, 120.0, 130.0)):
        db.insert(track(f"/{i}", bpm=bpm))
    assert db.get_bpm_range() == (120.0, 130.0)
