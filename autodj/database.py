"""SQLite database for persistent track metadata storage."""

import json
import os
import sqlite3
from collections import Counter
from dataclasses import fields
from typing import List, Optional, Tuple

from autodj.harmonic import canonical_key
from autodj.models import TrackMetadata, normalize_bpm_confidence

# Columns whose name differs from the TrackMetadata field
COLUMN_NAMES = {'drops': 'drop_times', 'breakdowns': 'breakdown_times'}
COLUMNS = {f.name: COLUMN_NAMES.get(f.name, f.name) for f in fields(TrackMetadata)}
JSON_FIELDS = ('energy_profile', 'cue_points', 'drops', 'breakdowns')


class Database:
    """Stores the analysis of each file, and which files could not be analyzed."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS tracks (
        id INTEGER PRIMARY KEY,
        path TEXT UNIQUE NOT NULL,
        filename TEXT NOT NULL,
        bpm REAL NOT NULL,
        bpm_confidence REAL,
        key TEXT NOT NULL,
        key_confidence REAL,
        key_mode TEXT,
        energy_profile TEXT,
        danceability REAL,
        drop_times TEXT,
        breakdown_times TEXT,
        intro_end REAL,
        outro_start REAL,
        cue_points TEXT,
        file_mtime REAL,
        file_hash TEXT,
        analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS failures (
        path TEXT PRIMARY KEY,
        file_mtime REAL NOT NULL,
        file_size INTEGER NOT NULL,
        analyzer TEXT NOT NULL,
        error TEXT NOT NULL
    );
    """

    # Added after the first version of the schema
    NEW_COLUMNS = {
        'duration': 'REAL', 'music_start': 'REAL', 'music_end': 'REAL', 'beat_offset': 'REAL',
        'loudness': 'REAL', 'energy': 'REAL', 'analyzer': 'TEXT', 'file_size': 'INTEGER',
    }

    def __init__(self, db_path: str, create: bool = True):
        """
        Open a database.

        Args:
            db_path: Path to SQLite database file
            create: Create a missing database instead of raising FileNotFoundError
        """
        self.db_path = db_path
        if not os.path.exists(db_path):
            if not create:
                raise FileNotFoundError(f"there is no database {db_path}")
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        """Create or upgrade the database schema."""
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= 2:
            return
        self.conn.executescript(self.SCHEMA)
        with self.conn:
            if version < 1:
                # Version 0 stored Essentia's raw 0..5.32 BPM confidence
                rows = self.conn.execute(
                    "SELECT id, bpm_confidence FROM tracks WHERE bpm_confidence IS NOT NULL").fetchall()
                self.conn.executemany(
                    "UPDATE tracks SET bpm_confidence = ? WHERE id = ?",
                    [(normalize_bpm_confidence(row[1]), row[0]) for row in rows])
            existing = {row['name'] for row in self.conn.execute("PRAGMA table_info(tracks)")}
            for name, kind in self.NEW_COLUMNS.items():
                if name not in existing:
                    self.conn.execute(f"ALTER TABLE tracks ADD COLUMN {name} {kind}")
            for index in ('idx_bpm', 'idx_key', 'idx_path'):   # No query used them
                self.conn.execute(f"DROP INDEX IF EXISTS {index}")
            self.conn.execute("PRAGMA user_version = 2")

    def close(self):
        """Close database connection."""
        self.conn.close()

    def insert(self, track: TrackMetadata):
        """Insert a track, or replace the one with the same path."""
        values = {COLUMNS[name]: json.dumps(value) if name in JSON_FIELDS else value
                  for name, value in vars(track).items()}
        values['filename'] = os.path.basename(track.path)
        names = ', '.join(values)
        updates = ', '.join(f"{name} = excluded.{name}" for name in values if name != 'path')
        with self.conn:
            self.conn.execute(
                f"INSERT INTO tracks ({names}) VALUES ({', '.join('?' * len(values))}) "
                f"ON CONFLICT(path) DO UPDATE SET {updates}, analyzed_at = CURRENT_TIMESTAMP",
                list(values.values()))
            self.conn.execute("DELETE FROM failures WHERE path = ?", (track.path,))

    def get_all(self) -> List[dict]:
        """Get all rows, ordered by path."""
        return [dict(row) for row in self.conn.execute("SELECT * FROM tracks ORDER BY path")]

    def load_tracks(self) -> List[TrackMetadata]:
        """Get all tracks, ordered by path."""
        return [
            TrackMetadata(**{name: json.loads(row[column] or '[]') if name in JSON_FIELDS else row[column]
                             for name, column in COLUMNS.items()})
            for row in self.get_all()
        ]

    def find_unchanged(self, path: str, mtime: float, size: int, file_hash: Optional[str] = None) -> Optional[str]:
        """Get the analyzer of a stored track if its file has not changed since.

        Without a hash, the file must have the same size and modification time.
        With the same hash only the size must match; the new time is then stored.
        """
        row = self.conn.execute(
            "SELECT analyzer, file_mtime, file_size, file_hash FROM tracks WHERE path = ?", (path,)).fetchone()
        if row is None or row['file_size'] != size:
            return None
        if row['file_mtime'] != mtime:
            if file_hash is None or row['file_hash'] != file_hash:
                return None
            with self.conn:
                self.conn.execute("UPDATE tracks SET file_mtime = ? WHERE path = ?", (mtime, path))
        return row['analyzer']

    def record_failure(self, path: str, mtime: float, size: int, analyzer: str, error: str):
        """Remember that a file could not be analyzed."""
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO failures VALUES (?, ?, ?, ?, ?)",
                              (path, mtime, size, analyzer, error))

    def find_failure(self, path: str, mtime: float, size: int) -> Optional[Tuple[str, str]]:
        """Get (analyzer, error) of the last attempt at a file, unless it has changed."""
        row = self.conn.execute(
            "SELECT analyzer, error FROM failures WHERE path = ? AND file_mtime = ? AND file_size = ?",
            (path, mtime, size)).fetchone()
        return tuple(row) if row else None

    def delete(self, track_id: int):
        """Delete a track by ID."""
        with self.conn:
            self.conn.execute("DELETE FROM tracks WHERE id = ?", (track_id,))

    def count(self) -> int:
        """Get total number of tracks."""
        return self.conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]

    def get_bpm_range(self) -> Tuple[Optional[float], Optional[float]]:
        """Get the lowest and highest detected BPM, or (None, None)."""
        return tuple(self.conn.execute("SELECT MIN(bpm), MAX(bpm) FROM tracks WHERE bpm > 0").fetchone())

    def get_key_distribution(self) -> dict:
        """Get count of tracks per key, most common first."""
        return dict(Counter(canonical_key(t['key'], t['key_mode']) for t in self.get_all()).most_common())
