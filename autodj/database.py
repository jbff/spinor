# autodj/database.py
"""SQLite database for persistent track metadata storage."""

import sqlite3
import os
import json
from typing import Optional, List
from dataclasses import asdict

from autodj.models import TrackMetadata


class Database:
    """
    SQLite database for storing track metadata.

    Supports:
    - Incremental scanning (only analyze new/modified files)
    - Querying by BPM, key, etc.
    - Persistent storage across sessions
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS tracks (
        id INTEGER PRIMARY KEY,
        path TEXT UNIQUE NOT NULL,
        filename TEXT NOT NULL,

        -- Musical features
        bpm REAL NOT NULL,
        bpm_confidence REAL,
        key TEXT NOT NULL,
        key_confidence REAL,
        key_mode TEXT,

        -- Energy & Structure
        energy_profile TEXT,
        danceability REAL,

        -- Mix points
        drop_times TEXT,
        breakdown_times TEXT,
        intro_end REAL,
        outro_start REAL,
        cue_points TEXT,

        -- File tracking
        file_mtime REAL,
        file_hash TEXT,
        analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE INDEX IF NOT EXISTS idx_bpm ON tracks(bpm);
    CREATE INDEX IF NOT EXISTS idx_key ON tracks(key);
    CREATE INDEX IF NOT EXISTS idx_path ON tracks(path);
    """

    def __init__(self, db_path: str):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        # Create parent directory if needed
        parent_dir = os.path.dirname(db_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        """Create database schema."""
        self.conn.executescript(self.SCHEMA)
        self.conn.commit()

    def close(self):
        """Close database connection."""
        self.conn.close()

    def insert(self, track: TrackMetadata, file_mtime: float = None, file_hash: str = None):
        """
        Insert or update a track. Uses path as unique key.

        Args:
            track: TrackMetadata to insert
            file_mtime: File modification time (for incremental scanning)
            file_hash: File hash (for change detection)
        """
        cursor = self.conn.cursor()

        # Convert lists to JSON strings
        energy_json = json.dumps(track.energy_profile) if track.energy_profile else "[]"
        cue_json = json.dumps(track.cue_points) if track.cue_points else "[]"
        drops_json = json.dumps(track.drops) if track.drops else "[]"
        breakdowns_json = json.dumps(track.breakdowns) if track.breakdowns else "[]"

        cursor.execute("""
            INSERT INTO tracks (path, filename, bpm, bpm_confidence, key, key_confidence,
                               key_mode, energy_profile, danceability, drop_times,
                               breakdown_times, intro_end, outro_start, cue_points,
                               file_mtime, file_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                bpm = excluded.bpm,
                bpm_confidence = excluded.bpm_confidence,
                key = excluded.key,
                key_confidence = excluded.key_confidence,
                key_mode = excluded.key_mode,
                energy_profile = excluded.energy_profile,
                danceability = excluded.danceability,
                drop_times = excluded.drop_times,
                breakdown_times = excluded.breakdown_times,
                intro_end = excluded.intro_end,
                outro_start = excluded.outro_start,
                cue_points = excluded.cue_points,
                file_mtime = excluded.file_mtime,
                file_hash = excluded.file_hash,
                analyzed_at = CURRENT_TIMESTAMP
        """, (
            track.path,
            os.path.basename(track.path),
            track.bpm,
            getattr(track, 'bpm_confidence', None),
            track.key,
            getattr(track, 'key_confidence', None),
            getattr(track, 'key_mode', None),
            energy_json,
            getattr(track, 'danceability', None),
            drops_json,
            breakdowns_json,
            getattr(track, 'intro_end', None),
            getattr(track, 'outro_start', None),
            cue_json,
            file_mtime,
            file_hash
        ))
        self.conn.commit()

    def get_all(self) -> List[dict]:
        """Get all tracks from database."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tracks ORDER BY path")
        return [dict(row) for row in cursor.fetchall()]

    def get_by_key(self, key: str) -> List[dict]:
        """Get tracks by musical key."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tracks WHERE key = ?", (key,))
        return [dict(row) for row in cursor.fetchall()]

    def needs_analysis(self, path: str, mtime: float, file_hash: str) -> bool:
        """
        Check if file needs re-analysis.

        Uses file_hash as the primary change detector since mtime can be
        unreliable across filesystems and during rapid operations.

        Args:
            path: File path
            mtime: File modification time
            file_hash: Quick hash of file contents

        Returns:
            True if file needs analysis (new or modified)
        """
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT file_hash FROM tracks WHERE path = ?",
            (path,)
        )
        row = cursor.fetchone()
        if row is None:
            return True
        # Hash is the authoritative check - mtime is just a quick filter
        return row["file_hash"] != file_hash

    def delete(self, track_id: int):
        """Delete a track by ID."""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
        self.conn.commit()

    def get_by_path(self, path: str) -> Optional[dict]:
        """Get a track by its file path."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT * FROM tracks WHERE path = ?", (path,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def count(self) -> int:
        """Get total number of tracks."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM tracks")
        return cursor.fetchone()[0]

    def get_bpm_range(self) -> tuple:
        """Get min and max BPM in database."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT MIN(bpm), MAX(bpm) FROM tracks")
        row = cursor.fetchone()
        return (row[0], row[1]) if row else (None, None)

    def get_key_distribution(self) -> dict:
        """Get count of tracks per key."""
        cursor = self.conn.cursor()
        cursor.execute("SELECT key, COUNT(*) as count FROM tracks GROUP BY key ORDER BY count DESC")
        return {row[0]: row[1] for row in cursor.fetchall()}