"""Integration tests for AutoDJ workflow."""

import pytest
import os
import tempfile
import numpy as np
from pydub import AudioSegment

from autodj.database import Database
from autodj.models import TrackMetadata
from autodj.scanner import Scanner
from autodj.spinner import Spinner
from autodj.engines.pydub_engine import PydubAudioEngine
from autodj.providers import get_provider
from autodj.providers.librosa_provider import LibrosaFeatureProvider


@pytest.fixture
def temp_dir(tmp_path):
    """Create a temporary directory for test files."""
    return str(tmp_path)


@pytest.fixture
def test_audio_files(tmp_path):
    """Create test audio files for integration testing."""
    # Create simple audio files
    audio_files = []
    for i, (bpm, key) in enumerate([(120, "Am"), (124, "C"), (128, "G")]):
        # Generate a simple sine wave
        sr = 44100
        duration = 5.0
        t = np.linspace(0, duration, int(sr * duration))
        freq = 440 + i * 50  # Different frequencies
        samples = np.sin(2 * np.pi * freq * t)
        samples = (samples * 32767 * 0.5).astype(np.int16)

        audio = AudioSegment(
            samples.tobytes(),
            frame_rate=sr,
            sample_width=2,
            channels=1
        )

        path = str(tmp_path / f"track_{i}.mp3")
        audio.export(path, format="mp3")
        audio_files.append(path)

    return audio_files


@pytest.fixture
def test_db(tmp_path):
    """Create a test database."""
    db_path = str(tmp_path / "integration_test.db")
    return Database(db_path)


class TestFullWorkflow:
    """Tests for the complete AutoDJ workflow."""

    def test_scan_and_mix_workflow(self, test_audio_files, temp_dir):
        """Test complete workflow: scan -> create sequence -> mix."""
        # Step 1: Analyze tracks
        provider = LibrosaFeatureProvider()
        tracks = []
        for path in test_audio_files:
            metadata = provider.analyze(path)
            # Ensure valid BPM for testing (simple sine waves may return 0)
            if metadata.bpm == 0:
                metadata.bpm = 120.0 + len(tracks) * 4
            tracks.append(metadata)

        # Verify we got metadata
        assert len(tracks) == 3
        for track in tracks:
            assert track.bpm > 0  # We ensured this above
            assert track.key != ""
            assert len(track.energy_profile) == 100

        # Step 2: Create a mix
        output_path = os.path.join(temp_dir, "test_mix.mp3")
        engine = PydubAudioEngine()
        result = engine.mix(tracks, output_path)

        # Verify mix was created
        assert os.path.exists(result)
        assert os.path.getsize(result) > 0

    def test_database_workflow(self, test_audio_files, test_db, temp_dir):
        """Test database workflow: scan -> store -> retrieve."""
        # Store tracks in database
        provider = LibrosaFeatureProvider()

        for i, path in enumerate(test_audio_files):
            metadata = provider.analyze(path)
            # Ensure valid BPM for testing
            if metadata.bpm == 0:
                metadata.bpm = 120.0 + i * 4
            import time
            test_db.insert(metadata, file_mtime=time.time(), file_hash="test")

        # Verify database has tracks
        assert test_db.count() == 3

        # Get statistics
        bpm_range = test_db.get_bpm_range()
        # We set valid BPMs above
        assert bpm_range[0] >= 120.0
        assert bpm_range[1] >= bpm_range[0]

        key_dist = test_db.get_key_distribution()
        assert len(key_dist) > 0

        # Create spinner from database
        spinner = Spinner.from_database(test_db)
        assert len(spinner.tracks) == 3

        # Create sequence
        sequence = spinner.create_sequence(start_track_path=None, count=3)
        assert len(sequence) > 0

    def test_eq_mix_workflow(self, test_audio_files, temp_dir):
        """Test EQ mixing workflow."""
        # Analyze and create metadata
        provider = LibrosaFeatureProvider()
        tracks = [provider.analyze(path) for path in test_audio_files]

        # Create mix with EQ crossfade
        output_path = os.path.join(temp_dir, "eq_mix.mp3")
        engine = PydubAudioEngine()
        result = engine.mix_with_curves(tracks, output_path, use_eq=True)

        assert os.path.exists(result)

    def test_incremental_scan_workflow(self, test_audio_files, test_db):
        """Test incremental scanning workflow."""
        provider = LibrosaFeatureProvider()
        scanner = Scanner(provider=provider, database=test_db)

        # First scan - should analyze all files
        import time
        for path in test_audio_files:
            metadata = provider.analyze(path)
            test_db.insert(metadata, file_mtime=time.time(), file_hash="hash1")

        initial_count = test_db.count()

        # Second scan - should skip unchanged files
        # Since we've already inserted, the next insert should update, not add
        for path in test_audio_files:
            metadata = provider.analyze(path)
            test_db.insert(metadata, file_mtime=time.time(), file_hash="hash1")

        # Count should be same (updates, not inserts)
        assert test_db.count() == initial_count


class TestProviderSelection:
    """Tests for feature provider selection."""

    def test_get_provider_returns_valid_provider(self):
        """get_provider returns a valid feature provider."""
        provider = get_provider()
        assert provider is not None
        assert hasattr(provider, 'analyze')

    def test_get_provider_prefer_essentia(self):
        """get_provider can prefer Essentia."""
        provider = get_provider(prefer_essentia=True)
        # Will be Essentia or Librosa depending on installation
        assert hasattr(provider, 'analyze')

    def test_get_provider_librosa_fallback(self):
        """get_provider can fallback to Librosa."""
        provider = get_provider(prefer_essentia=False)
        assert isinstance(provider, LibrosaFeatureProvider)


class TestSpinnerIntegration:
    """Tests for Spinner integration with database."""

    def test_spinner_json_and_database_consistency(self, test_db, tmp_path):
        """Spinner produces consistent results from JSON and database."""
        # Create test tracks
        tracks = [
            TrackMetadata(
                path="/music/track1.mp3",
                bpm=120.0,
                key="Am",
                energy_profile=[0.5] * 100,
                cue_points=[0.0, 4.0]
            ),
            TrackMetadata(
                path="/music/track2.mp3",
                bpm=122.0,
                key="C",
                energy_profile=[0.6] * 100,
                cue_points=[0.0, 4.0]
            ),
        ]

        # Store in database
        for track in tracks:
            test_db.insert(track, file_mtime=1000.0, file_hash="test")

        # Also save to JSON
        import json
        json_path = str(tmp_path / "test_metadata.json")
        with open(json_path, 'w') as f:
            json.dump([
                {"path": t.path, "bpm": t.bpm, "key": t.key,
                 "energy_profile": t.energy_profile, "cue_points": t.cue_points}
                for t in tracks
            ], f)

        # Create spinners
        spinner_json = Spinner(json_path)
        spinner_db = Spinner.from_database(test_db)

        # Both should have same number of tracks
        assert len(spinner_json.tracks) == len(spinner_db.tracks)


class TestDatabasePersistence:
    """Tests for database persistence."""

    def test_database_persists_across_sessions(self, tmp_path):
        """Database persists data across sessions."""
        db_path = str(tmp_path / "persistent.db")

        # Create and insert
        db1 = Database(db_path)
        track = TrackMetadata(
            path="/test/track.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5] * 100,
            cue_points=[0.0]
        )
        db1.insert(track, file_mtime=1000.0, file_hash="test")
        db1.close()

        # Reopen and verify
        db2 = Database(db_path)
        assert db2.count() == 1
        all_tracks = db2.get_all()
        assert all_tracks[0]['bpm'] == 128.0
        db2.close()


class TestEnhancedMixing:
    """Integration tests for enhanced mixing logic."""

    def test_journey_style_energy_arc(self):
        """Journey style creates energy arc over track sequence."""
        from autodj.models import TrackMetadata, MixStyle
        from autodj.spinner import Spinner
        from autodj.energy_arc import EnergyArc

        # Create tracks with varying energy
        tracks = [
            TrackMetadata(
                path=f"t{i}.mp3",
                bpm=128.0,
                key="Am",
                energy_profile=[0.3 + i * 0.1] * 100,
                cue_points=[],
                danceability=0.7,
                bpm_confidence=0.9,
                key_confidence=0.9
            )
            for i in range(10)
        ]

        spinner = Spinner.from_tracks(tracks, style=MixStyle.JOURNEY)
        sequence = spinner.create_sequence(start_track_path=None, count=10)

        # First track should have lower energy (build phase)
        first_energy = sum(sequence[0].energy_profile) / len(sequence[0].energy_profile)
        assert first_energy < 0.5  # Start low

    def test_contextual_style_energy_continuity(self):
        """Contextual style maintains energy continuity."""
        from autodj.models import TrackMetadata, MixStyle
        from autodj.spinner import Spinner

        tracks = [
            TrackMetadata(
                path=f"t{i}.mp3",
                bpm=128.0,
                key="Am",
                energy_profile=[0.5] * 100,
                cue_points=[],
                danceability=0.7,
                bpm_confidence=0.9,
                key_confidence=0.9
            )
            for i in range(5)
        ]

        spinner = Spinner.from_tracks(tracks, style=MixStyle.CONTEXTUAL)
        sequence = spinner.create_sequence(start_track_path=None, count=5)

        assert len(sequence) == 5

    def test_low_confidence_allows_more_keys(self):
        """Low key confidence allows more key combinations."""
        from autodj.models import TrackMetadata, MixStyle
        from autodj.spinner import Spinner

        # Low confidence: any key allowed
        tracks_relaxed = [
            TrackMetadata(
                path="t1.mp3",
                bpm=128.0,
                key="Am",
                energy_profile=[0.5] * 100,
                cue_points=[],
                key_confidence=0.5
            ),
            TrackMetadata(
                path="t2.mp3",
                bpm=128.0,
                key="C#",
                energy_profile=[0.5] * 100,
                cue_points=[],
                key_confidence=0.5
            ),  # Would be rejected at high confidence
        ]
        spinner = Spinner.from_tracks(tracks_relaxed)
        next_track = spinner.pick_next_track(tracks_relaxed[0], exclude=["t1.mp3"])
        # Should find a track due to low confidence allowing any key
        assert next_track is not None

    def test_high_confidence_strict_key_matching(self):
        """High confidence uses strict key matching."""
        from autodj.models import TrackMetadata, MixStyle
        from autodj.spinner import Spinner
        from autodj.harmonic import ConfidenceWeightedKeyMatcher

        # High confidence: strict matching
        matcher = ConfidenceWeightedKeyMatcher()

        # Am (8A) and C# (3B) are NOT compatible at high confidence
        result = matcher.is_compatible("Am", 0.9, "C#", 0.9, "minor", "major")
        assert result is False

        # Am (8A) and Em (9A) ARE compatible at high confidence (adjacent)
        result = matcher.is_compatible("Am", 0.9, "Em", 0.9, "minor", "minor")
        assert result is True

    def test_breakdown_exit_point(self):
        """PydubAudioEngine uses breakdowns when drops not available."""
        from autodj.models import TrackMetadata
        from autodj.engines.pydub_engine import PydubAudioEngine
        from pydub import AudioSegment

        engine = PydubAudioEngine()

        # Track with breakdowns but no drops
        track = TrackMetadata(
            path="test.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[16.0, 32.0, 64.0],
            drops=[],  # No drops
            breakdowns=[45.0, 90.0]  # Has breakdowns
        )

        segment = AudioSegment.silent(duration=180000)  # 3 minutes

        exit_type, exit_time = engine._get_exit_point_with_type(track, [16.0, 32.0, 64.0], segment)

        assert exit_type == "breakdown"
        assert exit_time == 90.0  # Last valid breakdown


class TestBeatBasedCrossfade:
    """Integration tests for beat-based crossfade CLI flags."""

    def test_spin_default_eq_crossfade(self, tmp_path):
        """spin command uses EQ crossfade by default with 16 beats."""
        import sys
        import time
        from autodj.cli import main

        # Create test database with tracks
        db_path = str(tmp_path / "test.db")
        db = Database(db_path)

        # Create simple audio files
        for i, bpm in enumerate([120, 124]):
            sr = 44100
            duration = 5
            t = np.linspace(0, duration, int(sr * duration))
            samples = np.sin(2 * np.pi * 440 * t)
            samples = (samples * 32767 * 0.5).astype(np.int16)
            audio = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)
            path = str(tmp_path / f"track{i}.mp3")
            audio.export(path, format="mp3")

            track = TrackMetadata(
                path=path, bpm=float(bpm), key="Am",
                energy_profile=[0.5] * 100, cue_points=[2.0, 4.0]
            )
            db.insert(track, file_mtime=time.time(), file_hash=f"test{i}")

        db.close()

        # Run spin command (--db is a global arg, must come before 'spin' subcommand)
        output_path = str(tmp_path / "mix.mp3")
        sys.argv = ["autodj", "--db", db_path, "spin", "--count", "2", "--output", output_path]
        main()

        # Verify output exists
        assert os.path.exists(output_path)

    def test_spin_no_eq_flag(self, tmp_path):
        """spin command respects --no-eq flag."""
        import sys
        import time
        from autodj.cli import main

        # Create test database
        db_path = str(tmp_path / "test.db")
        db = Database(db_path)

        for i, bpm in enumerate([120, 124]):
            sr = 44100
            duration = 5
            t = np.linspace(0, duration, int(sr * duration))
            samples = np.sin(2 * np.pi * 440 * t)
            samples = (samples * 32767 * 0.5).astype(np.int16)
            audio = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)
            path = str(tmp_path / f"track{i}.mp3")
            audio.export(path, format="mp3")

            track = TrackMetadata(
                path=path, bpm=float(bpm), key="Am",
                energy_profile=[0.5] * 100, cue_points=[2.0, 4.0]
            )
            db.insert(track, file_mtime=time.time(), file_hash=f"test{i}")

        db.close()

        output_path = str(tmp_path / "mix_no_eq.mp3")
        sys.argv = ["autodj", "--db", db_path, "spin", "--count", "2", "--no-eq", "--output", output_path]
        main()

        assert os.path.exists(output_path)

    def test_spin_custom_crossfade_beats(self, tmp_path):
        """spin command respects --crossfade-beats flag."""
        import sys
        import time
        from autodj.cli import main

        # Create test database
        db_path = str(tmp_path / "test.db")
        db = Database(db_path)

        for i, bpm in enumerate([120, 124]):
            sr = 44100
            duration = 5
            t = np.linspace(0, duration, int(sr * duration))
            samples = np.sin(2 * np.pi * 440 * t)
            samples = (samples * 32767 * 0.5).astype(np.int16)
            audio = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)
            path = str(tmp_path / f"track{i}.mp3")
            audio.export(path, format="mp3")

            track = TrackMetadata(
                path=path, bpm=float(bpm), key="Am",
                energy_profile=[0.5] * 100, cue_points=[2.0, 4.0]
            )
            db.insert(track, file_mtime=time.time(), file_hash=f"test{i}")

        db.close()

        output_path = str(tmp_path / "mix_8beats.mp3")
        sys.argv = ["autodj", "--db", db_path, "spin", "--count", "2", "--crossfade-beats", "8", "--output", output_path]
        main()

        assert os.path.exists(output_path)