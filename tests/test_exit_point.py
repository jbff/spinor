import pytest
from autodj.models import TrackMetadata
from autodj.engines.pydub_engine import PydubAudioEngine
from pydub import AudioSegment

class TestExitPoint:
    def test_exit_point_uses_drops_first(self):
        """Exit point prefers drops over breakdowns."""
        engine = PydubAudioEngine()

        track = TrackMetadata(
            path="test.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[16.0, 32.0, 64.0],
            drops=[30.0, 60.0],
            breakdowns=[45.0, 90.0]
        )

        # Mock segment (duration check)
        segment = AudioSegment.silent(duration=180000)  # 3 minutes

        exit_type, exit_time = engine._get_exit_point_with_type(track, [16.0, 32.0, 64.0], segment)

        assert exit_type == "drop"
        assert exit_time < 150.0  # At least 30s before end

    def test_exit_point_uses_breakdowns_when_no_drops(self):
        """Exit point uses breakdowns when no drops available."""
        engine = PydubAudioEngine()

        track = TrackMetadata(
            path="test.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[16.0, 32.0, 64.0],
            drops=[],
            breakdowns=[45.0, 90.0]
        )

        segment = AudioSegment.silent(duration=180000)

        exit_type, exit_time = engine._get_exit_point_with_type(track, [16.0, 32.0, 64.0], segment)

        assert exit_type == "breakdown"

    def test_exit_point_uses_cue_points_when_no_drops_or_breakdowns(self):
        """Exit point uses last cue point as fallback."""
        engine = PydubAudioEngine()

        track = TrackMetadata(
            path="test.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[16.0, 32.0, 64.0],
            drops=[],
            breakdowns=[]
        )

        segment = AudioSegment.silent(duration=180000)

        exit_type, exit_time = engine._get_exit_point_with_type(track, [16.0, 32.0, 64.0], segment)

        assert exit_type == "cue"
        assert exit_time == 64.0

    def test_exit_point_returns_end_when_nothing_else(self):
        """Exit point returns fallback (70%) when no drops/breakdowns/cue_points."""
        engine = PydubAudioEngine()

        track = TrackMetadata(
            path="test.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[],
            drops=[],
            breakdowns=[]
        )

        segment = AudioSegment.silent(duration=180000)  # 3 minutes

        exit_type, exit_time = engine._get_exit_point_with_type(track, [], segment)

        # Should return fallback at 70% of track (126s for 180s track)
        assert exit_type == "fallback"
        assert exit_time == pytest.approx(126.0, rel=0.01)  # 70% of 180s

    def test_drop_too_close_to_end_ignored(self):
        """Drops too close to end (<30s) are ignored."""
        engine = PydubAudioEngine()

        track = TrackMetadata(
            path="test.mp3",
            bpm=128.0,
            key="Am",
            energy_profile=[0.5],
            cue_points=[60.0, 90.0],  # Cue points past minimum play time
            drops=[170.0],  # Only 10s before end, should be ignored
            breakdowns=[]
        )

        segment = AudioSegment.silent(duration=180000)

        exit_type, exit_time = engine._get_exit_point_with_type(track, [60.0, 90.0], segment)

        # Drop at 170s is in outro (>150s), should fall back to last cue point
        assert exit_type == "cue"
        assert exit_time == 90.0