import pytest
from autodj.models import TrackMetadata, MixStyle
from autodj.spinner import Spinner, get_avg_energy
from autodj.energy_arc import EnergyArc


class TestSpinnerEnhanced:
    def test_pick_first_track_journey(self):
        """Journey style picks lowest energy track first."""
        tracks = [
            TrackMetadata(path="t1.mp3", bpm=128.0, key="Am", energy_profile=[0.8, 0.9], cue_points=[],
                          danceability=0.7, bpm_confidence=0.9, key_confidence=0.9),
            TrackMetadata(path="t2.mp3", bpm=128.0, key="C", energy_profile=[0.3, 0.4], cue_points=[],
                          danceability=0.5, bpm_confidence=0.8, key_confidence=0.8),
            TrackMetadata(path="t3.mp3", bpm=128.0, key="Dm", energy_profile=[0.5, 0.6], cue_points=[],
                          danceability=0.6, bpm_confidence=0.85, key_confidence=0.85),
        ]
        spinner = Spinner.from_tracks(tracks, style=MixStyle.JOURNEY)
        first = spinner.pick_first_track()
        assert first.path == "t2.mp3"  # Lowest energy

    def test_pick_first_track_contextual(self):
        """Contextual style picks medium energy track."""
        tracks = [
            TrackMetadata(path="t1.mp3", bpm=128.0, key="Am", energy_profile=[0.2, 0.3], cue_points=[]),
            TrackMetadata(path="t2.mp3", bpm=128.0, key="C", energy_profile=[0.5, 0.5], cue_points=[]),
            TrackMetadata(path="t3.mp3", bpm=128.0, key="Dm", energy_profile=[0.9, 0.9], cue_points=[]),
        ]
        spinner = Spinner.from_tracks(tracks, style=MixStyle.CONTEXTUAL)
        first = spinner.pick_first_track()
        assert first.path == "t2.mp3"  # Medium energy (~0.5)

    def test_score_danceability(self):
        """Danceability scoring prefers similar values."""
        spinner = Spinner.from_tracks([])

        current = TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                               danceability=0.7)

        # Same danceability
        same = TrackMetadata(path="b.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                            danceability=0.7)
        assert spinner._score_danceability(current, same) == pytest.approx(1.0)

        # Different danceability - score decreases with difference
        diff = TrackMetadata(path="c.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                            danceability=0.4)
        score = spinner._score_danceability(current, diff)
        # With MAX_DANCEABILITY_DIFF=3.0, diff=0.3 gives score = 1.0 - 0.3/3.0 = 0.9
        assert 0.0 <= score < 1.0
        # Very different danceability should give lower score
        very_diff = TrackMetadata(path="d.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                                  danceability=0.0)
        very_score = spinner._score_danceability(current, very_diff)
        assert very_score < score  # More difference = lower score

    def test_bpm_tolerance_low_confidence(self):
        """BPM tolerance widens when confidence is low."""
        spinner = Spinner.from_tracks([])

        # High confidence: ±5%
        high_conf = TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                                  bpm_confidence=0.9)
        assert spinner._get_bpm_tolerance(high_conf) == pytest.approx(0.05)

        # Low confidence: ±8%
        low_conf = TrackMetadata(path="b.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                                 bpm_confidence=0.5)
        assert spinner._get_bpm_tolerance(low_conf) == pytest.approx(0.08)

    def test_create_sequence_with_fallback(self):
        """create_sequence handles empty candidates with fallback."""
        # Create tracks where first track won't find matches initially
        tracks = [
            TrackMetadata(path="t1.mp3", bpm=128.0, key="Am", energy_profile=[0.5], cue_points=[],
                         bpm_confidence=0.9, key_confidence=0.9),
            TrackMetadata(path="t2.mp3", bpm=140.0, key="C#", energy_profile=[0.5], cue_points=[],
                         bpm_confidence=0.9, key_confidence=0.9),  # Different BPM range, incompatible key
            TrackMetadata(path="t3.mp3", bpm=128.0, key="Dm", energy_profile=[0.5], cue_points=[],
                         bpm_confidence=0.9, key_confidence=0.9),  # Compatible with Am
        ]
        spinner = Spinner.from_tracks(tracks, style=MixStyle.CONTEXTUAL)
        sequence = spinner.create_sequence(start_track_path=None, count=3)

        # Should still get at least 2 tracks via fallback
        assert len(sequence) >= 2

    def test_from_tracks_classmethod(self):
        """from_tracks creates Spinner from track list."""
        tracks = [
            TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[0.5], cue_points=[]),
            TrackMetadata(path="b.mp3", bpm=128.0, key="C", energy_profile=[0.6], cue_points=[]),
        ]
        spinner = Spinner.from_tracks(tracks)
        assert len(spinner.tracks) == 2
        assert spinner.style == MixStyle.JOURNEY  # Default

    def test_get_avg_energy_helper(self):
        """get_avg_energy returns average of energy profile."""
        track = TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[0.5, 0.7], cue_points=[])
        assert get_avg_energy(track) == pytest.approx(0.6)

        # Empty profile returns default
        empty = TrackMetadata(path="b.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[])
        assert get_avg_energy(empty) == 0.5

    def test_energy_scoring_with_style(self):
        """Energy scoring uses EnergyArc for contextual style."""
        spinner = Spinner.from_tracks([], style=MixStyle.CONTEXTUAL)

        current = TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[0.5], cue_points=[])
        # Candidate with ideal +0.05 energy diff
        ideal = TrackMetadata(path="b.mp3", bpm=128.0, key="C", energy_profile=[0.55], cue_points=[])
        # Candidate with energy drop
        drop = TrackMetadata(path="c.mp3", bpm=128.0, key="Dm", energy_profile=[0.4], cue_points=[])

        ideal_score = spinner._score_energy(current, ideal)
        drop_score = spinner._score_energy(current, drop)

        # Ideal should score higher than drop
        assert ideal_score > drop_score

    def test_confidence_weighted_key_matching(self):
        """Key matching uses ConfidenceWeightedKeyMatcher."""
        spinner = Spinner.from_tracks([])

        # High confidence: strict match
        high_conf1 = TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                                   key_confidence=0.9)
        high_conf2 = TrackMetadata(path="b.mp3", bpm=128.0, key="C", energy_profile=[], cue_points=[],
                                   key_confidence=0.9)
        # Am (8A) and C (8B) should be compatible
        assert spinner._filter_by_key(high_conf1, [high_conf2])

        # Low confidence: relaxed match
        low_conf1 = TrackMetadata(path="a.mp3", bpm=128.0, key="Am", energy_profile=[], cue_points=[],
                                  key_confidence=0.5)
        incompatible = TrackMetadata(path="b.mp3", bpm=128.0, key="C#", energy_profile=[], cue_points=[],
                                      key_confidence=0.5)  # 3B - not compatible with 8A strictly
        # Low confidence should be more permissive
        assert spinner._filter_by_key(low_conf1, [incompatible])

    def test_pick_relaxed_bpm_fallback(self):
        """_pick_relaxed_bpm finds tracks with wider BPM range."""
        tracks = [
            TrackMetadata(path="t1.mp3", bpm=128.0, key="Am", energy_profile=[0.5], cue_points=[],
                         bpm_confidence=0.9, key_confidence=0.9),
            TrackMetadata(path="t2.mp3", bpm=150.0, key="C", energy_profile=[0.5], cue_points=[],
                         bpm_confidence=0.9, key_confidence=0.9),  # Outside normal ±5%
        ]
        spinner = Spinner.from_tracks(tracks)

        current = tracks[0]
        excluded = [current.path]

        result = spinner._pick_relaxed_bpm(current, excluded)
        assert result is not None
        assert result.path == "t2.mp3"