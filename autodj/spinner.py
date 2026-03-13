import json
import random
from typing import List, Dict, Optional, TYPE_CHECKING
from autodj.models import TrackMetadata, MixStyle
from autodj.harmonic import ConfidenceWeightedKeyMatcher
from autodj.energy_arc import EnergyArc

if TYPE_CHECKING:
    from autodj.database import Database


# Maximum danceability difference for scoring
MAX_DANCEABILITY_DIFF = 3.0


def get_avg_energy(track: TrackMetadata) -> float:
    """Get average energy from energy profile.

    Args:
        track: Track to get energy from

    Returns:
        Average energy (0.0-1.0), defaults to 0.5 for empty profiles
    """
    if track.energy_profile and len(track.energy_profile) > 0:
        return sum(track.energy_profile) / len(track.energy_profile)
    return 0.5  # Default medium energy

class Spinner:
    # Mapping from Librosa pitch classes to Camelot Wheel
    # pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

    # Redefine more robustly to avoid confusion
    CAMELOT_MAPPING = {
        "C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B", "F": "7B",
        "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B", "B": "1B",
        "Cm": "5A", "C#m": "12A", "Dm": "7A", "D#m": "2A", "Em": "9A", "Fm": "4A",
        "F#m": "11A", "Gm": "6A", "G#m": "1A", "Am": "8A", "A#m": "3A", "Bm": "10A",
        # Enharmonic equivalents
        "Db": "3B", "Eb": "5B", "Gb": "2B", "Ab": "4B", "Bb": "6B",
        "Dbm": "12A", "Ebm": "2A", "Gbm": "11A", "Abm": "1A", "Bbm": "3A"
    }

    def __init__(self, metadata_path: str, style: MixStyle = MixStyle.JOURNEY):
        self.tracks = self._load_metadata(metadata_path)
        self.style = style
        self.key_matcher = ConfidenceWeightedKeyMatcher()

    @classmethod
    def from_database(cls, db: 'Database', style: MixStyle = MixStyle.JOURNEY) -> 'Spinner':
        """Create a Spinner from a Database instance."""
        instance = cls.__new__(cls)
        instance.tracks = instance._load_from_database(db)
        instance.style = style
        instance.key_matcher = ConfidenceWeightedKeyMatcher()
        return instance

    @classmethod
    def from_tracks(cls, tracks: List[TrackMetadata], style: MixStyle = MixStyle.JOURNEY) -> 'Spinner':
        """Create a Spinner from a list of tracks.

        Args:
            tracks: List of TrackMetadata objects
            style: Mix style (default: JOURNEY)

        Returns:
            Spinner instance
        """
        instance = cls.__new__(cls)
        instance.tracks = tracks
        instance.style = style
        instance.key_matcher = ConfidenceWeightedKeyMatcher()
        return instance

    def _load_metadata(self, path: str) -> List[TrackMetadata]:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return [TrackMetadata(**d) for d in data]

    def _load_from_database(self, db: 'Database') -> List[TrackMetadata]:
        """Load tracks from database."""
        tracks_data = db.get_all()
        result = []
        for row in tracks_data:
            # Parse JSON fields
            energy_profile = json.loads(row.get('energy_profile', '[]'))
            cue_points = json.loads(row.get('cue_points', '[]'))
            drops = json.loads(row.get('drop_times', '[]'))
            breakdowns = json.loads(row.get('breakdown_times', '[]'))

            track = TrackMetadata(
                path=row['path'],
                bpm=row['bpm'],
                key=row['key'],
                energy_profile=energy_profile,
                cue_points=cue_points,
                bpm_confidence=row.get('bpm_confidence'),
                key_confidence=row.get('key_confidence'),
                key_mode=row.get('key_mode'),
                danceability=row.get('danceability'),
                drops=drops,
                breakdowns=breakdowns,
                intro_end=row.get('intro_end'),
                outro_start=row.get('outro_start'),
                file_mtime=row.get('file_mtime'),
                file_hash=row.get('file_hash')
            )
            result.append(track)
        return result

    def _get_camelot_key(self, key: str) -> str:
        return self.CAMELOT_MAPPING.get(key, "8B") # Default to 8B if unknown

    def _is_harmonic_match(self, key1: str, key2: str) -> bool:
        """
        Check if two Camelot keys are harmonically compatible.
        Compatible if same number and different letter, or same letter and +/- 1 number.
        """
        num1 = int(key1[:-1])
        letter1 = key1[-1]
        num2 = int(key2[:-1])
        letter2 = key2[-1]

        # Same key
        if key1 == key2:
            return True

        # Same number, different letter (e.g., 8A and 8B)
        if num1 == num2 and letter1 != letter2:
            return True

        # Same letter, adjacent number
        if letter1 == letter2:
            diff = abs(num1 - num2)
            if diff == 1 or diff == 11: # 11 is for 12 to 1 wrap around
                return True

        return False

    def pick_first_track(self) -> Optional[TrackMetadata]:
        """Select the first track based on mix style.

        For JOURNEY style: picks track with lowest energy.
        For CONTEXTUAL style: picks track with energy closest to 0.5.

        Returns:
            First track to start the sequence, or None if no tracks
        """
        if not self.tracks:
            return None

        if self.style == MixStyle.JOURNEY:
            # Pick lowest energy track for journey
            return min(self.tracks, key=get_avg_energy)
        else:  # CONTEXTUAL
            # Pick track with energy closest to 0.5 (medium energy)
            return min(self.tracks, key=lambda t: abs(get_avg_energy(t) - 0.5))

    def _get_bpm_tolerance(self, track: TrackMetadata) -> float:
        """Get BPM tolerance based on confidence.

        If confidence not provided (None): use default ±5%
        High confidence (>=0.9): ±5%
        Medium confidence (0.7-0.9): ±6%
        Low confidence (<0.7): ±8%

        Args:
            track: Track to get tolerance for

        Returns:
            Tolerance as decimal (0.05, 0.06, or 0.08)
        """
        if track.bpm_confidence is None:
            return 0.05  # Default strict tolerance when no confidence info

        if track.bpm_confidence >= 0.9:
            return 0.05
        elif track.bpm_confidence >= 0.7:
            return 0.06
        return 0.08

    def _filter_by_key(self, current: TrackMetadata, candidates: List[TrackMetadata]) -> List[TrackMetadata]:
        """Filter candidates by key compatibility using ConfidenceWeightedKeyMatcher.

        Args:
            current: Current track
            candidates: Candidate tracks

        Returns:
            List of key-compatible candidates
        """
        current_conf = current.key_confidence or 0.7
        return [
            t for t in candidates
            if self.key_matcher.is_compatible(
                current.key, current_conf,
                t.key, t.key_confidence or 0.7,
                current.key_mode, t.key_mode
            )
        ]

    def _score_danceability(self, current: TrackMetadata, candidate: TrackMetadata) -> float:
        """Score danceability compatibility.

        Prefers tracks with similar danceability.
        Score is 1.0 for exact match, decreases with difference.

        Args:
            current: Current track
            candidate: Candidate track

        Returns:
            Score from 0.0 to 1.0
        """
        # Use 0.5 as default if None, but allow 0.0 as valid value
        current_dance = current.danceability if current.danceability is not None else 0.5
        candidate_dance = candidate.danceability if candidate.danceability is not None else 0.5

        diff = abs(current_dance - candidate_dance)
        # Linear decrease from 1.0 (same) to 0.0 (max diff)
        return max(0.0, 1.0 - diff / MAX_DANCEABILITY_DIFF)

    def _score_energy(self, current: TrackMetadata, candidate: TrackMetadata,
                      position: float = 0.5, use_journey_target: bool = False) -> float:
        """Score energy based on mix style and position.

        For JOURNEY style with use_journey_target=True: uses EnergyArc.journey_target()
        For JOURNEY style with use_journey_target=False: uses contextual scoring
        For CONTEXTUAL style: uses EnergyArc.contextual_score()

        Args:
            current: Current track
            candidate: Candidate track
            position: Position in sequence (0.0 to 1.0)
            use_journey_target: Whether to use journey target energy (only in create_sequence)

        Returns:
            Score from 0.0 to 1.0
        """
        current_energy = get_avg_energy(current)
        candidate_energy = get_avg_energy(candidate)

        if self.style == MixStyle.JOURNEY and use_journey_target:
            target = EnergyArc.journey_target(position)
            # Score by how close candidate energy is to target
            return max(0.0, 1.0 - abs(candidate_energy - target))
        else:  # CONTEXTUAL or JOURNEY without target
            return EnergyArc.contextual_score(current_energy, candidate_energy)

    def _sort_by_score(self, current: TrackMetadata, candidates: List[TrackMetadata],
                        position: float, use_journey_target: bool = False) -> List[TrackMetadata]:
        """Sort candidates by combined score.

        Weights:
        - 0.3 danceability
        - 0.5 energy
        - 0.2 confidence

        Args:
            current: Current track
            candidates: Candidate tracks
            position: Position in sequence (0.0 to 1.0)
            use_journey_target: Whether to use journey target energy (only in create_sequence)

        Returns:
            Candidates sorted by score (best first)
        """
        def combined_score(c: TrackMetadata) -> float:
            dance_score = self._score_danceability(current, c)
            energy_score = self._score_energy(current, c, position, use_journey_target)

            # Average confidence
            bpm_conf = c.bpm_confidence if c.bpm_confidence is not None else 0.7
            key_conf = c.key_confidence if c.key_confidence is not None else 0.7
            conf_score = (bpm_conf + key_conf) / 2

            return 0.3 * dance_score + 0.5 * energy_score + 0.2 * conf_score

        return sorted(candidates, key=combined_score, reverse=True)

    def _pick_relaxed_key(self, current: TrackMetadata, exclude: List[str]) -> Optional[TrackMetadata]:
        """Pick a track ignoring key constraints (fallback).

        Args:
            current: Current track
            exclude: Paths to exclude

        Returns:
            Best track by BPM and energy, or None
        """
        candidates = []
        tolerance = self._get_bpm_tolerance(current)

        for track in self.tracks:
            if track.path in exclude:
                continue

            # BPM filtering only (relaxed key)
            if current.bpm > 0:
                bpm_diff = abs(track.bpm - current.bpm) / current.bpm
                if bpm_diff <= tolerance:
                    candidates.append(track)

        if not candidates:
            return None

        # Sort by energy score
        return self._sort_by_score(current, candidates, 0.5)[0]

    def _pick_relaxed_bpm(self, current: TrackMetadata, exclude: List[str]) -> Optional[TrackMetadata]:
        """Pick a track with relaxed BPM constraints.

        Args:
            current: Current track
            exclude: Paths to exclude

        Returns:
            Best track by key and energy with relaxed BPM, or None
        """
        candidates = []
        current_conf = current.key_confidence or 0.7

        for track in self.tracks:
            if track.path in exclude:
                continue

            # Only key filtering (relaxed BPM)
            if self.key_matcher.is_compatible(
                current.key, current_conf,
                track.key, track.key_confidence or 0.7,
                current.key_mode, track.key_mode
            ):
                candidates.append(track)

        if not candidates:
            return None

        return self._sort_by_score(current, candidates, 0.5)[0]

    def pick_next_track(self, current_track: TrackMetadata, exclude: List[str] = None,
                         position: float = 0.5) -> Optional[TrackMetadata]:
        """Pick the next track with confidence-weighted selection.

        Uses fallback chain: strict BPM/key -> relaxed key -> relaxed BPM -> random.

        Args:
            current_track: Current track in sequence
            exclude: Paths to exclude from selection
            position: Position in sequence (0.0 to 1.0) for energy scoring

        Returns:
            Best next track, or None if no tracks available
        """
        if exclude is None:
            exclude = []

        tolerance = self._get_bpm_tolerance(current_track)
        current_conf = current_track.key_confidence or 0.7

        # Phase 1: Filter by BPM with confidence-based tolerance
        bpm_candidates = []
        for track in self.tracks:
            if track.path in exclude:
                continue

            if current_track.bpm > 0:
                bpm_diff = abs(track.bpm - current_track.bpm) / current_track.bpm
                if bpm_diff <= tolerance:
                    bpm_candidates.append(track)
            elif track.bpm == 0:
                bpm_candidates.append(track)

        # Phase 2: Filter by key using ConfidenceWeightedKeyMatcher
        candidates = self._filter_by_key(current_track, bpm_candidates)

        if candidates:
            # Sort by combined score and return best
            sorted_candidates = self._sort_by_score(current_track, candidates, position)
            return sorted_candidates[0]

        # Fallback 1: Relaxed key (BPM only)
        result = self._pick_relaxed_key(current_track, exclude)
        if result:
            return result

        # Fallback 2: Relaxed BPM (key only)
        result = self._pick_relaxed_bpm(current_track, exclude)
        if result:
            return result

        # Fallback 3: Random from remaining tracks
        remaining = [t for t in self.tracks if t.path not in exclude]
        if remaining:
            return random.choice(remaining)

        return None

    def create_sequence(self, start_track_path: Optional[str], count: int) -> List[TrackMetadata]:
        """Create a sequence of tracks with fallback handling.

        Uses style-based first track selection when no start_track_path provided.
        Implements fallback chain when no strict matches found.

        Args:
            start_track_path: Optional path to start track, None for style-based selection
            count: Number of tracks to include

        Returns:
            List of TrackMetadata forming the sequence
        """
        if not self.tracks:
            return []

        # Select first track
        if start_track_path:
            current_track = next((t for t in self.tracks if t.path == start_track_path), None)
            if not current_track:
                current_track = self.pick_first_track() or random.choice(self.tracks)
        else:
            current_track = self.pick_first_track() or random.choice(self.tracks)

        sequence = [current_track]

        for i in range(count - 1):
            position = (i + 1) / max(count - 1, 1)  # 0.0 to ~1.0
            next_track = self.pick_next_track(
                current_track,
                exclude=[t.path for t in sequence],
                position=position
            )
            if not next_track:
                break
            sequence.append(next_track)
            current_track = next_track

        return sequence
