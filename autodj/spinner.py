import json
import random
from typing import List, Dict, Optional, TYPE_CHECKING
from autodj.models import TrackMetadata

if TYPE_CHECKING:
    from autodj.database import Database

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

    def __init__(self, metadata_path: str):
        self.tracks = self._load_metadata(metadata_path)

    @classmethod
    def from_database(cls, db: 'Database') -> 'Spinner':
        """Create a Spinner from a Database instance."""
        instance = cls.__new__(cls)
        instance.tracks = instance._load_from_database(db)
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

    def pick_next_track(self, current_track: TrackMetadata, exclude: List[str] = None) -> Optional[TrackMetadata]:
        if exclude is None:
            exclude = []
        
        current_camelot = self._get_camelot_key(current_track.key)
        
        candidates = []
        for track in self.tracks:
            if track.path in exclude:
                continue
            
            # 1. BPM Filtering (±5%)
            if current_track.bpm > 0:
                bpm_diff = abs(track.bpm - current_track.bpm) / current_track.bpm
                if bpm_diff > 0.05:
                    continue
            elif track.bpm > 0:
                # If current is 0 and target is > 0, they don't match
                continue
            
            # 2. Harmonic Matching
            track_camelot = self._get_camelot_key(track.key)
            if not self._is_harmonic_match(current_camelot, track_camelot):
                continue
            
            candidates.append(track)
        
        if not candidates:
            return None
        
        # 3. Energy Transition ranking
        # Prefer slightly higher energy (+0.05 to +0.1) for gradual build-up
        # or similar energy (±0.05) for steady transitions.
        def get_avg_energy(t: TrackMetadata) -> float:
            return sum(t.energy_profile) / len(t.energy_profile) if t.energy_profile else 0.5

        current_energy = get_avg_energy(current_track)
        
        def score_candidate(t: TrackMetadata):
            energy = get_avg_energy(t)
            diff = energy - current_energy
            
            # Ideal diff is +0.05 (gradual build-up)
            # Give highest score to diff in [0, 0.1] range, centered at 0.05
            if 0 <= diff <= 0.1:
                return 1.0 - abs(diff - 0.05)
            # Second preference: slightly lower energy (down to -0.1)
            elif -0.1 <= diff < 0:
                return 0.8 + diff # diff is negative, so 0.7 to 0.8
            # Third preference: much higher energy (energy boost)
            elif diff > 0.1:
                return 0.6 - (diff - 0.1)
            # Least preferred: energy drop more than 0.1
            else:
                return 0.4 + diff # diff is < -0.1, so < 0.3

        candidates.sort(key=score_candidate, reverse=True)
        
        # Pick the best candidate
        return candidates[0] if candidates else None

    def create_sequence(self, start_track_path: Optional[str], count: int) -> List[TrackMetadata]:
        if not self.tracks:
            return []
        
        if start_track_path:
            current_track = next((t for t in self.tracks if t.path == start_track_path), None)
            if not current_track:
                current_track = random.choice(self.tracks)
        else:
            current_track = random.choice(self.tracks)
            
        sequence = [current_track]
        
        for _ in range(count - 1):
            next_track = self.pick_next_track(current_track, exclude=[t.path for t in sequence])
            if not next_track:
                break
            sequence.append(next_track)
            current_track = next_track
            
        return sequence
