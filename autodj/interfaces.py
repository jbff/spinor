from abc import ABC, abstractmethod
from typing import List
from autodj.models import TrackMetadata

class FeatureProvider(ABC):
    @abstractmethod
    def analyze(self, path: str) -> TrackMetadata:
        pass

class AudioEngine(ABC):
    @abstractmethod
    def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3", crossfade_beats: int = 16) -> str:
        pass

    @abstractmethod
    def apply_low_cut(self, audio, cutoff_hz: float = 100.0):
        """Apply high-pass filter to remove bass frequencies."""
        pass

    @abstractmethod
    def apply_high_cut(self, audio, cutoff_hz: float = 8000.0):
        """Apply low-pass filter to remove high frequencies."""
        pass

    @abstractmethod
    def eq_crossfade(self, track1, track2, duration_ms: int, bass_cutoff: float = 100.0):
        """Crossfade with bass swap EQ technique."""
        pass

    @abstractmethod
    def mix_with_curves(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3", use_eq: bool = True, crossfade_beats: int = 16) -> str:
        """Mix tracks with smooth tempo transitions and optional EQ mixing."""
        pass
