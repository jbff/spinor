from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


def normalize_bpm_confidence(raw: float) -> float:
    """Map Essentia's 0..5.32 beat confidence to 0..1.

    Essentia calls up to 1 very low, up to 1.5 low, up to 3.5 good and more
    excellent. These bands become 0.4, 0.7 and 0.9.
    """
    points = [(0.0, 0.0), (1.0, 0.4), (1.5, 0.7), (3.5, 0.9), (5.32, 1.0)]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if raw <= x1:
            return y0 + (max(raw, x0) - x0) * (y1 - y0) / (x1 - x0)
    return 1.0


@dataclass
class TrackMetadata:
    """Metadata for a music track extracted during analysis."""

    path: str
    bpm: float
    key: str
    energy_profile: List[float]   # Level over time
    cue_points: List[float]       # Starts of 8-bar phrases

    # Enhanced fields from Essentia; confidences are 0..1
    bpm_confidence: Optional[float] = None
    key_confidence: Optional[float] = None
    key_mode: Optional[str] = None  # 'major' or 'minor'
    danceability: Optional[float] = None

    # Structure analysis, in seconds
    drops: List[float] = field(default_factory=list)        # Main part returns
    breakdowns: List[float] = field(default_factory=list)   # Main part pauses
    intro_end: Optional[float] = None                       # Main part starts
    outro_start: Optional[float] = None                     # Main part ends
    duration: Optional[float] = None
    music_start: Optional[float] = None   # End of the leading silence
    music_end: Optional[float] = None     # Start of the trailing silence
    beat_offset: Optional[float] = None   # A downbeat; None without a steady beat

    loudness: Optional[float] = None      # LUFS
    energy: Optional[float] = None        # How busy the music is, whatever its loudness

    # File tracking
    analyzer: Optional[str] = None        # Provider and version of the analysis
    file_mtime: Optional[float] = None
    file_size: Optional[int] = None
    file_hash: Optional[str] = None


class MixStyle(Enum):
    """Mix style for track selection."""

    JOURNEY = "journey"
    CONTEXTUAL = "contextual"

    @classmethod
    def auto_detect(cls, track_count: int) -> "MixStyle":
        """Auto-detect mix style based on track count.

        Journey style for shorter mixes (≤12), contextual for longer.
        """
        return cls.JOURNEY if track_count <= 12 else cls.CONTEXTUAL
