from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TrackMetadata:
    """Metadata for a music track extracted during analysis."""

    path: str
    bpm: float
    key: str
    energy_profile: List[float]
    cue_points: List[float]

    # Enhanced fields from Essentia
    bpm_confidence: Optional[float] = None
    key_confidence: Optional[float] = None
    key_mode: Optional[str] = None  # 'major' or 'minor'
    danceability: Optional[float] = None

    # Structure analysis
    drops: List[float] = field(default_factory=list)
    breakdowns: List[float] = field(default_factory=list)
    intro_end: Optional[float] = None
    outro_start: Optional[float] = None

    # File tracking
    file_mtime: Optional[float] = None
    file_hash: Optional[str] = None