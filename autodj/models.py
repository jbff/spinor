from dataclasses import dataclass
from typing import List

@dataclass
class TrackMetadata:
    path: str
    bpm: float
    key: str
    energy_profile: List[float]
    cue_points: List[float]
