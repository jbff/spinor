from abc import ABC, abstractmethod
from typing import List
from autodj.models import TrackMetadata

class FeatureProvider(ABC):
    @abstractmethod
    def analyze(self, path: str) -> TrackMetadata:
        pass

class AudioEngine(ABC):
    @abstractmethod
    def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3") -> str:
        pass
