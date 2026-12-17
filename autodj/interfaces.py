"""Interfaces of the replaceable parts."""

from abc import ABC, abstractmethod
from typing import List, Optional

from autodj.models import TrackMetadata

# Increase whenever stored results should be computed again
ANALYSIS_VERSION = 2


class FeatureProvider(ABC):
    """Analyzes audio files."""

    # Name and version stored with each result
    analyzer = f"custom-{ANALYSIS_VERSION}"

    # Whether the scanner must run this provider in separate processes, because
    # it can crash the process or holds the interpreter lock while it works.
    # Such a provider needs a constructor without arguments.
    isolated = False

    @abstractmethod
    def analyze(self, path: str) -> TrackMetadata:
        """Analyze a file, or raise an exception that says what is wrong with it."""

    @classmethod
    def accepts(cls, analyzer: Optional[str]) -> bool:
        """Whether a stored result of this analyzer is as good as a new one."""
        return analyzer == cls.analyzer


class AudioEngine(ABC):
    """Renders a sequence of tracks."""

    @abstractmethod
    def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3",
            use_eq: bool = True, crossfade_beats: int = 16) -> str:
        """Render a mix and return its path."""
