"""Feature providers for audio analysis."""

from autodj.interfaces import FeatureProvider
from autodj.providers.essentia_provider import EssentiaFeatureProvider
from autodj.providers.librosa_provider import LibrosaFeatureProvider

__all__ = ['LibrosaFeatureProvider', 'EssentiaFeatureProvider', 'get_provider']


def get_provider(prefer_essentia: bool = True) -> FeatureProvider:
    """Get Essentia if it is wanted and installed, otherwise Librosa."""
    if prefer_essentia:
        if EssentiaFeatureProvider.is_available():
            return EssentiaFeatureProvider()
        print("Warning: Essentia is not installed. Librosa finds keys less reliably "
              "and does not rate tempo or danceability.")
    return LibrosaFeatureProvider()
