"""Feature providers for audio analysis."""

from autodj.providers.librosa_provider import LibrosaFeatureProvider
from autodj.providers.essentia_provider import EssentiaFeatureProvider

__all__ = ['LibrosaFeatureProvider', 'EssentiaFeatureProvider']


def get_provider(prefer_essentia: bool = True):
    """
    Get the best available feature provider.

    Args:
        prefer_essentia: If True, prefer Essentia if available

    Returns:
        EssentiaFeatureProvider if Essentia is available and preferred,
        otherwise LibrosaFeatureProvider
    """
    if prefer_essentia and EssentiaFeatureProvider.is_available():
        return EssentiaFeatureProvider()
    return LibrosaFeatureProvider()