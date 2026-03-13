# tests/test_essentia_provider.py
"""Tests for EssentiaFeatureProvider."""

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np


def test_essentia_provider_module_exists():
    """Essentia provider module can be imported."""
    try:
        from autodj.providers import essentia_provider
        assert hasattr(essentia_provider, 'EssentiaFeatureProvider')
    except ImportError:
        pytest.skip("Essentia not installed")


def test_essentia_provider_interface():
    """Essentia provider implements FeatureProvider interface."""
    try:
        from autodj.providers.essentia_provider import EssentiaFeatureProvider
        from autodj.interfaces import FeatureProvider

        # Should be a subclass of FeatureProvider
        assert issubclass(EssentiaFeatureProvider, FeatureProvider)
    except ImportError:
        pytest.skip("Essentia not installed")


def test_essentia_provider_has_analyze():
    """Essentia provider has analyze method."""
    try:
        from autodj.providers.essentia_provider import EssentiaFeatureProvider

        # Check that analyze method exists
        assert hasattr(EssentiaFeatureProvider, 'analyze')
    except ImportError:
        pytest.skip("Essentia not installed")


def test_librosa_provider_fallback():
    """Librosa provider still works as fallback."""
    from autodj.providers.librosa_provider import LibrosaFeatureProvider
    from autodj.interfaces import FeatureProvider

    assert issubclass(LibrosaFeatureProvider, FeatureProvider)
    assert hasattr(LibrosaFeatureProvider, 'analyze')