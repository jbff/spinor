"""Interpretation of Essentia's raw results."""

import pytest

from autodj.models import normalize_bpm_confidence


@pytest.mark.parametrize("raw,low,high", [
    (0.0, 0.0, 0.0), (0.9, 0.2, 0.69), (1.4, 0.4, 0.6999),   # very low and low
    (1.6, 0.7, 0.8999), (3.4, 0.7, 0.8999),                  # good
    (3.6, 0.9, 1.0), (5.32, 1.0, 1.0), (7.0, 1.0, 1.0),      # excellent
])
def test_bpm_confidence_follows_essentia_bands(raw, low, high):
    assert low <= normalize_bpm_confidence(raw) <= high
