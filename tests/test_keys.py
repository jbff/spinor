"""Key naming and matching."""

import pytest

from autodj.harmonic import ConfidenceWeightedKeyMatcher, canonical_key


@pytest.mark.parametrize("key,mode,expected", [
    ("A", "minor", "Am"),
    ("A", "major", "A"),
    ("Am", None, "Am"),
    ("Am", "minor", "Am"),
    ("Bb", "minor", "A#m"),
    ("Eb", "major", "D#"),
    ("am", None, "Am"),
    ("bbm", None, "A#m"),
    ("", None, ""),
])
def test_canonical_key_combines_mode_and_maps_flats(key, mode, expected):
    assert canonical_key(key, mode) == expected


def test_zero_confidence_is_low_confidence_not_missing():
    matcher = ConfidenceWeightedKeyMatcher()
    assert matcher.is_compatible("Am", 0.0, "C#", 0.0)


def test_missing_confidence_uses_default():
    matcher = ConfidenceWeightedKeyMatcher()
    assert not matcher.is_compatible("Am", None, "C#", None)


@pytest.mark.parametrize("code,expected", [("8A", "Am"), ("8b", "C"), ("12A", "C#m"), ("H", ""), ("13A", ""), ("xyz", "")])
def test_camelot_codes_are_understood_and_nonsense_is_not(code, expected):
    assert canonical_key(code) == expected


def test_key_distance_counts_steps_on_the_wheel():
    matcher = ConfidenceWeightedKeyMatcher()
    assert matcher.distance("Am", "Am") == 0
    assert matcher.distance("Am", "C") == matcher.distance("Am", "Em") == 1
    assert matcher.distance("G#m", "C#m") == 1   # 1A and 12A
    assert matcher.distance("Am", "D#m") == 6
