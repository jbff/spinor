# tests/test_harmonic.py
import pytest
from autodj.harmonic import ConfidenceWeightedKeyMatcher


class TestConfidenceWeightedKeyMatcher:
    def test_to_camelot_major(self):
        """Convert major keys to Camelot notation."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher.to_camelot("C", "major") == "8B"
        assert matcher.to_camelot("A", "major") == "11B"
        assert matcher.to_camelot("G", "major") == "9B"

    def test_to_camelot_minor(self):
        """Convert minor keys to Camelot notation."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher.to_camelot("Am", "minor") == "8A"
        assert matcher.to_camelot("Cm", "minor") == "5A"

    def test_to_camelot_shorthand(self):
        """Convert using shorthand notation."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher.to_camelot("Cm") == "5A"
        assert matcher.to_camelot("C") == "8B"

    def test_strict_match_same_key(self):
        """Strict matching: same key is compatible."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher._strict_match("8A", "8A") is True

    def test_strict_match_adjacent(self):
        """Strict matching: adjacent keys on Camelot wheel."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher._strict_match("8A", "7A") is True
        assert matcher._strict_match("8A", "9A") is True
        assert matcher._strict_match("8A", "8B") is True  # Same number, different letter

    def test_strict_match_incompatible(self):
        """Strict matching: incompatible keys."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher._strict_match("8A", "10A") is False

    def test_extended_match(self):
        """Extended matching: ±2 numbers."""
        matcher = ConfidenceWeightedKeyMatcher()
        assert matcher._extended_match("8A", "6A") is True
        assert matcher._extended_match("8A", "10A") is True
        assert matcher._extended_match("8A", "5A") is False

    def test_is_compatible_high_confidence(self):
        """High confidence (≥0.8) uses strict matching."""
        matcher = ConfidenceWeightedKeyMatcher()
        # Am (8A) and C (8B) are compatible at any confidence
        assert matcher.is_compatible("Am", 0.9, "C", 0.9, "minor", "major") is True
        # Am (8A) and Em (9A) are adjacent
        assert matcher.is_compatible("Am", 0.8, "Em", 0.8, "minor", "minor") is True

    def test_is_compatible_medium_confidence(self):
        """Medium confidence (0.6-0.8) uses extended matching."""
        matcher = ConfidenceWeightedKeyMatcher()
        # Extended: ±2 numbers
        assert matcher.is_compatible("Am", 0.7, "Dm", 0.7, "minor", "minor") is True

    def test_is_compatible_low_confidence(self):
        """Low confidence (<0.6) accepts any key."""
        matcher = ConfidenceWeightedKeyMatcher()
        # Low confidence: any key accepted
        assert matcher.is_compatible("Am", 0.5, "C#", 0.5, "minor", "major") is True

    def test_is_compatible_none_confidence(self):
        """None confidence uses default (0.7)."""
        matcher = ConfidenceWeightedKeyMatcher(default_confidence=0.7)
        # Should use extended matching
        assert matcher.is_compatible("Am", None, "Dm", None, "minor", "minor") is True