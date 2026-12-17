"""Harmonic key matching with confidence weighting."""

from typing import Optional

# Places on the Camelot wheel. Neighbours, and the two keys of one number, mix well.
CAMELOT = {
    # Major keys (B notation)
    "C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B", "F": "7B",
    "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B", "B": "1B",
    # Minor keys (A notation)
    "Cm": "5A", "C#m": "12A", "Dm": "7A", "D#m": "2A", "Em": "9A", "Fm": "4A",
    "F#m": "11A", "Gm": "6A", "G#m": "1A", "Am": "8A", "A#m": "3A", "Bm": "10A",
}
KEY_BY_CAMELOT = {code: key for key, code in CAMELOT.items()}

FLAT_TO_SHARP = {"Cb": "B", "Db": "C#", "Eb": "D#", "Fb": "E", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def canonical_key(key: Optional[str], mode: Optional[str] = None) -> str:
    """Name a key one way: sharps only, with an "m" suffix for minor.

    Providers store minor keys either as "Am" or as "A" plus mode "minor".

    Args:
        key: Key name or Camelot code (e.g., "Am", "Bb", "8A")
        mode: Optional mode ("major" or "minor")

    Returns:
        Canonical name (e.g., "Am", "A#"), or "" for no or an unknown key
    """
    if not key:
        return ""
    if key.upper() in KEY_BY_CAMELOT:
        return KEY_BY_CAMELOT[key.upper()]
    minor = key.endswith("m") or mode == "minor"
    root = key[:-1] if key.endswith("m") else key
    root = root[:1].upper() + root[1:]
    name = FLAT_TO_SHARP.get(root, root) + ("m" if minor else "")
    return name if name in CAMELOT else ""


class ConfidenceWeightedKeyMatcher:
    """Key matching with confidence-weighted tolerance.

    Uses Camelot wheel for harmonic compatibility:
    - High confidence (≥0.8): Strict matching (±1 number, same number different letter)
    - Medium confidence (0.6-0.8): Extended matching (±2 numbers)
    - Low confidence (<0.6): Accept any key
    """

    # Below this confidence a key is too uncertain to compare
    MIN_CONFIDENCE = 0.6

    def __init__(self, default_confidence: float = 0.7):
        """Initialize with default confidence for None values.

        Args:
            default_confidence: Confidence to use when not provided (default 0.7)
        """
        self.default_confidence = default_confidence

    def to_camelot(self, key: str, mode: Optional[str] = None) -> str:
        """Convert key notation to Camelot wheel notation.

        Args:
            key: Key name (e.g., "C", "Am", "C#")
            mode: Optional mode ("major" or "minor")

        Returns:
            Camelot notation (e.g., "8B", "5A")
        """
        return CAMELOT.get(canonical_key(key, mode), "8B")  # Default to C major

    def _pair_confidence(self, conf1: Optional[float], conf2: Optional[float]) -> float:
        """Lower of two confidences, with the default for missing ones."""
        return min(self.default_confidence if c is None else c for c in (conf1, conf2))

    def is_certain(self, conf1: Optional[float], conf2: Optional[float]) -> bool:
        """Whether both keys are certain enough to be compared at all."""
        return self._pair_confidence(conf1, conf2) >= self.MIN_CONFIDENCE

    def is_compatible(self, key1: str, conf1: Optional[float], key2: str, conf2: Optional[float],
                      mode1: Optional[str] = None, mode2: Optional[str] = None) -> bool:
        """Check if two keys are harmonically compatible.

        Args:
            key1: First key (e.g., "Am")
            conf1: First key's confidence (0.0-1.0)
            key2: Second key
            conf2: Second key's confidence
            mode1: Optional mode for key1
            mode2: Optional mode for key2

        Returns:
            True if keys are compatible at the given confidence level
        """
        min_conf = self._pair_confidence(conf1, conf2)

        if min_conf < self.MIN_CONFIDENCE:
            return True  # Accept any when confidence is very low

        camelot1 = self.to_camelot(key1, mode1)
        camelot2 = self.to_camelot(key2, mode2)

        if min_conf >= 0.8:
            return self._strict_match(camelot1, camelot2)
        else:
            return self._extended_match(camelot1, camelot2)

    def distance(self, key1: str, key2: str, mode1: Optional[str] = None, mode2: Optional[str] = None) -> int:
        """Steps between two keys on the Camelot wheel, from 0 (the same) to 7."""
        a, b = self.to_camelot(key1, mode1), self.to_camelot(key2, mode2)
        around = abs(int(a[:-1]) - int(b[:-1]))
        return min(around, 12 - around) + (a[-1] != b[-1])

    def _strict_match(self, c1: str, c2: str) -> bool:
        """Strict Camelot matching: ±1 number or same number different letter."""
        if c1 == c2:
            return True

        n1, l1 = int(c1[:-1]), c1[-1]
        n2, l2 = int(c2[:-1]), c2[-1]

        # Same number, different letter (e.g., 8A and 8B)
        if n1 == n2 and l1 != l2:
            return True

        # Same letter, adjacent number (wrap around)
        if l1 == l2:
            diff = abs(n1 - n2)
            if diff == 1 or diff == 11:  # 12 and 1 are adjacent
                return True

        return False

    def _extended_match(self, c1: str, c2: str) -> bool:
        """Extended matching: ±2 numbers on same letter."""
        if self._strict_match(c1, c2):
            return True

        n1, l1 = int(c1[:-1]), c1[-1]
        n2, l2 = int(c2[:-1]), c2[-1]

        # Same letter, ±2 numbers
        if l1 == l2:
            diff = abs(n1 - n2)
            if diff <= 2 or diff >= 10:  # Handle wrap-around
                return True

        return False
