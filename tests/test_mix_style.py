import pytest
from autodj.models import MixStyle


def test_mix_style_values():
    """MixStyle has JOURNEY and CONTEXTUAL values."""
    assert MixStyle.JOURNEY.value == "journey"
    assert MixStyle.CONTEXTUAL.value == "contextual"


def test_mix_style_auto_detect_journey():
    """Auto-detect returns JOURNEY for ≤12 tracks."""
    assert MixStyle.auto_detect(5) == MixStyle.JOURNEY
    assert MixStyle.auto_detect(12) == MixStyle.JOURNEY


def test_mix_style_auto_detect_contextual():
    """Auto-detect returns CONTEXTUAL for >12 tracks."""
    assert MixStyle.auto_detect(13) == MixStyle.CONTEXTUAL
    assert MixStyle.auto_detect(50) == MixStyle.CONTEXTUAL


def test_mix_style_from_string():
    """MixStyle can be created from string."""
    assert MixStyle("journey") == MixStyle.JOURNEY
    assert MixStyle("contextual") == MixStyle.CONTEXTUAL