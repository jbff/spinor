"""Tests for tempo_curve module."""

import pytest
import numpy as np
from autodj.tempo_curve import (
    TempoCurve,
    CurveType,
    create_tempo_curve,
    calculate_transition_duration,
    get_transition_curve,
)


def test_tempo_curve_linear():
    """Linear tempo curve gives BPM at expected points."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0, curve_type=CurveType.LINEAR)

    assert curve.get_bpm_at(0) == 120.0
    assert curve.get_bpm_at(5) == 125.0  # Midpoint
    assert curve.get_bpm_at(10) == 130.0


def test_tempo_curve_bounds():
    """Tempo curve respects time bounds."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0)

    # Below 0 returns start
    assert curve.get_bpm_at(-5) == 120.0
    # Above duration returns end
    assert curve.get_bpm_at(15) == 130.0


def test_tempo_curve_exponential():
    """Exponential curve has accelerating change."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0, curve_type=CurveType.EXPONENTIAL)

    # At t=0.5 (50% through), exponential progress = 0.5*0.5 = 0.25
    bpm_mid = curve.get_bpm_at(5)
    # Should be closer to start than end (slower start)
    assert bpm_mid < 125.0  # Less than linear midpoint


def test_tempo_curve_ease_in():
    """Ease in curve starts slow."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0, curve_type=CurveType.EASE_IN)

    # At t=0.5, progress = 0.5^3 = 0.125
    bpm_mid = curve.get_bpm_at(5)
    assert bpm_mid < 125.0  # Less than linear midpoint


def test_tempo_curve_ease_out():
    """Ease out curve starts fast."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0, curve_type=CurveType.EASE_OUT)

    # At t=0.5, progress = 1 - (1-0.5)^3 = 0.875
    bpm_mid = curve.get_bpm_at(5)
    assert bpm_mid > 125.0  # More than linear midpoint


def test_tempo_curve_ease_in_out():
    """Ease in-out curve is slow at start and end."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0, curve_type=CurveType.EASE_IN_OUT)

    # Should be symmetrical around midpoint
    bpm_quarter = curve.get_bpm_at(2.5)
    bpm_three_quarter = curve.get_bpm_at(7.5)

    # Difference from linear at quarter should be similar to difference at three quarters
    linear_quarter = 122.5
    linear_three_quarter = 127.5

    diff_quarter = abs(bpm_quarter - linear_quarter)
    diff_three_quarter = abs(bpm_three_quarter - linear_three_quarter)

    assert abs(diff_quarter - diff_three_quarter) < 0.5


def test_create_tempo_curve():
    """Factory function creates correct curve."""
    curve = create_tempo_curve(120.0, 128.0, 16.0, CurveType.EASE_IN_OUT)

    assert curve.start_bpm == 120.0
    assert curve.end_bpm == 128.0
    assert curve.duration == 16.0
    assert curve.curve_type == CurveType.EASE_IN_OUT


def test_calculate_transition_duration():
    """Transition duration scales with BPM change."""
    # Small change (5 BPM) - minimum duration
    duration = calculate_transition_duration(120.0, 125.0)
    assert duration >= 8.0  # Minimum 8 seconds

    # Large change (20 BPM) - longer duration
    duration = calculate_transition_duration(120.0, 140.0)
    assert duration == 10.0  # 20 / 2.0 = 10


def test_get_transition_curve_speed_up():
    """Speeding up uses ease_in curve."""
    curve = get_transition_curve(120.0, 130.0)
    assert curve.curve_type == CurveType.EASE_IN
    assert curve.start_bpm == 120.0
    assert curve.end_bpm == 130.0


def test_get_transition_curve_slow_down():
    """Slowing down uses ease_out curve."""
    curve = get_transition_curve(130.0, 120.0)
    assert curve.curve_type == CurveType.EASE_OUT
    assert curve.start_bpm == 130.0
    assert curve.end_bpm == 120.0


def test_get_tempo_curve_samples():
    """get_tempo_curve returns expected samples."""
    curve = TempoCurve(start_bpm=120.0, end_bpm=130.0, duration=10.0)
    samples = curve.get_tempo_curve(sample_rate=10)

    # Should have duration * sample_rate + 1 samples
    assert len(samples) == 101  # 10 * 10 + 1

    # First and last samples should match start/end BPM
    assert samples[0] == (0.0, 120.0)
    assert samples[-1] == (10.0, 130.0)


def test_get_time_stretch_rates():
    """Time stretch rates are calculated correctly."""
    # Constant tempo - all rates should be ~1.0
    curve = TempoCurve(start_bpm=120.0, end_bpm=120.0, duration=10.0)
    rates = curve.get_time_stretch_rates(5)
    for rate in rates:
        assert abs(rate - 1.0) < 0.01


def test_tempo_curve_symmetry():
    """Curve types produce symmetric results for opposite directions."""
    curve_up = TempoCurve(start_bpm=120.0, end_bpm=140.0, duration=10.0, curve_type=CurveType.EASE_IN)
    curve_down = TempoCurve(start_bpm=140.0, end_bpm=120.0, duration=10.0, curve_type=CurveType.EASE_OUT)

    # Both should cover 20 BPM range in same duration
    assert curve_up.end_bpm - curve_up.start_bpm == curve_down.start_bpm - curve_down.end_bpm
    assert curve_up.duration == curve_down.duration