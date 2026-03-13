"""Tempo curve functions for gradual BPM transitions."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Callable
import numpy as np


class CurveType(Enum):
    """Types of tempo curves."""
    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"


@dataclass
class TempoCurve:
    """
    Represents a tempo transition curve between two BPM values.

    Supports various curve types for smooth DJ transitions.
    """

    start_bpm: float
    end_bpm: float
    duration: float  # Duration in seconds
    curve_type: CurveType = CurveType.LINEAR

    def get_bpm_at(self, time: float) -> float:
        """
        Get the BPM at a specific time during the transition.

        Args:
            time: Time in seconds (0 to duration)

        Returns:
            BPM at the specified time
        """
        if time <= 0:
            return self.start_bpm
        if time >= self.duration:
            return self.end_bpm

        # Normalized position (0 to 1)
        t = time / self.duration

        # Calculate progress based on curve type
        progress = self._get_progress(t)

        # Interpolate BPM
        return self.start_bpm + (self.end_bpm - self.start_bpm) * progress

    def _get_progress(self, t: float) -> float:
        """Get the progress value (0-1) based on curve type."""
        if self.curve_type == CurveType.LINEAR:
            return t
        elif self.curve_type == CurveType.EXPONENTIAL:
            # Exponential curve: faster change at start
            return t * t
        elif self.curve_type == CurveType.EASE_IN:
            # Slow start, fast end
            return t * t * t
        elif self.curve_type == CurveType.EASE_OUT:
            # Fast start, slow end
            return 1 - (1 - t) ** 3
        elif self.curve_type == CurveType.EASE_IN_OUT:
            # Slow start and end, fast middle
            if t < 0.5:
                return 4 * t * t * t
            else:
                return 1 - (-2 * t + 2) ** 3 / 2
        return t

    def get_tempo_curve(self, sample_rate: int = 100) -> List[Tuple[float, float]]:
        """
        Get a series of (time, bpm) points for visualization or processing.

        Args:
            sample_rate: Number of samples per second

        Returns:
            List of (time, bpm) tuples
        """
        num_samples = int(self.duration * sample_rate)
        return [
            (t / sample_rate, self.get_bpm_at(t / sample_rate))
            for t in range(num_samples + 1)
        ]

    def get_time_stretch_rates(self, num_segments: int) -> List[float]:
        """
        Get time stretch rates for segmenting a transition.

        Args:
            num_segments: Number of equal-duration segments

        Returns:
            List of stretch rates for each segment
        """
        segment_duration = self.duration / num_segments
        rates = []
        for i in range(num_segments):
            t_start = i * segment_duration
            t_end = (i + 1) * segment_duration
            bpm_start = self.get_bpm_at(t_start)
            bpm_end = self.get_bpm_at(t_end)

            # Average BPM for this segment relative to original
            # Rate = target_bpm / original_bpm
            # For a tempo curve, we're transitioning from start_bpm to end_bpm
            # The rate for each segment is the ratio needed
            avg_bpm = (bpm_start + bpm_end) / 2
            rates.append(avg_bpm / self.start_bpm)

        return rates


def create_tempo_curve(
    from_bpm: float,
    to_bpm: float,
    duration: float,
    curve_type: CurveType = CurveType.LINEAR
) -> TempoCurve:
    """
    Factory function to create a tempo curve.

    Args:
        from_bpm: Starting BPM
        to_bpm: Target BPM
        duration: Transition duration in seconds
        curve_type: Type of curve (default: LINEAR)

    Returns:
        TempoCurve instance
    """
    return TempoCurve(
        start_bpm=from_bpm,
        end_bpm=to_bpm,
        duration=duration,
        curve_type=curve_type
    )


def calculate_transition_duration(
    from_bpm: float,
    to_bpm: float,
    max_bpm_change_rate: float = 2.0
) -> float:
    """
    Calculate recommended transition duration based on BPM change.

    Args:
        from_bpm: Starting BPM
        to_bpm: Target BPM
        max_bpm_change_rate: Maximum BPM change per second (default: 2.0)

    Returns:
        Recommended duration in seconds
    """
    bpm_change = abs(to_bpm - from_bpm)
    return max(bpm_change / max_bpm_change_rate, 8.0)  # Minimum 8 seconds


def get_transition_curve(
    current_bpm: float,
    target_bpm: float,
    phrase_duration: float = 32.0
) -> TempoCurve:
    """
    Get an appropriate tempo curve for DJ transitions.

    Automatically selects curve type based on direction:
    - Speeding up: ease_in (gradual acceleration)
    - Slowing down: ease_out (gradual deceleration)

    Args:
        current_bpm: Current track BPM
        target_bpm: Target BPM
        phrase_duration: Duration of the transition phrase (default: 32 beats)

    Returns:
        TempoCurve for the transition
    """
    duration = calculate_transition_duration(current_bpm, target_bpm)

    # Choose curve type based on direction
    if target_bpm > current_bpm:
        # Speeding up: ease in
        curve_type = CurveType.EASE_IN
    else:
        # Slowing down: ease out
        curve_type = CurveType.EASE_OUT

    return TempoCurve(
        start_bpm=current_bpm,
        end_bpm=target_bpm,
        duration=min(duration, phrase_duration),
        curve_type=curve_type
    )


def apply_tempo_curve(
    audio: np.ndarray,
    sr: int,
    curve: TempoCurve,
    num_segments: int = 10
) -> np.ndarray:
    """
    Apply a tempo curve to audio using time stretching.

    This is a placeholder - actual implementation requires
    integration with librosa's time stretch capabilities.

    Args:
        audio: Audio samples
        sr: Sample rate
        curve: TempoCurve to apply
        num_segments: Number of segments to divide the transition

    Returns:
        Time-stretched audio
    """
    # Import here to avoid circular dependencies
    import librosa

    # Calculate segment duration in samples
    total_samples = len(audio)
    samples_per_segment = total_samples // num_segments

    segments = []
    rates = curve.get_time_stretch_rates(num_segments)

    for i in range(num_segments):
        start = i * samples_per_segment
        end = (i + 1) * samples_per_segment if i < num_segments - 1 else total_samples
        segment = audio[start:end]

        # Apply time stretch for this segment
        rate = rates[i]
        if abs(rate - 1.0) > 0.01:  # Only stretch if rate is significantly different
            stretched = librosa.effects.time_stretch(segment, rate=rate)
            segments.append(stretched)
        else:
            segments.append(segment)

    return np.concatenate(segments)