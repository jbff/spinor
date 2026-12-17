"""Energy progression profiles for different mix styles."""


class EnergyArc:
    """Energy progression profiles for DJ mixes."""

    @staticmethod
    def journey_target(position: float) -> float:
        """Calculate target energy at position for journey style.

        Journey arc has three phases:
        - Build phase (0-40%): Energy increases from 0.3 to 0.8
        - Peak phase (40-70%): Energy at maximum, 0.8 to 0.9
        - Wind-down phase (70-100%): Energy decreases from 0.9 to 0.4

        Args:
            position: Position in mix (0.0 to 1.0), will be clamped

        Returns:
            Target energy level (0.0 to 1.0)
        """
        # Clamp position to valid range
        position = max(0.0, min(1.0, position))

        if position < 0.4:
            # Build phase: 0.3 -> 0.8
            return 0.3 + position * 1.25
        elif position < 0.7:
            # Peak phase: 0.8 -> 0.9
            return 0.8 + (position - 0.4) / 3
        else:
            # Wind-down: 0.9 -> 0.4
            return 0.9 - (position - 0.7) * 5 / 3
