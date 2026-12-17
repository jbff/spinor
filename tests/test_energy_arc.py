# tests/test_energy_arc.py
import pytest
from autodj.energy_arc import EnergyArc


class TestJourneyTarget:
    def test_journey_target_build_phase(self):
        """Build phase (0-40%): energy increases from 0.3 to 0.8."""
        assert EnergyArc.journey_target(0.0) == pytest.approx(0.3)
        assert EnergyArc.journey_target(0.2) == pytest.approx(0.55)
        assert EnergyArc.journey_target(0.4) == pytest.approx(0.8)

    def test_journey_target_peak_phase(self):
        """Peak phase (40-70%): energy stays high 0.8-0.9."""
        assert EnergyArc.journey_target(0.4) == pytest.approx(0.8)
        assert EnergyArc.journey_target(0.55) == pytest.approx(0.85)
        assert EnergyArc.journey_target(0.7) == pytest.approx(0.9)

    def test_journey_target_wind_down(self):
        """Wind-down phase (70-100%): energy decreases from 0.9 to 0.4."""
        assert EnergyArc.journey_target(0.7) == pytest.approx(0.9)
        assert EnergyArc.journey_target(0.85) == pytest.approx(0.65)
        assert EnergyArc.journey_target(1.0) == pytest.approx(0.4)

    def test_journey_target_clamping(self):
        """Position is clamped to [0.0, 1.0]."""
        assert EnergyArc.journey_target(-0.5) == pytest.approx(0.3)
        assert EnergyArc.journey_target(1.5) == pytest.approx(0.4)
