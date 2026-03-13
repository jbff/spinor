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


class TestContextualScore:
    def test_contextual_ideal_build(self):
        """Ideal: slight energy build (+0.05) scores 1.0."""
        assert EnergyArc.contextual_score(0.5, 0.55) == pytest.approx(1.0)

    def test_contextual_similar_energy(self):
        """Similar energy (±0.1) scores well."""
        score = EnergyArc.contextual_score(0.5, 0.5)
        assert 0.7 <= score <= 0.9

    def test_contextual_energy_boost(self):
        """Energy boost (+0.2) scores lower but acceptable."""
        score = EnergyArc.contextual_score(0.5, 0.7)
        assert 0.2 <= score <= 0.6

    def test_contextual_energy_drop(self):
        """Energy drop (-0.2) scores lowest."""
        score = EnergyArc.contextual_score(0.5, 0.3)
        assert 0.2 <= score <= 0.4