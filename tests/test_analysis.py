"""Beat grid, bars, structure and energy on music with a known answer."""

import numpy as np
import pytest

from autodj import analysis
from tests.synth import SR, beats, song

ARRANGEMENT = [(8, "kh"), (16, "khbp"), (8, "p"), (16, "khbp"), (8, "kh")]


def analyse(y, bpm, offset=0.0, jitter=0.01, **kw):
    return analysis.analyze(y, beats(bpm, len(y) / SR, offset, jitter), bpm * 1.004, **kw)


def circular(x, period):
    return (x / period + 0.5) % 1 * period - period / 2


@pytest.mark.parametrize("bpm", [126.0, 128.35, 140.02])
def test_tempo_is_exact_although_the_tracker_is_not(bpm):
    result = analyse(song(ARRANGEMENT, bpm, offset=0.3), bpm, 0.3)
    assert result.bpm == pytest.approx(bpm, rel=1e-4)


@pytest.mark.parametrize("offset", [0.0, 0.13, 0.4])
@pytest.mark.parametrize("tracker_shift", [0.0, 0.5])
def test_beats_lie_on_the_kick_even_if_the_tracker_follows_the_hats(offset, tracker_shift):
    beat = 60 / 128
    y = song(ARRANGEMENT, 128, offset=offset)
    result = analyse(y, 128, offset + tracker_shift * beat)
    assert circular(result.beat_offset - offset, beat) == pytest.approx(0, abs=0.012)


def test_bars_start_where_the_arrangement_changes():
    beat = 60 / 128
    for lead_in in (0, 1, 2, 3):
        result = analyse(song(ARRANGEMENT, 128, offset=lead_in * beat + 0.01), 128, 0.01)
        assert circular(result.beat_offset - 0.01 - lead_in * beat, 4 * beat) == pytest.approx(0, abs=0.02)


def test_structure_of_a_club_track():
    bar = 4 * 60 / 128
    result = analyse(song(ARRANGEMENT, 128), 128)
    assert result.intro_end == pytest.approx(8 * bar, abs=0.1)
    assert result.breakdowns == [pytest.approx(24 * bar, abs=0.1)]
    assert result.drops == [pytest.approx(32 * bar, abs=0.1)]
    assert result.outro_start == pytest.approx(48 * bar, abs=0.1)


def test_structure_does_not_depend_on_where_the_file_starts():
    y = song(ARRANGEMENT, 128, offset=1.0)
    a = analyse(y, 128, 1.0)
    cut = 0.1
    b = analyse(y[int(cut * SR):], 128, 1.0 - cut)
    assert b.breakdowns == [pytest.approx(t - cut, abs=0.03) for t in a.breakdowns]
    assert b.drops == [pytest.approx(t - cut, abs=0.03) for t in a.drops]


def test_a_steady_loop_has_no_drops_or_breakdowns():
    result = analyse(song([(64, "khb")], 124), 124)
    assert result.drops == [] and result.breakdowns == []


def test_cue_points_are_phrases_from_the_first_bar():
    result = analyse(song(ARRANGEMENT, 128, offset=0.2), 128, 0.2)
    phrase = 32 * 60 / 128
    assert np.allclose(np.diff(result.cue_points), phrase, rtol=1e-3)
    assert circular(result.cue_points[0] - 0.2, phrase) == pytest.approx(0, abs=0.05)


def test_silence_at_both_ends_is_measured():
    y = song([(16, "khb")], 128, offset=2.0, tail=5.0)
    result = analyse(y, 128, 2.0)
    assert result.music_start == pytest.approx(2.0, abs=0.1)
    assert result.music_end == pytest.approx(len(y) / SR - 5.0, abs=0.4)
    assert result.duration == pytest.approx(len(y) / SR, abs=0.01)


def test_music_without_a_beat_gets_no_grid():
    t = np.arange(SR * 60) / SR
    swell = np.sin(2 * np.pi * 220 * t) * (0.2 + 0.1 * np.sin(2 * np.pi * 0.13 * t))
    y = np.repeat(swell[:, None], 2, axis=1).astype(np.float32)
    result = analyse(y, 100, jitter=0.05)
    assert result.beat_offset is None
    assert result.cue_points == []


@pytest.mark.parametrize("times", [[], [1.0], [1.0, 1.5]])
def test_too_few_beats_do_not_crash(times):
    y = song([(4, "p")], 120)
    result = analysis.analyze(y, np.array(times), 0.0)
    assert result.beat_offset is None


def test_energy_ignores_loudness_but_hears_a_busier_track():
    busy, calm = song([(32, "khbp")], 128), song([(32, "p")], 128)
    level = analyse(busy, 128).energy
    assert analyse(busy * 0.25, 128).energy == pytest.approx(level, rel=0.02)
    assert level > 1.5 * analyse(calm, 128).energy


def test_energy_profile_averages_blocks():
    """The old profile sampled single frames, so it showed kicks or gaps by chance."""
    result = analyse(song([(64, "khb")], 124), 124)
    assert len(result.energy_profile) == 100
    inner = np.array(result.energy_profile[1:-1])
    assert inner.std() / inner.mean() < 0.15
