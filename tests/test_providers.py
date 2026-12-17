"""Both providers on real files, and how they are chosen."""

import numpy as np
import pytest

from autodj import providers
from autodj.providers import EssentiaFeatureProvider, LibrosaFeatureProvider, get_provider
from autodj.providers.librosa_provider import estimate_key
from tests.synth import SR, song, write

BAR = 4 * 60 / 128

needs_essentia = pytest.mark.skipif(not EssentiaFeatureProvider.is_available(), reason="Essentia not installed")


@pytest.fixture(scope="module")
def club_track(tmp_path_factory):
    audio = song([(8, "kh"), (16, "khbp"), (8, "p"), (16, "khbp"), (8, "kh")], 128)
    return write(tmp_path_factory.mktemp("music") / "club.wav", audio)


@pytest.mark.parametrize("provider", [
    LibrosaFeatureProvider, pytest.param(EssentiaFeatureProvider, marks=needs_essentia)])
def test_provider_describes_a_club_track(provider, club_track):
    track = provider().analyze(club_track)
    assert track.path == club_track
    assert track.bpm == pytest.approx(128, rel=2e-4)
    assert track.drops == [pytest.approx(32 * BAR, abs=0.1)]
    assert track.breakdowns == [pytest.approx(24 * BAR, abs=0.1)]
    assert track.intro_end == pytest.approx(8 * BAR, abs=0.1)
    assert track.outro_start == pytest.approx(48 * BAR, abs=0.1)
    assert track.beat_offset is not None and track.loudness < 0 and track.energy > 0
    assert track.analyzer == provider.analyzer
    assert 0 <= track.key_confidence <= 1


def chord(root, minor):
    """Chroma of a key's scale with its triad emphasized."""
    chroma = np.full(12, 0.05)
    for step in (0, 2, 3, 5, 7, 8, 10) if minor else (0, 2, 4, 5, 7, 9, 11):
        chroma[(root + step) % 12] = 0.5
    for step, weight in ((0, 0.9), (3 if minor else 4, 0.8), (7, 1.0)):   # The fifth is the loudest
        chroma[(root + step) % 12] = weight
    return chroma


@pytest.mark.parametrize("root,name", [(0, "C"), (9, "A"), (6, "F#")])
@pytest.mark.parametrize("mode", ["major", "minor"])
def test_key_is_not_just_the_loudest_note(root, name, mode):
    key, found_mode, confidence = estimate_key(chord(root, mode == "minor"))
    assert (key, found_mode) == (name, mode)
    assert confidence > 0.3


def test_noise_has_no_certain_key():
    assert estimate_key(np.ones(12))[2] < 0.1


def test_librosa_accepts_essentia_results_but_not_the_reverse():
    librosa, essentia = LibrosaFeatureProvider, EssentiaFeatureProvider
    assert librosa.accepts(librosa.analyzer) and librosa.accepts(essentia.analyzer)
    assert essentia.accepts(essentia.analyzer) and not essentia.accepts(librosa.analyzer)
    assert not librosa.accepts(None) and not essentia.accepts("essentia-0")


def test_falling_back_to_librosa_is_announced(monkeypatch, capsys):
    monkeypatch.setattr(EssentiaFeatureProvider, "is_available", staticmethod(lambda: False))
    assert isinstance(get_provider(), LibrosaFeatureProvider)
    assert "Essentia is not installed" in capsys.readouterr().out
    assert isinstance(get_provider(prefer_essentia=False), LibrosaFeatureProvider)
    assert capsys.readouterr().out == ""
