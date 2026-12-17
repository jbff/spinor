"""Rendered mixes, measured."""

import os
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from autodj import audio
from autodj.analysis import analyze
from autodj.engines.mix_engine import TARGET_LOUDNESS, MixEngine
from autodj.models import TrackMetadata
from tests.synth import SR, beats, kick, song, write

CLUB = [(8, "kh"), (12, "khbp"), (4, "p"), (12, "khbp"), (8, "kh")]


@pytest.fixture(scope="module")
def make(tmp_path_factory):
    folder = tmp_path_factory.mktemp("music")

    def build(name, bpm, sections=CLUB, sr=SR, gain=1.0, **kw):
        y = song(sections, bpm, gain=gain, **kw)
        path = str(folder / f"{name}.wav")
        if sr != SR:
            import librosa
            y_out = librosa.resample(y.T, orig_sr=SR, target_sr=sr).T
            write(path, y_out, sr)
        else:
            write(path, y)
        result = analyze(y, beats(bpm, len(y) / SR, kw.get("offset", 0.0)), bpm)
        return TrackMetadata(path=path, key="C", **vars(result))
    return build


@pytest.fixture(scope="module")
def club(make):
    return [make("a", 128.0, offset=0.21), make("b", 124.0, offset=0.05, pitch=330.0, gain=0.4),
            make("c", 130.0, offset=0.4, pitch=275.0, sr=48000)]


def render(tracks, tmp_path, **kw):
    out = str(tmp_path / "mix.wav")
    assert MixEngine().mix(tracks, out, **kw) == out
    y, sr = sf.read(out, dtype="float32")
    assert sr == SR
    return y


def kick_times(y):
    """Times at which the kick's attack occurs."""
    from scipy.signal import correlate, find_peaks
    pattern = kick()[:3000]
    match = correlate(y.mean(axis=1), pattern, mode="valid") / np.sum(pattern ** 2)
    peaks, _ = find_peaks(match, height=match.max() * 0.35, distance=int(0.1 * SR))
    return peaks / SR


@pytest.mark.parametrize("use_eq", [True, False])
def test_beats_line_up_through_every_transition(club, tmp_path, use_eq):
    times = kick_times(render(club, tmp_path, use_eq=use_eq))
    beat = 60 / club[0].bpm
    gaps = np.diff(times)
    steady = gaps[gaps < 1.5 * beat]
    assert len(steady) > 150
    # Two kicks that miss each other would show up as a short gap
    assert np.abs(steady - beat).max() < 0.012
    # Whole beats even across the breakdowns
    assert np.abs((times[0] - times) / beat - np.round((times[0] - times) / beat)).max() < 0.06


def test_bars_line_up(make, tmp_path):
    tracks = [make("x", 128.0, offset=0.1), make("y", 128.0, offset=0.9)]
    y = render(tracks, tmp_path)
    # The kicks of b start again exactly where its main part starts, on a bar of a
    bar = 4 * 60 / 128
    total = len(y) / SR
    b_end = tracks[1].music_end
    a_start_of_b = total - (b_end - tracks[1].beat_offset)
    position = (a_start_of_b - (tracks[0].beat_offset - tracks[0].music_start)) / bar
    assert abs(position - round(position)) < 0.05


def test_tracks_play_at_one_loudness_and_below_full_scale(club, tmp_path):
    y = render(club, tmp_path)
    third = len(y) // 3
    levels = [audio.loudness(part) for part in (y[:third // 2], y[third:2 * third], y[-third // 2:])]
    assert max(levels) - min(levels) < 2.5
    assert abs(audio.loudness(y) - TARGET_LOUDNESS) < 1.5
    assert np.abs(y).max() <= audio.PEAK_LIMIT + 0.01


def test_no_gap_or_silence_in_the_mix(club, tmp_path):
    y = render(club, tmp_path)
    blocks = np.sqrt((y[:len(y) // 4410 * 4410] ** 2).reshape(-1, 4410 * 2).mean(axis=1))
    silent = blocks < 0.003
    assert not any(silent[i:i + 5].all() for i in range(len(silent) - 5))


def test_opener_plays_from_the_start_and_silence_is_trimmed(make, tmp_path):
    t = make("s", 128.0, [(16, "khb")], offset=3.0, tail=6.0)
    y = render([t], tmp_path)
    assert len(y) / SR == pytest.approx(16 * 4 * 60 / 128, abs=1.0)
    assert kick_times(y)[0] < 0.1


def test_untouched_tempo_is_not_stretched(make, tmp_path, monkeypatch):
    rates = []
    real = audio.load
    monkeypatch.setattr(audio, "load", lambda *a, **k: rates.append(k.get("rate", 1.0)) or real(*a, **k))
    tracks = [make("p", 128.0), make("q", 128.05), make("r", 126.0)]
    render(tracks, tmp_path)
    assert sorted(rates) == [1.0, 1.0, pytest.approx(128 / 126, rel=1e-3)]


def test_tempo_out_of_reach_plays_at_its_own_speed(make, tmp_path, capsys):
    tracks = [make("u", 128.0), make("v", 100.0)]
    y = render(tracks, tmp_path)
    assert "100.0 BPM is too far from 128.0" in capsys.readouterr().out
    late = kick_times(y[-int(10 * SR):])
    assert np.median(np.diff(late)) == pytest.approx(0.6, abs=0.01)


def test_damaged_file_is_left_out(club, tmp_path, capsys):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"x" * 5000)
    complete = len(render([club[0], club[2]], tmp_path))
    with_bad = len(render([club[0], replace(club[1], path=str(bad)), club[2]], tmp_path))
    assert with_bad == pytest.approx(complete, abs=SR // 10)
    assert "bad.mp3" in capsys.readouterr().out


@pytest.mark.parametrize("position", [0, 2])
def test_damaged_first_or_last_file(club, tmp_path, position):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"x" * 5000)
    tracks = list(club)
    tracks[position] = replace(tracks[position], path=str(bad))
    y = render(tracks, tmp_path)
    assert len(y) > 60 * SR
    assert np.abs(y[-200:]).max() < 0.2


def test_only_damaged_files_is_an_error_and_writes_nothing(club, tmp_path):
    with pytest.raises(audio.AudioError):
        MixEngine().mix([replace(club[0], path="/nope.mp3")], str(tmp_path / "m.wav"))
    assert os.listdir(tmp_path) == []


def test_long_fade_on_short_tracks_is_shortened(make, tmp_path, capsys):
    tracks = [make("k", 128.0, [(12, "khb")]), make("l", 128.0, [(12, "khb")])]
    y = render(tracks, tmp_path, crossfade_beats=128)
    assert len(y) / SR > 12 * 4 * 60 / 128 * 1.4
    assert "shortened" in capsys.readouterr().out


def test_tracks_without_analysis_still_mix(club, tmp_path):
    """Rows from an old database, or tempo 0."""
    old = [TrackMetadata(path=t.path, bpm=b, key="C", energy_profile=[], cue_points=[])
           for t, b in zip(club, (0.0, 124.0, 130.0))]
    assert len(render(old, tmp_path)) > 150 * SR


def test_no_tracks():
    with pytest.raises(ValueError, match="No tracks"):
        MixEngine().mix([])


def test_caller_metadata_is_untouched(club, tmp_path):
    before = [replace(t) for t in club]
    render(club[:2], tmp_path)
    assert club == before
