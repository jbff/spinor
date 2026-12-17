"""Where tracks are joined and how the overlap is mixed."""

import numpy as np
import pytest

from autodj import transitions as tr
from autodj.models import TrackMetadata
from tests.synth import SR, song

BEAT = 0.5   # 120 BPM
BAR = 4 * BEAT


def track(**kw):
    values = dict(path="t.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=list(np.arange(0.0, 300.0, 8 * BAR)),
                  duration=300.0, music_start=0.0, music_end=299.0, beat_offset=0.0, intro_end=32.0,
                  outro_start=256.0, breakdowns=[], drops=[])
    return TrackMetadata(**{**values, **kw})


@pytest.mark.parametrize("bpm,master,rate", [
    (120, 126, 1.05), (126, 120, 120 / 126), (120.05, 120, 1.0),   # 0.04% off: not worth a stretch
    (64, 128, 1.0), (170, 87, 174 / 170), (0, 120, None), (100, 120, None),
])
def test_tempo_rate(bpm, master, rate):
    assert tr.tempo_rate(bpm, master) == (None if rate is None else pytest.approx(rate))


def test_fade_ends_where_the_main_part_starts():
    assert tr.mix_in(track(), fade=8.0) == pytest.approx(24.0)


def test_without_an_intro_the_track_starts_on_its_first_bar():
    t = track(intro_end=0.3, beat_offset=0.3, music_start=0.25)
    assert tr.mix_in(t, fade=8.0) == pytest.approx(0.3)


def test_leading_silence_is_skipped():
    t = track(beat_offset=0.1, music_start=5.0, intro_end=0.1)
    start = tr.mix_in(t, fade=8.0)
    assert 5.0 - BEAT <= start < 5.0 + BAR
    assert (start - 0.1) % BAR == pytest.approx(0, abs=1e-6)


def test_a_fade_of_odd_length_still_ends_on_a_bar():
    start = tr.mix_in(track(intro_end=0.0), fade=3.0)
    assert (start + 3.0) % BAR == pytest.approx(0, abs=1e-6)


def test_an_intro_that_takes_half_the_track_is_not_skipped():
    assert tr.mix_in(track(intro_end=200.0), fade=8.0) == pytest.approx(0.0)


def test_mix_in_without_a_beat_grid():
    assert tr.mix_in(track(beat_offset=None, intro_end=None, music_start=1.5), fade=8.0) == 1.5
    old_row = track(beat_offset=None, intro_end=None, music_start=None, music_end=None, duration=None)
    assert tr.mix_in(old_row, fade=8.0) == 0.0


def test_leaves_at_the_last_late_breakdown():
    assert tr.mix_out(track(breakdowns=[60.0, 192.0], drops=[92.0, 224.0]), 300.0) == ("breakdown", 192.0)


def test_leaves_at_the_outro_without_a_late_breakdown():
    assert tr.mix_out(track(breakdowns=[60.0], drops=[92.0, 250.0]), 300.0) == ("outro", 256.0)


def test_never_leaves_at_a_drop():
    kind, point = tr.mix_out(track(drops=[240.0], outro_start=None), 300.0)
    assert kind == "phrase" and point == 288.0


def test_an_early_outro_is_a_detection_error():
    assert tr.mix_out(track(outro_start=100.0), 300.0) == ("phrase", 288.0)


def test_mix_out_without_structure():
    bare = track(cue_points=[], outro_start=None, music_end=None, beat_offset=None, duration=None)
    assert tr.mix_out(bare, 180.0) == ("end", 180.0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def band(x, low, high):
    """RMS of one frequency band."""
    spectrum = np.fft.rfft(x[:, 0])
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spectrum[(f < low) | (f > high)] = 0
    return rms(np.fft.irfft(spectrum, len(x)))


def tone(freq, seconds, amplitude=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return np.repeat((np.sin(2 * np.pi * freq * t) * amplitude)[:, None], 2, axis=1).astype(np.float32)


def noise(seconds, seed):
    return np.random.default_rng(seed).normal(0, 0.1, (int(seconds * SR), 2)).astype(np.float32)


@pytest.mark.parametrize("use_eq", [True, False])
def test_crossfade_keeps_its_level(use_eq):
    mixed = tr.crossfade(noise(8, 1), noise(8, 2), BEAT, use_eq)
    assert len(mixed) == 8 * SR
    levels = [20 * np.log10(rms(mixed[i:i + SR // 2]) / 0.1) for i in range(0, 8 * SR, SR // 2)]
    assert min(levels) > -1 and max(levels) < 1


@pytest.mark.parametrize("use_eq", [True, False])
def test_crossfade_joins_both_tracks_without_a_jump(use_eq):
    a, b = tone(300, 8), tone(500, 8)
    mixed = tr.crossfade(a, b, BEAT, use_eq)
    assert np.allclose(mixed[:20], a[:20], atol=0.01)
    assert np.allclose(mixed[-20:], b[-20:], atol=0.01)


def test_only_one_bass_plays_at_a_time():
    a, b = tone(55, 8), tone(70, 8)
    mixed = tr.crossfade(a, b, BEAT, True)
    for i in range(16):
        part = mixed[int(i * BEAT * SR):int((i + 1) * BEAT * SR)]
        levels = sorted((band(part, 50, 60), band(part, 65, 75)))
        if i == 8:
            continue   # The beat of the swap
        assert levels[0] < levels[1] * 0.3, i


def test_incoming_highs_are_heard_before_the_middle():
    mixed = tr.crossfade(noise(8, 1) * 0, tone(3000, 8), BEAT, True)
    quarter = mixed[int(1.75 * SR):int(2.25 * SR)]
    assert 20 * np.log10(band(quarter, 2900, 3100) / rms(tone(3000, 1))) > -10


def test_outgoing_bass_stays_until_the_new_bass_enters():
    a = tone(55, 8)
    b = np.concatenate([tone(70, 6) * 0, tone(70, 2)])
    mixed = tr.crossfade(a, b, BEAT, True)
    for i in range(12):
        assert band(mixed[int(i * BEAT * SR):int((i + 1) * BEAT * SR)], 40, 100) > 0.15, i
    assert band(mixed[-SR // 2:], 50, 60) < 0.03


def test_incoming_bass_fills_in_if_the_outgoing_has_none():
    mixed = tr.crossfade(tone(3000, 8), tone(70, 8), BEAT, True)
    assert band(mixed[SR:SR * 2], 60, 80) > 0.15


@pytest.mark.parametrize("shift_ms", [-30, -7, 0, 12, 35])
def test_find_shift_measures_the_offset_of_the_kicks(shift_ms):
    a = song([(4, "khb")], 120)
    offset = int(shift_ms / 1000 * SR)
    pad = int(0.1 * SR)
    b = song([(5, "kh")], 120, offset=0.1 + shift_ms / 1000, pitch=300)
    assert tr.find_shift(a, b, pad, limit=0.045) == pytest.approx(offset, abs=0.004 * SR)


def test_find_shift_leaves_unrelated_audio_alone():
    assert tr.find_shift(tone(300, 8), tone(500, 9), int(0.1 * SR), limit=0.045) == 0
    assert tr.find_shift(tone(300, 8) * 0, tone(500, 9) * 0, int(0.1 * SR), limit=0.045) == 0


def test_outgoing_track_holds_on_over_a_quiet_intro():
    old, quiet, main = noise(8, 1), noise(8, 2) * 0.25, noise(16, 3)
    mixed = tr.crossfade(old, quiet, BEAT, True, main)
    assert 20 * np.log10(rms(mixed[5 * SR:int(5.5 * SR)]) / 0.1) > -1.5   # An even fade would be at -5
    assert np.allclose(mixed[-20:], quiet[-20:], atol=0.02)
