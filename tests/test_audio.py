"""Decoding, loudness and export, against ffmpeg and real files."""

import os
import re
import subprocess

import numpy as np
import pytest
import soundfile as sf

from autodj import audio
from tests.synth import SR, song, write


def clicks(seconds, times):
    y = np.zeros((int(seconds * SR), 2), np.float32)
    for t in times:
        y[int(t * SR):int(t * SR) + 60] = 0.8
    return y


def first_hit(y, around, within=0.1):
    a = int((around - within) * SR)
    window = np.abs(y[max(0, a):int((around + within) * SR), 0])
    return (max(0, a) + np.argmax(window > window.max() / 2)) / SR


def test_load_returns_stereo_float_at_one_rate(tmp_path):
    path = write(tmp_path / "a.wav", np.full((48000, 1), 0.25, np.float32), 48000)
    y = audio.load(path)
    assert y.dtype == np.float32 and y.shape[1] == 2
    assert len(y) == pytest.approx(SR, abs=20)


def test_load_cuts_the_requested_part_exactly(tmp_path):
    path = write(tmp_path / "a.wav", clicks(10, [4.0]))
    y = audio.load(path, start=3.5, end=6.0)
    assert len(y) == pytest.approx(2.5 * SR, abs=2)
    assert first_hit(y, 0.5) == pytest.approx(0.5, abs=0.0005)


@pytest.mark.parametrize("rate", [0.95, 1.04])
def test_stretching_keeps_events_in_place_and_stereo_together(tmp_path, rate):
    y = clicks(20, [2, 8, 15])
    path = write(tmp_path / "a.wav", y)
    z = audio.load(path, rate=rate)
    for t in (2, 8, 15):
        assert first_hit(z, t / rate) == pytest.approx(t / rate, abs=0.004)
    assert np.allclose(z[:, 0], z[:, 1], atol=1e-3)


def test_samples_above_full_scale_survive_decoding(tmp_path):
    path = write(tmp_path / "a.wav", np.full((SR, 2), 1.5, np.float32))
    assert audio.load(path).max() == pytest.approx(1.5, abs=0.01)


def test_unreadable_file_raises_a_named_error(tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"nonsense" * 100)
    with pytest.raises(audio.AudioError, match="bad.mp3"):
        audio.load(str(bad))


@pytest.mark.parametrize("name", ["-dash.wav", "a:b%d.wav"])
def test_odd_file_names_load(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / name, np.full((SR, 2), 0.1, np.float32))
    assert len(audio.load(name)) == pytest.approx(SR, abs=2)


def test_loudness_agrees_with_ffmpeg(tmp_path):
    y = song([(4, "khb"), (4, "p"), (8, "khbp")])
    path = write(tmp_path / "a.wav", y)
    log = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    reference = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", log)[-1])
    assert audio.loudness(y) == pytest.approx(reference, abs=0.2)


def test_loudness_of_silence_is_none():
    assert audio.loudness(np.zeros((SR * 2, 2), np.float32)) is None


@pytest.mark.parametrize("name,fmt", [("m.wav", "WAV"), ("m.flac", "FLAC"), ("m.mp3", "MP3"),
                                      ("m.ogg", "OGG"), ("m.aiff", "AIFF")])
def test_export_writes_the_format_of_the_extension(tmp_path, name, fmt):
    out = str(tmp_path / name)
    with audio.Export(out) as export:
        export.write(np.full((SR, 2), 0.1, np.float32))
        export.write(np.full((SR, 2), 0.1, np.float32))
    info = sf.info(out)
    assert info.format == fmt
    assert info.duration == pytest.approx(2, abs=0.06)


def test_export_writes_m4a_and_high_bitrate_mp3(tmp_path):
    noise = np.random.default_rng(0).normal(0, 0.1, (SR * 5, 2)).astype(np.float32)
    for name, rate in (("m.mp3", 320), ("m.m4a", 200)):
        with audio.Export(str(tmp_path / name)) as export:
            export.write(noise)
        assert os.path.getsize(tmp_path / name) * 8 / 5 / 1000 > rate * 0.9


def test_unknown_extension_is_refused():
    with pytest.raises(audio.AudioError, match="xyz"):
        audio.Export("mix.xyz")


def test_failed_export_keeps_the_old_file_and_leaves_nothing_behind(tmp_path):
    out = tmp_path / "mix.mp3"
    out.write_bytes(b"precious")
    with pytest.raises(KeyboardInterrupt):
        with audio.Export(str(out)) as export:
            export.write(np.zeros((SR, 2), np.float32))
            raise KeyboardInterrupt
    assert out.read_bytes() == b"precious"
    assert os.listdir(tmp_path) == ["mix.mp3"]


def test_export_limits_peaks_without_clipping(tmp_path):
    t = np.arange(SR * 2) / SR
    loud = np.repeat((1.6 * np.sin(2 * np.pi * 440 * t))[:, None], 2, axis=1).astype(np.float32)
    with audio.Export(str(tmp_path / "m.wav")) as export:
        export.write(loud)
    y, _ = sf.read(str(tmp_path / "m.wav"))
    assert 0.6 < np.abs(y).max() <= 0.9
    middle = y[SR // 2:SR, 0] * np.hanning(SR - SR // 2)
    spectrum = np.abs(np.fft.rfft(middle))
    third = spectrum[int(1320 * len(middle) / SR) - 5:][:10].max()
    assert third < spectrum.max() / 100   # clipping would add a strong third harmonic
