"""Synthetic dance music with a known tempo, beat phase and arrangement."""

import numpy as np
import soundfile as sf

SR = 44100


def kick():
    t = np.arange(int(0.16 * SR)) / SR
    click = np.random.default_rng(0).normal(size=len(t)) * np.exp(-t * 900) * 0.5
    return (np.sin(2 * np.pi * (50 * t + 6 * (1 - np.exp(-t * 30)))) + click) * np.exp(-t * 16) * 0.6


def hat():
    t = np.arange(int(0.05 * SR)) / SR
    noise = np.diff(np.random.default_rng(1).normal(size=len(t) + 1))
    return noise * np.exp(-t * 90) * 0.12


def song(sections, bpm=128.0, offset=0.0, pitch=220.0, gain=1.0, tail=0.0, accent=True):
    """Render sections of (bars, parts); parts is a string of k(ick) h(at) b(ass) p(ad).

    Returns stereo float audio of shape (samples, 2). The first downbeat is
    at offset seconds; tail seconds of silence follow.
    """
    beat = 60 / bpm
    bars = sum(n for n, _ in sections)
    total = int((offset + bars * 4 * beat + tail) * SR)
    y = np.zeros((total, 2))
    k, h = kick(), hat()

    def put(sound, at, left=1.0, right=1.0):
        i = int(round(at * SR))
        n = min(len(sound), total - i)
        if n > 0:
            y[i:i + n, 0] += sound[:n] * left
            y[i:i + n, 1] += sound[:n] * right

    bar = 0
    for count, parts in sections:
        start = offset + bar * 4 * beat
        stop = start + count * 4 * beat
        if 'p' in parts:
            t = np.arange(int(start * SR), min(total, int(stop * SR))) / SR
            pad = sum(np.sin(2 * np.pi * pitch * m * t) / m for m in (1, 1.5, 2, 3)) * 0.14
            y[int(start * SR):int(start * SR) + len(t), 0] += pad
            y[int(start * SR):int(start * SR) + len(t), 1] += pad * 0.7
        for b in range(count * 4):
            at = start + b * beat
            if 'k' in parts:
                put(k, at)
            if 'h' in parts:
                put(h, at + beat / 2, 1.0, 0.6)
            if 'b' in parts:
                t = np.arange(int(beat * 0.45 * SR)) / SR
                freq = 55.0 if b % 4 else 65.4
                put(np.sin(2 * np.pi * freq * t) * 0.45 * np.minimum(1, (t[-1] - t) * 200), at + beat / 2)
        bar += count
    return (y * gain).astype(np.float32)


def beats(bpm, duration, offset=0.0, jitter=0.0, seed=0):
    """Beat times as a tracker would report them."""
    t = np.arange(offset, duration, 60 / bpm)
    return t + np.random.default_rng(seed).normal(0, jitter, len(t))


def write(path, audio, sr=SR):
    sf.write(str(path), audio, sr, subtype='FLOAT' if str(path).endswith('.wav') else None)
    return str(path)
