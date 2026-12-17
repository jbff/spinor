"""Musical structure from audio and a rough list of beats.

A beat tracker reports tempo and beats only approximately, and often follows
the off-beat hi-hats. Dance music keeps one tempo, so this module fits a single
grid to the whole track, puts it on the kick drum, finds the bars, and then
describes the arrangement bar by bar.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d

from autodj.audio import SAMPLE_RATE, loudness

BEATS_PER_BAR = 4
BARS_PER_PHRASE = 8

# Short-time spectrum: power in six bands, about every 6 ms
WINDOW = 1024
HOP = 256
FRAME_RATE = SAMPLE_RATE / HOP
BANDS = [(20, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 6000), (6000, 16000)]

# Peak-to-mean ratio of the beat-folded onsets. Steady dance music reaches 3.5
# or more; live recordings and music without a beat stay below 2.
MIN_GRID_STRENGTH = 2.5
# Mean log-power rise per frame. Music has 1 to 2; below this nothing really starts.
MIN_ONSET_ACTIVITY = 0.3

# A bar belongs to the main part if its level and its bass come this close (dB)
# to those of the track's fuller bars
MAX_LEVEL_DROP = 5.0
MAX_BASS_DROP = 7.0
# Shorter passages are fills, not sections
MIN_SECTION_BARS = 4

PROFILE_POINTS = 100


@dataclass
class Analysis:
    """What the audio itself says about a track; all times in seconds."""

    bpm: float
    duration: float
    music_start: float            # Where the audio becomes and stays audible
    music_end: float
    energy: float                 # How busy the music is, whatever its loudness
    energy_profile: List[float]   # Level over time
    loudness: Optional[float] = None
    beat_offset: Optional[float] = None   # A downbeat; None without a steady beat
    cue_points: List[float] = field(default_factory=list)
    drops: List[float] = field(default_factory=list)
    breakdowns: List[float] = field(default_factory=list)
    intro_end: Optional[float] = None
    outro_start: Optional[float] = None


def band_power(mono: np.ndarray) -> np.ndarray:
    """Power per frame and band. Frame i is centred on sample i * HOP."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(mono, WINDOW // 2), WINDOW)[::HOP]
    window = np.hanning(WINDOW).astype(np.float32)
    frequencies = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    masks = [(frequencies >= low) & (frequencies < high) for low, high in BANDS]
    result = np.empty((len(frames), len(BANDS)))
    for i in range(0, len(frames), 4096):
        power = np.abs(np.fft.rfft(frames[i:i + 4096] * window, axis=1)) ** 2
        for band, mask in enumerate(masks):
            result[i:i + 4096, band] = power[:, mask].sum(axis=1)
    return result / (WINDOW ** 2 / 8)


def _rise(values: np.ndarray, frames: int) -> np.ndarray:
    """Increase across a span of frames, at the middle of the span."""
    result = np.zeros_like(values)
    half = frames // 2
    result[half:len(values) - half] = np.maximum(0, values[frames:] - values[:-frames])
    return result


def _fold(onsets: np.ndarray, times: np.ndarray, period: float, bins: int, smooth: float) -> np.ndarray:
    """Onset strength by position within the beat."""
    position = (times / period % 1 * bins).astype(int) % bins
    return gaussian_filter1d(np.bincount(position, onsets, bins), smooth, mode='wrap')


def _fit_period(onsets: np.ndarray, times: np.ndarray, guess: float):
    """Beat period that makes the onsets of the whole track coincide, and how well they do."""
    def strength(period, bins, smooth):
        folded = _fold(onsets, times, period, bins, smooth)
        return folded.max() / max(folded.mean(), 1e-12)

    # One step moves the end of the track by 8 ms against its beginning
    step = 0.008 / max(times[-1], 1.0)
    coarse = guess * (1 + np.arange(-0.015, 0.015, step))
    best = coarse[np.argmax([strength(p, 64, 1.2) for p in coarse])]
    fine = best * (1 + np.linspace(-step, step, 17))
    scores = [strength(p, 128, 2.0) for p in fine]
    return float(fine[np.argmax(scores)]), float(max(scores))


def _fit_beats(power: np.ndarray, beat_times: np.ndarray):
    """Fit (period, time of a kick, strength), or None without usable beats."""
    intervals = np.diff(beat_times)
    if len(intervals) < 8 or len(power) < 8 * FRAME_RATE:
        return None
    typical = np.median(intervals)
    guess = intervals[np.abs(intervals / typical - 1) < 0.05].mean()

    times = np.arange(len(power)) / FRAME_RATE
    rises = _rise(np.log1p(10 * power / (power.mean(axis=0) + 1e-12)), 4)
    onsets = rises @ np.array([3, 1, 1, 1, 1, 1])
    onsets = np.maximum(0, onsets - uniform_filter1d(onsets, int(FRAME_RATE)))
    used = onsets > 0
    if not used.any() or rises.mean(axis=0).sum() < MIN_ONSET_ACTIVITY:
        return None
    period, strength = _fit_period(onsets[used], times[used], guess)

    # The kick is where the bass gets louder and starts, the knock of the drum
    # sounds above it, and everything else starts too. Hats miss the first
    # three, an off-beat bass line the knock.
    total = rises.sum(axis=1)
    evidence = np.ones(256)
    for signal in (_rise(np.sqrt(power[:, 0]), 6), rises[:, 0], _rise(np.sqrt(power[:, 1]), 4), total):
        # Smoothed widely, because the parts of one hit peak at slightly different times
        folded = _fold(signal, times, period, 256, 9.0)
        evidence *= folded / max(folded.max(), 1e-12)
    around = (np.argmax(evidence) + np.arange(-20, 21)) % 256
    kick = around[np.argmax(_fold(total, times, period, 256, 3.0)[around])]
    return period, float((kick + 0.5) / 256 * period), strength


def _mean_between(power: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean power between consecutive edges (seconds)."""
    # Start two frames early, because the window smears a hit that far ahead
    frames = np.clip(np.round(edges * FRAME_RATE).astype(int) - 2, 0, len(power))
    total = np.vstack([np.zeros(power.shape[1]), np.cumsum(power, axis=0)])
    return (total[frames[1:]] - total[frames[:-1]]) / np.maximum(1, np.diff(frames))[:, None]


def _changes(beats: np.ndarray) -> np.ndarray:
    """How much the arrangement changes at each beat, abruptly and for good."""
    level = 10 * np.log10(beats + beats.mean(axis=0) * 1e-3 + 1e-12)
    total = np.vstack([np.zeros(level.shape[1]), np.cumsum(level, axis=0)])

    def step(width):
        i = np.arange(width, len(level) - width)
        result = np.zeros_like(level)
        result[i] = (total[i + width] - 2 * total[i] + total[i - width]) / width
        return result

    return np.maximum(0, step(BEATS_PER_BAR) * step(1)).mean(axis=1)


def _find_bars(beats: np.ndarray):
    """Index of the first downbeat, and of the first phrase in bars after it."""
    changes = _changes(beats)
    index = np.arange(len(changes))
    downbeat = int(np.bincount(index % BEATS_PER_BAR, changes, BEATS_PER_BAR).argmax())
    by_bar = changes[downbeat::BEATS_PER_BAR]
    phrase = int(np.bincount(np.arange(len(by_bar)) % BARS_PER_PHRASE, by_bar, BARS_PER_PHRASE).argmax())
    return downbeat, phrase


def _find_sections(bars: np.ndarray) -> list:
    """Split bars into (is main part, first bar, bar after the last)."""
    level = 10 * np.log10(bars.sum(axis=1) + 1e-9)
    bass = 10 * np.log10(bars[:, 0] + 1e-9)
    main = ((level > np.percentile(level, 75) - MAX_LEVEL_DROP)
            & (bass > np.percentile(bass, 75) - MAX_BASS_DROP))
    main = median_filter(main.astype(int), 5, mode='nearest')
    edges = [0, *(np.flatnonzero(np.diff(main)) + 1), len(main)]
    return [(bool(main[a]), int(a), int(b)) for a, b in zip(edges, edges[1:])]


def _audible_range(power: np.ndarray, duration: float):
    """First and last second that is not (nearly) silent."""
    level = power.sum(axis=1)
    audible = np.flatnonzero(level > level.mean() * 10 ** (-45 / 10))
    if not len(audible) or level.mean() <= 0:
        return 0.0, duration
    return audible[0] / FRAME_RATE, min(duration, (audible[-1] + 1) / FRAME_RATE)


def _busyness(power: np.ndarray) -> float:
    """Average rate at which the bands get louder, relative to the track's level."""
    level = power.sum(axis=1)
    loud = level[level > level.mean() / 10]
    if not len(loud) or loud.mean() <= 0:
        return 0.0
    return float(_rise(np.sqrt(power / loud.mean()), 4).mean(axis=0).sum() * FRAME_RATE / 4)


def analyze(audio: np.ndarray, beat_times, bpm: float) -> Analysis:
    """Describe a track.

    Args:
        audio: Samples as returned by autodj.audio.load
        beat_times: Beats in seconds from any beat tracker
        bpm: The tracker's tempo, kept if there is no steady beat
    """
    power = band_power(audio.mean(axis=1))
    duration = len(audio) / SAMPLE_RATE
    music_start, music_end = _audible_range(power, duration)
    blocks = np.array_split(power.sum(axis=1), PROFILE_POINTS)
    result = Analysis(
        bpm=float(bpm), duration=duration, music_start=music_start, music_end=music_end,
        energy=_busyness(power),
        energy_profile=[float(np.sqrt(b.mean())) if len(b) else 0.0 for b in blocks],
        loudness=loudness(audio),
    )

    fit = _fit_beats(power, np.asarray(beat_times, dtype=float))
    if fit is None or fit[2] < MIN_GRID_STRENGTH:
        return result
    period, kick, _ = fit
    result.bpm = 60 / period

    beat_count = int((duration - kick) / period)
    beats = _mean_between(power, kick + np.arange(beat_count + 1) * period)
    if len(beats) < 4 * BEATS_PER_BAR:
        return result
    downbeat, phrase = _find_bars(beats)
    result.beat_offset = kick + downbeat * period
    bar = BEATS_PER_BAR * period
    result.cue_points = np.arange(result.beat_offset + phrase * bar, music_end, BARS_PER_PHRASE * bar).tolist()

    bar_count = (len(beats) - downbeat) // BEATS_PER_BAR
    bars = beats[downbeat:downbeat + bar_count * BEATS_PER_BAR].reshape(bar_count, BEATS_PER_BAR, -1).mean(axis=1)
    sections = _find_sections(bars)
    long_parts = [(a, b) for main, a, b in sections if main and b - a >= MIN_SECTION_BARS]
    if not long_parts:
        return result

    def at(index):
        return result.beat_offset + index * bar

    first, last = long_parts[0][0], long_parts[-1][1]
    result.intro_end = at(first)
    result.outro_start = min(at(last), music_end)
    for main, a, b in sections:
        if not main and b - a >= MIN_SECTION_BARS and first < a and b < last:
            result.breakdowns.append(at(a))
            result.drops.append(at(b))
    return result
