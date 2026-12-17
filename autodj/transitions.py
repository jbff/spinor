"""Where one track hands over to the next, and how the overlap is mixed.

A crossfade ends where the outgoing track's main part stops and the incoming
track's main part begins. The listener hears one main part after the other,
while intro and outro lie under them.
"""

import math
from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from autodj.audio import SAMPLE_RATE
from autodj.models import TrackMetadata

# Tracks further from the mix's tempo would sound wrong when stretched
MAX_STRETCH = 0.08
# Within this, tracks drift apart by less than 8 ms in 16 beats, so do not touch the audio
NEGLIGIBLE_STRETCH = 0.001

# A main part that starts later, or ends earlier, is more likely a detection error
MAX_INTRO_SHARE = 0.5
MIN_OUTRO_SHARE = 0.5
# Leave at a breakdown only if most of the track has been played
MIN_BREAKDOWN_SHARE = 0.6

# If an intro is this much (dB) quieter than what follows, the old track holds its
# level for this share of the fade, or the mix would sag before the main part
QUIET_INTRO = 5.0
HOLD_SHARE = 0.6

# Below this the two tracks' basses are swapped instead of faded
BASS_CUTOFF = 150.0
# Bass this much (dB) below a track's usual one does not carry the mix
MISSING_BASS = 9.0


def nearest_rate(bpm: float, master_bpm: float) -> float:
    """Speed change that puts a track on the beat of the mix, however large.

    Half and double tempo count as the same tempo.
    """
    return min((master_bpm * factor / bpm for factor in (0.5, 1, 2)), key=lambda r: abs(math.log(r)))


def tempo_rate(bpm: float, master_bpm: float) -> Optional[float]:
    """The nearest rate, 1.0 if the tempo already fits, or None if it is out of reach."""
    if bpm <= 0 or master_bpm <= 0:
        return None
    rate = nearest_rate(bpm, master_bpm)
    if abs(rate - 1) <= NEGLIGIBLE_STRETCH:
        return 1.0
    return rate if abs(rate - 1) <= MAX_STRETCH else None


def mix_in(track: TrackMetadata, fade: float) -> float:
    """Second at which to start a track so that a fade of this length ends on its main part."""
    music_start = track.music_start or 0.0
    if track.beat_offset is None or track.bpm <= 0:
        return music_start
    beat = 60 / track.bpm
    bar = 4 * beat
    if (track.intro_end is not None and track.intro_end - fade >= music_start - beat / 2
            and track.intro_end <= (track.duration or math.inf) * MAX_INTRO_SHARE):
        return max(0.0, track.intro_end - fade)

    def next_bar(time):
        return track.beat_offset + math.ceil((time - track.beat_offset - beat / 2) / bar) * bar

    return max(0.0, next_bar(next_bar(music_start) + fade) - fade)


def mix_out(track: TrackMetadata, duration: float) -> Tuple[str, float]:
    """Find the second at which a track has faded out.

    That is its last breakdown if it comes late enough, or else the start of
    the outro, the last phrase or the end. It is never a drop, because a fade
    there would cut off the part the music has been building up to.

    Returns:
        (reason, second)
    """
    end = track.music_end or duration
    if track.breakdowns and end * MIN_BREAKDOWN_SHARE <= track.breakdowns[-1] < end:
        return "breakdown", track.breakdowns[-1]
    if track.outro_start is not None and end * MIN_OUTRO_SHARE <= track.outro_start <= end:
        return "outro", track.outro_start
    phrases = [t for t in track.cue_points if end * MIN_OUTRO_SHARE <= t <= end]
    if phrases:
        return "phrase", phrases[-1]
    return "end", end


def _onsets(audio: np.ndarray, step: int) -> np.ndarray:
    """Rise of the level where the knock of the kick drum is, per step.

    Its boom below that swells up to 60 ms later, depending on the drum.
    """
    knock = sosfilt(butter(2, [150, 400], 'band', fs=SAMPLE_RATE, output='sos'), audio.mean(axis=1))
    count = len(knock) // step
    level = np.sqrt((knock[:count * step].reshape(count, step) ** 2).mean(axis=1))
    # A 50 Hz kick pulses every 10 ms; smooth that away to see it as one hit
    window = np.hanning(int(0.025 * SAMPLE_RATE / step))
    level = np.convolve(level, window / window.sum(), mode='same')
    return np.maximum(0, np.diff(level, prepend=level[:1]))


def find_shift(tail: np.ndarray, head: np.ndarray, pad: int, limit: float) -> int:
    """Measure how far the kicks of the incoming track are off those of the outgoing one.

    Args:
        tail: The outgoing track during the fade
        head: The incoming track, starting pad samples before the fade
        pad: Samples of head before the fade
        limit: Largest offset to look for, in seconds

    Returns:
        Samples by which the incoming track is late; 0 if the two do not match clearly
    """
    step = 32
    reach = min(int(limit * SAMPLE_RATE), pad) // step
    a = _onsets(tail, step)
    b = _onsets(head, step)
    start = pad // step
    length = min(len(a), len(b) - start - reach)
    if length <= 0:
        return 0
    a = a[:length]
    scores = []
    for lag in range(-reach, reach + 1):
        part = b[start + lag:start + lag + length]
        scale = np.sqrt((a @ a) * (part @ part))
        scores.append(a @ part / scale if scale > 1e-9 else 0.0)
    best = int(np.argmax(scores))
    # Steady sounds match equally well at any offset
    if scores[best] < 0.4 or scores[best] < 1.5 * np.median(scores):
        return 0
    return (best - reach) * step


def _beat_levels(bass: np.ndarray, beat: int) -> np.ndarray:
    """Level of each beat in dB."""
    count = max(1, len(bass) // beat)
    power = (bass[:count * beat] ** 2).reshape(count, -1).mean(axis=1)
    return 10 * np.log10(power + 1e-12)


def _swap_beat(old: np.ndarray, new: np.ndarray, usual: float) -> int:
    """Choose the beat at which the new bass replaces the old one.

    That is the middle of the fade, earlier if the old track has no bass, and
    later if the new one has none yet.
    """
    middle = len(new) // 2
    for i in range(len(new) - 1):
        ready = new[i] > usual - MISSING_BASS
        old_is_gone = old[i:i + 4].max() < usual - MISSING_BASS
        if ready and (i >= middle or old_is_gone):
            return i
    return len(new) - 1


def crossfade(tail: np.ndarray, head: np.ndarray, beat: float, use_eq: bool,
              following: Optional[np.ndarray] = None) -> np.ndarray:
    """Mix the end of one track with the beginning of the next.

    Args:
        tail: The outgoing track during the fade
        head: The incoming track during the fade, of the same length
        beat: Length of a beat in seconds
        use_eq: Swap the bass on one beat instead of fading it
        following: What the incoming track plays next, to learn its usual bass level
    """
    position = np.linspace(0, np.pi / 2, len(tail), dtype=np.float32)[:, None]
    # Equal power: two different recordings add up to a constant level
    fade_out, fade_in = np.cos(position), np.sin(position)
    if following is not None and len(following):
        head_power, main_power = np.mean(head ** 2), np.mean(following ** 2)
        if head_power < main_power * 10 ** (-QUIET_INTRO / 10):
            held = np.maximum(0, position - HOLD_SHARE * np.pi / 2) / (1 - HOLD_SHARE)
            fade_out = np.cos(held)
    step = int(beat * SAMPLE_RATE)
    if not use_eq or len(tail) < 4 * step:
        return tail * fade_out + head * fade_in

    # Filtering both ways leaves the phase alone, so the bands add up to the original
    low_pass = butter(4, BASS_CUTOFF, 'low', fs=SAMPLE_RATE, output='sos')
    old_bass = sosfiltfilt(low_pass, tail, axis=0).astype(np.float32)
    new_bass = sosfiltfilt(low_pass, head, axis=0).astype(np.float32)
    levels = _beat_levels(new_bass, step)
    usual = np.percentile(levels, 90)
    if following is not None and len(following) >= 4 * step:
        usual = max(usual, np.percentile(_beat_levels(sosfilt(low_pass, following, axis=0), step), 75))
    swap = _swap_beat(_beat_levels(old_bass, step), levels, usual)

    # The kicks of both tracks coincide, so their levels add up directly, not by power
    progress = np.clip((np.arange(len(tail)) - swap * step) / step, 0, 1).astype(np.float32)[:, None]
    new_share = np.sin(progress * np.pi / 2) ** 2
    return ((tail - old_bass) * fade_out + (head - new_bass) * fade_in
            + old_bass * (1 - new_share) + new_bass * new_share)
