"""Renders a sequence of tracks into one beat-matched mix."""

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator, List, NamedTuple, Optional

import numpy as np

from autodj import audio
from autodj.interfaces import AudioEngine
from autodj.models import TrackMetadata
from autodj.transitions import crossfade, find_shift, mix_in, mix_out, tempo_rate

# Tempo of the mix when no track has a detected one
DEFAULT_BPM = 120.0

# Loudness of every track in the mix, in LUFS. Current club music is at -7 to
# -10, so most tracks are turned down, which leaves room for the crossfades.
TARGET_LOUDNESS = -11.0
MAX_GAIN = 12.0   # dB

# Beats of both tracks are known to about 30 ms, so look for the rest within this
MAX_SHIFT = 0.045

# Tracks prepared in advance. A five-minute track takes 100 MB.
TRACKS_AHEAD = 3


class Part(NamedTuple):
    """The stretch of a track that is played, in seconds of the original file."""

    track: TrackMetadata
    rate: float
    start: float
    end: Optional[float]   # None: the end of the file
    lead: float            # Extra audio loaded before start, for aligning the beats
    fade: float            # Longest fade this track allows, in seconds of the mix
    on_beat: bool          # Whether it has a beat grid at the tempo of the mix
    exit_reason: str


def master_tempo(tracks: List[TrackMetadata]) -> float:
    """Tempo of the whole mix: the first one that was detected."""
    return next((t.bpm for t in tracks if t.bpm > 0), DEFAULT_BPM)


class MixEngine(AudioEngine):
    """Mixes in floating point and streams the result to the encoder."""

    def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3",
            use_eq: bool = True, crossfade_beats: int = 16) -> str:
        """
        Render a mix at the tempo of the first track.

        Files that cannot be decoded are reported and left out.

        Args:
            tracks: Tracks in playing order
            output_path: Output file; its extension sets the format
            use_eq: Swap the bass on one beat of the crossfade
            crossfade_beats: Crossfade length in beats

        Returns:
            output_path

        Raises:
            AudioError: If no track can be decoded or the output cannot be written
        """
        if not tracks:
            raise ValueError("No tracks provided for mixing.")
        if crossfade_beats < 1:
            raise ValueError(f"crossfade_beats must be at least 1, got {crossfade_beats}")
        audio.export_options(output_path)   # Complain about the extension before any work

        master_bpm = master_tempo(tracks)
        parts = [self._plan(t, master_bpm, crossfade_beats, i == 0, i == len(tracks) - 1)
                 for i, t in enumerate(tracks)]
        with audio.Export(output_path) as export:
            self._render(parts, 60 / master_bpm, crossfade_beats, use_eq, export)
            print(f"Finishing {output_path}...")
        return output_path

    def _plan(self, track: TrackMetadata, master_bpm: float, crossfade_beats: int,
              first: bool, last: bool) -> Part:
        """Decide which part of a track to play."""
        rate = tempo_rate(track.bpm, master_bpm)
        if rate is None and track.bpm > 0:
            print(f"Note: {os.path.basename(track.path)} at {track.bpm:.1f} BPM is too far from "
                  f"{master_bpm:.1f} to be stretched; it plays at its own tempo.")
        on_beat = rate is not None and track.beat_offset is not None
        rate = rate or 1.0

        length = track.music_end or track.duration
        if length is None:
            try:
                length = len(audio.load(track.path)) / audio.SAMPLE_RATE
            except audio.AudioError:
                length = 0.0   # Reported when the track is due
        # Each track needs room for two fades and something in between
        fade = min(crossfade_beats * 60 / master_bpm, 0.4 * (length - (track.music_start or 0.0)) / rate)

        start = track.music_start or 0.0 if first else mix_in(track, fade * rate)
        reason, end = mix_out(track, length)
        if last:
            reason, end = "end", track.music_end
        elif end < start + 2 * fade * rate:
            reason, end = "end", length
        lead = 0.0 if first or not on_beat else min(start, 2 * MAX_SHIFT * rate)
        return Part(track, rate, start, end, lead, fade, on_beat, reason)

    def _load(self, part: Part) -> np.ndarray:
        """Decode, stretch and level the part of a track that is played."""
        track = part.track
        samples = audio.load(track.path, part.start - part.lead, part.end, rate=part.rate)
        loudness = track.loudness if track.loudness is not None else audio.loudness(samples)
        if loudness is None:
            return samples
        gain = min(MAX_GAIN, TARGET_LOUDNESS - loudness)
        return samples * np.float32(10 ** (gain / 20))

    def _load_all(self, parts: List[Part]) -> Iterator[tuple]:
        """Yield (part, samples) in order, preparing a few tracks in parallel."""
        with ThreadPoolExecutor(TRACKS_AHEAD) as executor:
            waiting = deque()
            upcoming = iter(parts)
            try:
                while True:
                    while len(waiting) < TRACKS_AHEAD and (part := next(upcoming, None)):
                        waiting.append((part, executor.submit(self._load, part)))
                    if not waiting:
                        return
                    part, future = waiting.popleft()
                    try:
                        yield part, future.result()
                    except audio.AudioError as e:
                        print(f"Leaving out a track: {e}")
            finally:
                executor.shutdown(cancel_futures=True)

    def _render(self, parts: List[Part], beat: float, crossfade_beats: int, use_eq: bool, export: audio.Export):
        current = None   # The part that is playing, and its audio not yet written
        playing = None
        written = 0
        count = 0
        for part, samples in self._load_all(parts):
            count += 1
            if current is None:
                print(f"0:00 {os.path.basename(part.track.path)}")
                current, playing = part, samples[round(part.lead / part.rate * audio.SAMPLE_RATE):]
                continue

            pad = round(part.lead / part.rate * audio.SAMPLE_RATE)
            length = min(round(min(current.fade, part.fade) * audio.SAMPLE_RATE),
                         len(playing) // 2, (len(samples) - 2 * pad) // 2)
            tail = playing[len(playing) - length:]
            shift = 0
            if current.on_beat and part.on_beat:
                shift = find_shift(tail, samples[:length + 2 * pad], pad, MAX_SHIFT)
            incoming = samples[pad + shift:]

            export.write(playing[:len(playing) - length])
            written += len(playing) - length
            following = incoming[length:length + round(64 * beat * audio.SAMPLE_RATE)]
            export.write(crossfade(tail, incoming[:length], beat, use_eq, following))

            seconds = written / audio.SAMPLE_RATE
            beats = length / audio.SAMPLE_RATE / beat
            shortened = ", shortened" if beats < crossfade_beats - 0.5 else ""
            print(f"{int(seconds // 60)}:{int(seconds % 60):02d} {os.path.basename(part.track.path)} "
                  f"(speed {part.rate:.3f}, after the {current.exit_reason} of the last track, "
                  f"{beats:.0f} beats{shortened})")
            written += length
            current, playing = part, incoming[length:]

        if current is None:
            raise audio.AudioError("none of the tracks can be decoded")
        if current.end is not None and current.track is not parts[-1].track:
            # The tracks after this one were left out, so it stops in mid-music
            length = min(round(current.fade * audio.SAMPLE_RATE), len(playing))
            playing = playing.copy()
            playing[len(playing) - length:] *= np.linspace(1, 0, length, dtype=np.float32)[:, None]
        export.write(playing)
