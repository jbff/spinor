"""Chooses the tracks of a mix and their order."""

import os
import random
import re
import unicodedata
from typing import TYPE_CHECKING, Iterable, List, Optional, Union

import numpy as np

from autodj.energy_arc import EnergyArc
from autodj.harmonic import ConfidenceWeightedKeyMatcher, canonical_key
from autodj.models import MixStyle, TrackMetadata
from autodj.transitions import nearest_rate

if TYPE_CHECKING:
    from autodj.database import Database

# Tracks are picked within this much of the mix's tempo, if there are any
MAX_TEMPO_CHANGE = 0.06

# The opener sets the tempo of the mix, so its own must be known this well
MIN_OPENER_CONFIDENCE = 0.7

# Score lost per 1% of tempo change, and per step on the Camelot wheel
TEMPO_PENALTY = 0.03
KEY_PENALTY = 0.03

# With a random generator, candidates this close to the best score share the chance
RANDOM_MARGIN = 0.05

# Candidates shown per step in the selection log
MAX_LOGGED_CANDIDATES = 5

TRACK_NUMBER = re.compile(r"^(\d{1,2}[-.]\d{2}|[0-3]?\d)([\s._-]+)(?=\S)")
BRACKETS = re.compile(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}")
VERSION_SUFFIX = re.compile(r"\s[-–]\s[^-–]*\b(re)?(mix|edit|version|dub|live|master(ed)?)\b.*$", re.IGNORECASE)


def get_avg_energy(track: TrackMetadata) -> float:
    """Energy of a track; the average level if it was analyzed without one."""
    if track.energy is not None:
        return track.energy
    if track.energy_profile:
        return sum(track.energy_profile) / len(track.energy_profile)
    return 0.5


def song_title(path: str) -> str:
    """Title of a file without track number and version, to recognize versions of a song."""
    name = unicodedata.normalize('NFC', os.path.splitext(os.path.basename(path))[0])
    plain = VERSION_SUFFIX.sub('', BRACKETS.sub(' ', TRACK_NUMBER.sub('', name)))
    words = re.findall(r"\w+", plain.casefold()) or re.findall(r"\w+", name.casefold())
    return ' '.join(words) or name


def describe(track: TrackMetadata) -> str:
    """Tempo, key and energy of a track for log output."""
    return (f"{track.bpm:.1f} BPM, Key: {canonical_key(track.key, track.key_mode)}, "
            f"Energy: {get_avg_energy(track):.2f}")


class Spinner:
    """Selects and orders tracks for a mix."""

    def __init__(self, tracks: List[TrackMetadata], style: Union[MixStyle, str, None] = MixStyle.JOURNEY,
                 rng: Optional[random.Random] = None):
        """Create a Spinner.

        Args:
            tracks: Tracks to choose from
            style: Mix style or its name; None means contextual
            rng: Varies the choice among nearly equal tracks (default: always the best)
        """
        if isinstance(tracks, (str, os.PathLike)):
            raise TypeError(f"tracks must be a list of TrackMetadata, not a path: {tracks!r}")
        self.tracks = list(tracks)
        for track in self.tracks:
            if not isinstance(track, TrackMetadata):
                raise TypeError(f"tracks must contain TrackMetadata, got {type(track).__name__}")
        self.style = MixStyle.CONTEXTUAL if style is None else MixStyle(style)
        self.rng = rng
        self.key_matcher = ConfidenceWeightedKeyMatcher()

        # Energy and danceability have no fixed scale, so judge them against this library.
        # The percentiles keep a single extreme track from setting it.
        self._energy_range = self._range_of([get_avg_energy(t) for t in self.tracks])
        self._dance_range = self._range_of([t.danceability for t in self.tracks if t.danceability is not None])

    @staticmethod
    def _range_of(values: List[float]) -> tuple:
        return tuple(np.percentile(values, [5, 95])) if values else (0.0, 1.0)

    @classmethod
    def from_database(cls, db: 'Database', style: Union[MixStyle, str, None] = MixStyle.JOURNEY,
                      skip_missing: bool = False, max_minutes: Optional[float] = None,
                      rng: Optional[random.Random] = None) -> 'Spinner':
        """Create a Spinner from the usable tracks of a database.

        Args:
            db: Database to load tracks from
            style: Mix style
            skip_missing: Leave out tracks whose file no longer exists
            max_minutes: Leave out longer files, such as recorded DJ sets
            rng: See __init__
        """
        tracks = []
        seen = set()
        without_bpm = too_long = 0
        for track in db.load_tracks():
            real_path = os.path.realpath(track.path)
            if real_path in seen:
                continue
            seen.add(real_path)
            if track.bpm <= 0:
                without_bpm += 1
            elif max_minutes and (track.duration or 0) > max_minutes * 60:
                too_long += 1
            elif skip_missing and not os.path.exists(track.path):
                print(f"Skipping missing file: {track.path}")
            else:
                tracks.append(track)
        for count, reason in ((without_bpm, "without a detected BPM"),
                              (too_long, f"longer than {max_minutes:g} minutes" if max_minutes else "")):
            if count:
                print(f"Skipping {count} track{'s' if count != 1 else ''} {reason}")
        return cls(tracks, style=style, rng=rng)

    @classmethod
    def from_tracks(cls, tracks: List[TrackMetadata],
                    style: Union[MixStyle, str, None] = MixStyle.JOURNEY) -> 'Spinner':
        """Create a Spinner from a list of tracks."""
        return cls(tracks, style=style)

    def find_track(self, path: str) -> Optional[TrackMetadata]:
        """Find a track by path, however the path is spelled."""
        real_path = os.path.realpath(path)
        return next((t for t in self.tracks if os.path.realpath(t.path) == real_path), None)

    def _relative_energy(self, track: TrackMetadata) -> float:
        """Energy on a 0..1 scale across this library."""
        low, high = self._energy_range
        energy = get_avg_energy(track)
        if high - low > 1e-9:
            energy = (energy - low) / (high - low)
        return min(1.0, max(0.0, energy))

    def _choose(self, scored: List[tuple]) -> TrackMetadata:
        """Take the best of (score, track) pairs, or one that is nearly as good."""
        best = max(score for score, _ in scored)
        if self.rng is None:
            return next(track for score, track in scored if score == best)
        return self.rng.choice([track for score, track in scored if score >= best - RANDOM_MARGIN])

    def pick_first_track(self, count: int = 1) -> Optional[TrackMetadata]:
        """Select the first track.

        The whole mix plays at its tempo, so the tempo must be certain, and the
        more tracks share it the better. Its energy is where the journey starts,
        or for the contextual style the median of the library.

        Args:
            count: Number of tracks in the mix
        """
        if not self.tracks:
            return None

        certain = [t for t in self.tracks if t.bpm_confidence is None or t.bpm_confidence >= MIN_OPENER_CONFIDENCE]
        openers = certain or self.tracks
        # Position within an octave of tempo, so that half and double tempo coincide
        tempos = np.log2([t.bpm for t in self.tracks])
        reach = np.log2(1 + MAX_TEMPO_CHANGE)

        def neighbours(track):
            distance = np.abs((tempos - np.log2(track.bpm) + 0.5) % 1 - 0.5)
            return int((distance <= reach).sum()) - 1

        companions = [neighbours(t) for t in openers]
        most = max(companions)
        needed = min(count - 1, most)
        if self.style == MixStyle.JOURNEY:
            target = EnergyArc.journey_target(0.0)
        else:
            target = float(np.median([self._relative_energy(t) for t in self.tracks]))
        return self._choose([
            (0.1 * n / max(most, 1) - abs(self._relative_energy(t) - target), t)
            for t, n in zip(openers, companions) if n >= needed
        ])

    def _filter_by_key(self, current: TrackMetadata, candidates: List[TrackMetadata]) -> List[TrackMetadata]:
        """Keep candidates whose key is compatible, or too uncertain to judge."""
        return [
            t for t in candidates
            if self.key_matcher.is_compatible(
                current.key, current.key_confidence,
                t.key, t.key_confidence,
                current.key_mode, t.key_mode
            )
        ]

    @staticmethod
    def _tempo_change(track: TrackMetadata, reference_bpm: float) -> float:
        """How much a track must be stretched for a mix at this tempo, 0.05 for 5%."""
        if track.bpm <= 0 or reference_bpm <= 0:
            return 0.0
        return abs(nearest_rate(track.bpm, reference_bpm) - 1)

    def _score_danceability(self, current: TrackMetadata, candidate: TrackMetadata) -> float:
        """Score danceability similarity from 0.0 to 1.0 (equal)."""
        if current.danceability is None or candidate.danceability is None:
            return 0.5
        low, high = self._dance_range
        return max(0.0, 1.0 - abs(current.danceability - candidate.danceability) / max(high - low, 1e-9))

    def _score_energy(self, candidate: TrackMetadata, position: float, opener: TrackMetadata) -> float:
        """Score from 0.0 to 1.0 how well the energy suits this position.

        The journey style follows its arc, the contextual style stays at the
        energy of the opener.
        """
        if self.style == MixStyle.JOURNEY:
            target = EnergyArc.journey_target(position)
        else:
            target = self._relative_energy(opener)
        return max(0.0, 1.0 - abs(self._relative_energy(candidate) - target))

    def _pick_best(self, current: TrackMetadata, candidates: List[TrackMetadata], position: float,
                   opener: TrackMetadata, verbose: bool) -> TrackMetadata:
        """Pick by combined score.

        Weights: 0.5 energy, 0.3 danceability, 0.2 analysis confidence, less
        penalties for changing the tempo and for distant keys.
        """
        scored = []
        for c in candidates:
            energy = self._score_energy(c, position, opener)
            dance = self._score_danceability(current, c)
            confidence = sum(0.7 if x is None else x for x in (c.bpm_confidence, c.key_confidence)) / 2
            change = self._tempo_change(c, opener.bpm)
            total = 0.5 * energy + 0.3 * dance + 0.2 * confidence - TEMPO_PENALTY * 100 * change
            certain = self.key_matcher.is_certain(current.key_confidence, c.key_confidence)
            if certain:
                total -= KEY_PENALTY * self.key_matcher.distance(current.key, c.key, current.key_mode, c.key_mode)
            scored.append((total, c, f"Energy: {energy:.2f}, Dance: {dance:.2f}, Conf: {confidence:.2f}, "
                                     f"Tempo change: {change * 100:.1f}%", certain))

        picked = self._choose([s[:2] for s in scored])
        if verbose:
            scored.sort(key=lambda s: s[0], reverse=True)
            for total, c, details, certain in scored[:MAX_LOGGED_CANDIDATES]:
                print(f"    - {c.path}")
                print(f"      Score: {total:.3f} ({details}), {describe(c)}{'' if certain else ' (key uncertain)'}")
            if len(scored) > MAX_LOGGED_CANDIDATES:
                print(f"    ... and {len(scored) - MAX_LOGGED_CANDIDATES} more")
        return picked

    def pick_next_track(self, current_track: TrackMetadata, exclude: Optional[Iterable[str]] = None,
                        position: float = 0.5, *, verbose: bool = False,
                        opener: Optional[TrackMetadata] = None) -> Optional[TrackMetadata]:
        """Pick the next track.

        Looks for tracks near the mix's tempo in a compatible key, then near the
        tempo in any key, then for the nearest tempo. Other versions of a song
        that was already played are used only if nothing else fits the tempo.

        Args:
            current_track: Current track in sequence
            exclude: Paths of the tracks already played
            position: Position in sequence (0.0 to 1.0) for energy scoring
            verbose: Whether to print selection reasoning
            opener: First track of the mix, which sets its tempo (default: the current track)

        Returns:
            Best next track, or None if no tracks are left
        """
        opener = opener or current_track
        played = {current_track.path, *(exclude or [])}
        titles = {song_title(path) for path in played}
        remaining = [t for t in self.tracks if t.path not in played]
        if not remaining:
            return None
        new_songs = [t for t in remaining if song_title(t.path) not in titles]

        if verbose:
            print(f"\nFinding next track after: {current_track.path}")
            print(f"  {describe(current_track)}")
            print(f"  Position: {position:.2f}, Style: {self.style.value}, "
                  f"Tempo window: {opener.bpm:.1f} BPM ±{MAX_TEMPO_CHANGE * 100:.0f}%")

        for pool in (new_songs, remaining):
            in_tempo = [t for t in pool if self._tempo_change(t, opener.bpm) <= MAX_TEMPO_CHANGE]
            if in_tempo:
                break
        candidates = self._filter_by_key(current_track, in_tempo)
        if candidates:
            if verbose:
                certain = sum(self.key_matcher.is_certain(current_track.key_confidence, t.key_confidence)
                              for t in candidates)
                print(f"  Candidates: {certain} in a compatible key, "
                      f"{len(candidates) - certain} with an uncertain key")
        elif in_tempo:
            candidates = in_tempo
            if verbose:
                print(f"  No compatible key; considering any key: {len(candidates)} candidates")
        else:
            pool = new_songs or remaining
            nearest = min(self._tempo_change(t, opener.bpm) for t in pool)
            candidates = [t for t in pool if self._tempo_change(t, opener.bpm) <= nearest + 0.005]
            candidates = self._filter_by_key(current_track, candidates) or candidates
            if verbose:
                print(f"  No track within the tempo window; the nearest is {nearest * 100:.1f}% away")

        result = self._pick_best(current_track, candidates, position, opener, verbose)
        if verbose:
            print(f"  Picked: {result.path}")
        return result

    def create_sequence(self, start_track_path: Optional[str], count: int, *,
                        verbose: bool = False) -> List[TrackMetadata]:
        """Create a sequence of tracks.

        Args:
            start_track_path: Optional path to start track, None for style-based selection
            count: Number of tracks to include
            verbose: Whether to print selection reasoning

        Returns:
            List of TrackMetadata forming the sequence, shorter than count if
            the library is
        """
        if not self.tracks or count < 1:
            return []
        if verbose and count > len(self.tracks):
            print(f"The library is used up after {len(self.tracks)} of {count} tracks")
        # The energy arc must end with the last track there is
        count = min(count, len(self.tracks))

        current_track = None
        if start_track_path:
            current_track = self.find_track(start_track_path)
            if not current_track:
                print(f"Start track {start_track_path} not found. Picking best first track.")
        if not current_track:
            current_track = self.pick_first_track(count)

        if verbose:
            print(f"Starting mix with: {current_track.path}")
            print(f"  {describe(current_track)}")

        sequence = [current_track]
        for i in range(1, count):
            next_track = self.pick_next_track(
                sequence[-1],
                exclude=[t.path for t in sequence],
                position=i / (count - 1),
                verbose=verbose,
                opener=sequence[0]
            )
            if not next_track:
                break
            sequence.append(next_track)
        return sequence
