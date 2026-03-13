# Enhanced Mixing Logic Design

**Date**: 2026-03-13
**Status**: Draft

## Overview

Enhance track selection and mixing logic to use all Essentia-extracted features: danceability, BPM confidence, key confidence, key mode, and breakdowns.

## Goals

1. Make smarter track selections using all available metadata
2. Use confidence scores to weight decisions appropriately
3. Support different mixing styles (journey arc vs contextual)
4. Use breakdowns as transition points

## Non-Goals

- Config file support (CLI flags only)
- Machine learning-based selection (rule-based only)
- Real-time mixing (offline processing only)

## Design

### 1. Track Selection (Spinner)

#### BPM Filtering (Hard Rule)

Always filter by BPM first. This is non-negotiable for beatmatching.

```python
# Default: ±5% BPM tolerance
bpm_tolerance = 0.05

# Widen tolerance if BPM confidence is low
if current_track.bpm_confidence < 0.6 or next_track.bpm_confidence < 0.6:
    bpm_tolerance = 0.08  # ±8%
```

#### Key Compatibility (Confidence-Weighted)

Use Camelot wheel with confidence-weighted tolerance:

| Confidence | Matching Rules |
|------------|----------------|
| ≥ 0.8 | Strict: same key, ±1 number, or same number/different letter |
| 0.6-0.8 | Extended: ±2 numbers on same letter |
| < 0.6 | Ignore key entirely, rely on other factors |

**Mode Transitions**: Major↔Minor transitions are valid. Example path:
- A major (11B) → A minor (8A) via C major (8B) or E minor (9A)

The selection algorithm allows mode transitions; it doesn't filter them out.

```python
def is_harmonic_match(key1, conf1, key2, conf2):
    min_conf = min(conf1 or 0.5, conf2 or 0.5)

    if min_conf < 0.6:
        return True  # Accept any key when confidence is low

    camelot1 = to_camelot(key1)
    camelot2 = to_camelot(key2)

    if min_conf >= 0.8:
        # Strict matching
        return strict_camelot_match(camelot1, camelot2)
    else:
        # Extended matching (±2 numbers)
        return extended_camelot_match(camelot1, camelot2)
```

#### Danceability & Energy Scoring

Score candidates by combining multiple factors with consistent weights:

```python
# Constants
MAX_DANCEABILITY_DIFF = 3.0  # Empirical threshold for "completely different danceability"

def score_candidate(current, candidate, position: float, style: MixStyle):
    """
    Score a candidate track for selection.

    Weights:
    - Danceability: 0.3
    - Energy: 0.5
    - Confidence: 0.2
    """
    score = 0.0

    # Danceability similarity (weight: 0.3)
    dance_diff = abs((current.danceability or 1.5) - (candidate.danceability or 1.5))
    dance_score = 1.0 - min(dance_diff / MAX_DANCEABILITY_DIFF, 1.0)
    score += 0.3 * dance_score

    # Energy progression (weight: 0.5)
    energy_score = score_energy(current, candidate, position, style)
    score += 0.5 * energy_score

    # Confidence bonus (weight: 0.2)
    avg_conf = ((current.bpm_confidence or 0.5) + (candidate.bpm_confidence or 0.5)) / 2
    score += 0.2 * avg_conf

    return score


def score_energy(current, candidate, position: float, style: MixStyle) -> float:
    """
    Score energy transition based on mix style.

    Args:
        current: Current track metadata
        candidate: Candidate track metadata
        position: Position in mix (0.0-1.0)
        style: Mix style (JOURNEY or CONTEXTUAL)

    Returns:
        Score from 0.0 to 1.0
    """
    current_energy = get_avg_energy(current)
    candidate_energy = get_avg_energy(candidate)

    # Clamp position to valid range
    position = max(0.0, min(1.0, position))

    if style == MixStyle.JOURNEY:
        # For journey, score how well candidate matches target energy
        target = EnergyArc.journey_target(position)
        diff = abs(candidate_energy - target)
        return max(0.0, 1.0 - diff * 2)  # Linear falloff from target
    else:
        # For contextual, prefer similar energy with slight build
        return EnergyArc.contextual_score(current_energy, candidate_energy)


def score_key_compatibility(current, candidate, key_matcher) -> float:
    """
    Score key compatibility. Higher score for better matches.

    Returns:
        1.0 for strict match (same key or adjacent)
        0.8 for extended match (±2 numbers)
        0.5 for low confidence (any key accepted)
        0.0 for incompatible (shouldn't happen after filtering)
    """
    min_conf = min(current.key_confidence or 0.5, candidate.key_confidence or 0.5)

    if min_conf < 0.6:
        return 0.5  # Low confidence, any key is acceptable

    c1 = key_matcher.to_camelot(current.key, current.key_mode)
    c2 = key_matcher.to_camelot(candidate.key, candidate.key_mode)

    if key_matcher._strict_match(c1, c2):
        return 1.0
    elif key_matcher._extended_match(c1, c2):
        return 0.8
    else:
        return 0.0


def get_avg_energy(track: TrackMetadata) -> float:
    """Get average energy from energy profile."""
    if track.energy_profile and len(track.energy_profile) > 0:
        return sum(track.energy_profile) / len(track.energy_profile)
    return 0.5  # Default medium energy
```

#### First Track Selection

When there is no "current" track (first track in sequence), select based on mix style:

```python
def pick_first_track(self, style: MixStyle) -> TrackMetadata:
    """Pick initial track based on mix style."""
    if style == MixStyle.JOURNEY:
        # Start with lower energy track (build phase)
        candidates = sorted(self.tracks, key=lambda t: get_avg_energy(t))
        return candidates[0]
    else:
        # Contextual: start with medium energy
        median_energy = 0.5
        candidates = sorted(self.tracks, key=lambda t: abs(get_avg_energy(t) - median_energy))
        return candidates[0]
```

#### Empty Candidate Handling

When `pick_next_track` returns `None`, the caller should handle gracefully:

```python
def create_sequence(self, start_track_path: str, count: int, style: MixStyle = None) -> List[TrackMetadata]:
    """Create a sequence of tracks for mixing."""
    if not self.tracks:
        return []

    # Auto-detect style if not specified
    if style is None:
        style = MixStyle.auto_detect(count)

    # First track
    if start_track_path:
        current = next((t for t in self.tracks if t.path == start_track_path), None)
        if not current:
            current = self.pick_first_track(style)
    else:
        current = self.pick_first_track(style)

    sequence = [current]

    for i in range(1, count):
        position = i / count  # 0.0 to 1.0
        next_track = self.pick_next_track(current, exclude=[t.path for t in sequence], position=position)

        if next_track is None:
            # Fallback: relax constraints progressively
            # First, try ignoring key constraints
            next_track = self._pick_relaxed_key(current, exclude=[t.path for t in sequence])

        if next_track is None:
            # Second fallback: relax BPM tolerance
            next_track = self._pick_relaxed_bpm(current, exclude=[t.path for t in sequence])

        if next_track is None:
            # Final fallback: random selection from remaining tracks
            remaining = [t for t in self.tracks if t.path not in [x.path for x in sequence]]
            if remaining:
                next_track = random.choice(remaining)

        if next_track is None:
            break  # No more tracks available

        sequence.append(next_track)
        current = next_track

    return sequence
```

#### Mix Style

**Auto-Detection**:
- ≤12 tracks → Journey style
- >12 tracks → Contextual style

**CLI Override**:
```
autodj spin --style=journey
autodj spin --style=contextual
```

**Journey Arc** (for shorter mixes):
- Build phase (0-40%): Energy increases 0.05 per track
- Peak phase (40-70%): Energy at maximum, danceability peaks
- Wind-down phase (70-100%): Energy decreases, calmer ending

```python
def journey_energy_target(position: float) -> float:
    """
    position: 0.0 to 1.0 (position in mix)

    Returns: target energy level (0.0 to 1.0)
    """
    # Clamp position to valid range
    position = max(0.0, min(1.0, position))

    if position < 0.4:
        # Build phase: 0.3 -> 0.8
        return 0.3 + position * 1.25
    elif position < 0.7:
        # Peak phase: 0.8 -> 0.9
        return 0.8 + (position - 0.4) * 0.33
    else:
        # Wind-down: 0.9 -> 0.4
        return 0.9 - (position - 0.7) * 1.67
```

**Contextual** (for longer mixes):
- Match current track's energy
- Slight preference for gradual build (+0.05 energy)
- Use breakdowns and drops for natural transitions

```python
def contextual_energy_score(current_energy, candidate_energy):
    diff = candidate_energy - current_energy

    # Ideal: slight build (+0.05)
    if 0 <= diff <= 0.1:
        return 1.0 - abs(diff - 0.05)
    # Acceptable: similar or slightly lower
    elif -0.1 <= diff < 0:
        return 0.8 + diff  # 0.7 to 0.8
    # Energy boost (valid but lower priority)
    elif diff > 0.1:
        return max(0.2, 0.6 - (diff - 0.1))  # Clamp to minimum 0.2
    # Energy drop (avoid)
    else:
        return max(0.2, 0.4 + diff)  # Clamp to minimum 0.2
```

### 2. Mixing Logic (PydubAudioEngine)

#### Exit Point Selection

Priority order for where to mix out of a track:

1. **Last drop** (at least 30s before end)
2. **Last breakdown** (if no drops available)
3. **Last cue point** (phrase boundary)
4. **Track end**

```python
def get_exit_point(track, cue_points, segment):
    track_duration = len(segment) / 1000.0

    # Priority 1: Last drop before outro
    for drop in reversed(track.drops or []):
        if drop < track_duration - 30:
            return ('drop', drop)

    # Priority 2: Last breakdown before outro
    for breakdown in reversed(track.breakdowns or []):  # FIXED: was track.breakpoints
        if breakdown < track_duration - 30:
            return ('breakdown', breakdown)

    # Priority 3: Last cue point
    if cue_points:
        return ('cue', cue_points[-1])

    # Priority 4: End
    return ('end', track_duration)
```

#### Intro Handling

- Skip to `intro_end` when starting a track (Essentia's FadeDetection)
- If `intro_end` not available, use first cue point
- Default: start from beginning (no skip)

```python
def get_intro_point(track, cue_points):
    if track.intro_end:
        return track.intro_end
    if cue_points:
        return cue_points[0]
    return 0.0
```

#### Transition Intelligence

Match the energy level at transition points:

| Outgoing Exit | Incoming Entry | Transition Strategy |
|---------------|----------------|---------------------|
| Drop | Full energy | Mix in at full energy, 4-8 beat overlap |
| Breakdown | Full energy | Start incoming at breakdown start |
| Breakdown | Breakdown | Crossfade gently, EQ swap |
| Outro | Intro | Skip both, full crossfade |

### 3. New Components

#### MixStyle Enum

```python
# autodj/models.py

class MixStyle(Enum):
    JOURNEY = "journey"
    CONTEXTUAL = "contextual"

    @classmethod
    def auto_detect(cls, track_count: int) -> "MixStyle":
        return cls.JOURNEY if track_count <= 12 else cls.CONTEXTUAL
```

#### ConfidenceWeightedKeyMatcher Class

```python
# autodj/harmonic.py

class ConfidenceWeightedKeyMatcher:
    """Key matching with confidence-weighted tolerance."""

    CAMELOT = {
        "C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B", "F": "7B",
        "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B", "B": "1B",
        "Cm": "5A", "C#m": "12A", "Dm": "7A", "D#m": "2A", "Em": "9A", "Fm": "4A",
        "F#m": "11A", "Gm": "6A", "G#m": "1A", "Am": "8A", "A#m": "3A", "Bm": "10A",
    }

    def __init__(self, default_confidence: float = 0.7):
        self.default_confidence = default_confidence

    def to_camelot(self, key: str, mode: str = None) -> str:
        """Convert key notation to Camelot wheel notation."""
        if mode:
            key = f"{key}{'' if mode == 'major' else 'm'}"
        return self.CAMELOT.get(key, "8B")

    def is_compatible(self, key1: str, conf1: float, key2: str, conf2: float,
                       mode1: str = None, mode2: str = None) -> bool:
        """Check if two keys are harmonically compatible."""
        min_conf = min(conf1 or self.default_confidence, conf2 or self.default_confidence)

        if min_conf < 0.6:
            return True  # Accept any when confidence is very low

        camelot1 = self.to_camelot(key1, mode1)
        camelot2 = self.to_camelot(key2, mode2)

        if min_conf >= 0.8:
            return self._strict_match(camelot1, camelot2)
        else:
            return self._extended_match(camelot1, camelot2)

    def _strict_match(self, c1: str, c2: str) -> bool:
        """Strict Camelot matching: ±1 number or same number different letter."""
        if c1 == c2:
            return True

        n1, l1 = int(c1[:-1]), c1[-1]
        n2, l2 = int(c2[:-1]), c2[-1]

        # Same number, different letter (e.g., 8A and 8B)
        if n1 == n2 and l1 != l2:
            return True

        # Same letter, adjacent number (wrap around)
        if l1 == l2:
            diff = abs(n1 - n2)
            if diff == 1 or diff == 11:  # 12 and 1 are adjacent
                return True

        return False

    def _extended_match(self, c1: str, c2: str) -> bool:
        """Extended matching: ±2 numbers on same letter."""
        if self._strict_match(c1, c2):
            return True

        n1, l1 = int(c1[:-1]), c1[-1]
        n2, l2 = int(c2[:-1]), c2[-1]

        # Same letter, ±2 numbers
        if l1 == l2:
            diff = abs(n1 - n2)
            if diff <= 2 or diff >= 10:  # Handle wrap-around
                return True

        return False
```

#### EnergyArc Class

```python
# autodj/energy_arc.py

class EnergyArc:
    """Energy progression profiles for different mix styles."""

    @staticmethod
    def journey_target(position: float) -> float:
        """Energy target at position (0.0-1.0) for journey style."""
        # Clamp position to valid range
        position = max(0.0, min(1.0, position))

        if position < 0.4:
            return 0.3 + position * 1.25  # Build: 0.3 → 0.8
        elif position < 0.7:
            return 0.8 + (position - 0.4) * 0.33  # Peak: 0.8 → 0.9
        else:
            return 0.9 - (position - 0.7) * 1.67  # Wind-down: 0.9 → 0.4

    @staticmethod
    def contextual_score(current_energy: float, candidate_energy: float) -> float:
        """Score for contextual style (match current, slight build preferred)."""
        diff = candidate_energy - current_energy

        if 0 <= diff <= 0.1:
            return 1.0 - abs(diff - 0.05)  # Ideal: slight build
        elif -0.1 <= diff < 0:
            return 0.8 + diff  # Acceptable: similar or slightly lower
        elif diff > 0.1:
            return max(0.2, 0.6 - (diff - 0.1) * 0.5)  # Energy boost
        else:
            return max(0.2, 0.4 + diff)  # Energy drop (avoid)
```

### 4. Integration Points

#### CLI Changes

```python
# autodj/cli.py

@spin.command()
@click.option('--style', type=click.Choice(['journey', 'contextual']),
              default=None, help='Mix style (auto-detected if not specified)')
@click.option('--track-count', type=int, default=None,
              help='Number of tracks (overrides database count for auto-detection)')
@click.pass_context
def spin(ctx, style, track_count):
    """Create a DJ mix from tracks in the database."""
    db = ctx.obj['db']

    # Get track count from database if not specified
    actual_count = track_count or len(db.get_all())

    # Auto-detect style if not specified
    if style is None:
        style = MixStyle.auto_detect(actual_count)
    else:
        style = MixStyle(style)

    spinner = Spinner.from_database(db, style=style)
    # ...
```

#### Spinner Changes

```python
# autodj/spinner.py

class Spinner:
    def __init__(self, metadata_path: str, style: MixStyle = None):
        self.tracks = self._load_metadata(metadata_path)
        self.style = style or MixStyle.CONTEXTUAL
        self.key_matcher = ConfidenceWeightedKeyMatcher()

    def pick_first_track(self, style: MixStyle = None) -> TrackMetadata:
        """Pick initial track based on mix style."""
        style = style or self.style
        if style == MixStyle.JOURNEY:
            # Start with lower energy track (build phase)
            candidates = sorted(self.tracks, key=lambda t: get_avg_energy(t))
            return candidates[0]
        else:
            # Contextual: start with medium energy
            median_energy = 0.5
            candidates = sorted(self.tracks, key=lambda t: abs(get_avg_energy(t) - median_energy))
            return candidates[0]

    def pick_next_track(self, current: TrackMetadata, exclude: List[str] = None,
                        position: float = 0.5) -> Optional[TrackMetadata]:
        """Pick next track using all available features."""
        candidates = self._filter_by_bpm(current, exclude)
        candidates = self._filter_by_key(current, candidates)
        candidates = self._sort_by_score(current, candidates, position)

        return candidates[0] if candidates else None

    def _filter_by_bpm(self, current: TrackMetadata, exclude: List[str]) -> List[TrackMetadata]:
        """Filter candidates by BPM."""
        tolerance = 0.05
        if current.bpm_confidence and current.bpm_confidence < 0.6:
            tolerance = 0.08

        return [t for t in self.tracks
                if t.path not in (exclude or [])
                and abs(t.bpm - current.bpm) / current.bpm <= tolerance]

    def _filter_by_key(self, current: TrackMetadata, candidates: List[TrackMetadata]) -> List[TrackMetadata]:
        """Filter candidates by key compatibility (confidence-weighted)."""
        return [t for t in candidates
                if self.key_matcher.is_compatible(
                    current.key, current.key_confidence,
                    t.key, t.key_confidence,
                    current.key_mode, t.key_mode)]

    def _sort_by_score(self, current: TrackMetadata, candidates: List[TrackMetadata],
                       position: float) -> List[TrackMetadata]:
        """Sort candidates by combined score."""
        def score(t):
            dance_score = self._score_danceability(current, t)
            energy_score = self._score_energy(current, t, position)
            conf_score = ((current.bpm_confidence or 0.5) + (t.bpm_confidence or 0.5)) / 2
            return dance_score * 0.3 + energy_score * 0.5 + conf_score * 0.2

        return sorted(candidates, key=score, reverse=True)

    def _score_danceability(self, current: TrackMetadata, candidate: TrackMetadata) -> float:
        """Score danceability similarity."""
        curr_dance = current.danceability or 1.5
        cand_dance = candidate.danceability or 1.5
        diff = abs(curr_dance - cand_dance)
        return max(0.0, 1.0 - diff / 3.0)

    def _score_energy(self, current: TrackMetadata, candidate: TrackMetadata, position: float) -> float:
        """Score energy transition based on mix style."""
        curr_energy = get_avg_energy(current)
        cand_energy = get_avg_energy(candidate)

        position = max(0.0, min(1.0, position))

        if self.style == MixStyle.JOURNEY:
            target = EnergyArc.journey_target(position)
            diff = abs(cand_energy - target)
            return max(0.0, 1.0 - diff * 2)
        else:
            return EnergyArc.contextual_score(curr_energy, cand_energy)
```

### 5. Testing Strategy

- Unit tests for `ConfidenceWeightedKeyMatcher` with various confidence levels
- Unit tests for `EnergyArc.journey_target()` at different positions (0, 0.25, 0.5, 0.75, 1.0)
- Unit tests for `EnergyArc.contextual_score()` with various energy transitions
- Unit tests for `Spinner._score_danceability()` with None values
- Unit tests for `Spinner._score_energy()` with journey and contextual styles
- Integration tests for `Spinner.pick_next_track()` with mock track data
- Integration tests for `Spinner.pick_first_track()` with journey and contextual styles
- Integration tests for `Spinner.create_sequence()` fallback behavior
- Integration tests for `PydubAudioEngine.get_exit_point()` with breakdowns

### 6. Migration Path

1. Create `autodj/harmonic.py` with `ConfidenceWeightedKeyMatcher`
2. Create `autodj/energy_arc.py` with `EnergyArc` class
3. Add `MixStyle` enum to `autodj/models.py`
4. Update `Spinner.__init__` to accept `style` parameter
5. Add `pick_first_track` method to `Spinner`
6. Update `Spinner.pick_next_track` to use new scoring
7. Update `Spinner.create_sequence` with fallback handling
8. Update `PydubAudioEngine._get_exit_point` to use breakdowns
9. Update CLI to support `--style` flag
10. Add tests for new functionality
11. Run full test suite to ensure no regressions