# PRD: Enhanced Mixing Logic

## Introduction

Enhance AutoDJ's track selection and mixing logic to use all Essentia-extracted features: danceability, BPM confidence, key confidence, key mode, and breakdowns. Currently, the system only uses BPM, key, and energy profile for track selection. This enhancement will make smarter decisions about which tracks to play next and where to mix, using confidence-weighted key matching, danceability scoring, and structure-aware transitions.

## Goals

- Use all available Essentia metadata for track selection (danceability, BPM/key confidence, key mode)
- Support two mixing styles: Journey Arc (for short mixes) and Contextual (for long mixes)
- Use breakdowns as transition points when drops aren't available
- Make key matching decisions based on confidence scores
- Auto-detect mix style based on track count (≤12 = journey, >12 = contextual)

## User Stories

### US-001: Add MixStyle enum
**Description:** As a developer, I need a MixStyle enum to represent the two mixing styles (journey and contextual) with auto-detection.

**Acceptance Criteria:**
- [ ] MixStyle enum exists in `autodj/models.py` with `JOURNEY` and `CONTEXTUAL` values
- [ ] `auto_detect(track_count)` class method returns JOURNEY for ≤12 tracks, CONTEXTUAL for >12
- [ ] Typecheck passes

### US-002: Create ConfidenceWeightedKeyMatcher class
**Description:** As a developer, I need a key matcher that adjusts strictness based on confidence scores.

**Acceptance Criteria:**
- [ ] `ConfidenceWeightedKeyMatcher` class exists in `autodj/harmonic.py`
- [ ] `is_compatible(key1, conf1, key2, conf2)` method returns True/False based on confidence
- [ ] High confidence (≥0.8): Strict Camelot matching (±1 number, same number different letter)
- [ ] Medium confidence (0.6-0.8): Extended matching (±2 numbers on same letter)
- [ ] Low confidence (<0.6): Accepts any key
- [ ] `to_camelot(key, mode)` converts key notation to Camelot wheel format
- [ ] Typecheck passes

### US-003: Create EnergyArc class
**Description:** As a developer, I need energy progression profiles for both mixing styles.

**Acceptance Criteria:**
- [ ] `EnergyArc` class exists in `autodj/energy_arc.py`
- [ ] `journey_target(position: float) -> float` returns target energy (0.3-0.9) for journey arc
- [ ] `contextual_score(current_energy, candidate_energy) -> float` scores energy transitions
- [ ] Position parameter is clamped to [0.0, 1.0] range
- [ ] Typecheck passes

### US-004: Add first track selection to Spinner
**Description:** As a user, I want AutoDJ to intelligently select the first track based on mix style.

**Acceptance Criteria:**
- [ ] `pick_first_track(style: MixStyle)` method added to Spinner class
- [ ] Journey style: Selects lowest energy track (for build phase)
- [ ] Contextual style: Selects medium energy track
- [ ] Typecheck passes

### US-005: Update Spinner track scoring
**Description:** As a user, I want track selection to consider danceability, energy, and confidence.

**Acceptance Criteria:**
- [ ] `_score_danceability(current, candidate)` calculates danceability similarity score
- [ ] `_score_energy(current, candidate, position)` calculates energy transition score based on mix style
- [ ] Total score weights: 0.3 danceability, 0.5 energy, 0.2 confidence
- [ ] `MAX_DANCEABILITY_DIFF = 3.0` constant defined with documentation
- [ ] Typecheck passes

### US-006: Update Spinner BPM filtering
**Description:** As a user, I want BPM tolerance to widen when confidence is low.

**Acceptance Criteria:**
- [ ] Default BPM tolerance: ±5%
- [ ] Widens to ±8% when BPM confidence < 0.6
- [ ] `_filter_by_bpm(current, exclude)` method filters by confidence-weighted tolerance
- [ ] Typecheck passes

### US-007: Update Spinner key filtering
**Description:** As a user, I want key matching to use the confidence-weighted matcher.

**Acceptance Criteria:**
- [ ] `_filter_by_key(current, candidates)` uses `ConfidenceWeightedKeyMatcher`
- [ ] Passes both key and key_confidence to matcher
- [ ] Passes key_mode for proper Camelot conversion
- [ ] Typecheck passes

### US-008: Add fallback handling for empty candidates
**Description:** As a user, I want AutoDJ to gracefully handle when no tracks match the criteria.

**Acceptance Criteria:**
- [ ] When `pick_next_track` returns None, try relaxed key constraints first
- [ ] Then try relaxed BPM tolerance
- [ ] Finally, random selection from remaining tracks
- [ ] If no tracks remain, end the mix gracefully
- [ ] Typecheck passes

### US-009: Update PydubAudioEngine exit point selection
**Description:** As a user, I want AutoDJ to use breakdowns as transition points when drops aren't available.

**Acceptance Criteria:**
- [ ] `_get_exit_point()` checks `track.breakdowns` when `track.drops` is empty
- [ ] Priority order: drop > breakdown > cue point > track end
- [ ] Breakdowns must be at least 30 seconds before track end
- [ ] Typecheck passes

### US-010: Add --style CLI flag
**Description:** As a user, I want to override the auto-detected mix style.

**Acceptance Criteria:**
- [ ] `--style` option added to `autodj spin` command
- [ ] Choices: `journey`, `contextual`
- [ ] Default: auto-detect based on track count
- [ ] Style passed to Spinner initialization
- [ ] Typecheck passes

### US-011: Update Spinner create_sequence
**Description:** As a developer, I need the sequence creation to use the new track selection logic.

**Acceptance Criteria:**
- [ ] `create_sequence(start_path, count, style)` accepts MixStyle parameter
- [ ] Auto-detects style if not provided
- [ ] Uses `pick_first_track(style)` for first track
- [ ] Uses `pick_next_track(current, exclude, position)` for subsequent tracks
- [ ] Handles empty candidates with fallback logic
- [ ] Typecheck passes

### US-012: Unit tests for ConfidenceWeightedKeyMatcher
**Description:** As a developer, I need tests for the key matcher confidence logic.

**Acceptance Criteria:**
- [ ] Test strict matching at confidence ≥ 0.8
- [ ] Test extended matching at confidence 0.6-0.8
- [ ] Test any-key matching at confidence < 0.6
- [ ] Test major/minor mode handling
- [ ] Tests pass

### US-013: Unit tests for EnergyArc
**Description:** As a developer, I need tests for both energy progression styles.

**Acceptance Criteria:**
- [ ] Test `journey_target()` at positions 0.0, 0.25, 0.5, 0.75, 1.0
- [ ] Test `contextual_score()` with various energy differences
- [ ] Test position clamping (values < 0 and > 1)
- [ ] Tests pass

### US-014: Integration tests for Spinner with new features
**Description:** As a developer, I need tests for the complete track selection flow.

**Acceptance Criteria:**
- [ ] Test `pick_first_track()` with journey style
- [ ] Test `pick_first_track()` with contextual style
- [ ] Test `pick_next_track()` with BPM confidence variations
- [ ] Test `pick_next_track()` with key confidence variations
- [ ] Test fallback handling when no candidates match
- [ ] Tests pass

## Functional Requirements

- FR-1: `MixStyle` enum SHALL have `JOURNEY` and `CONTEXTUAL` values with `auto_detect()` method
- FR-2: `ConfidenceWeightedKeyMatcher` SHALL accept key, confidence, and mode parameters
- FR-3: Key matching strictness SHALL be determined by minimum of the two confidence scores
- FR-4: BPM tolerance SHALL widen from ±5% to ±8% when confidence < 0.6
- FR-5: Track scoring SHALL weight: danceability 0.3, energy 0.5, confidence 0.2
- FR-6: `EnergyArc.journey_target()` SHALL return energy targets for build/peak/wind-down phases
- FR-7: `EnergyArc.contextual_score()` SHALL prefer slight energy build (+0.05)
- FR-8: Exit point selection SHALL check drops first, then breakdowns, then cues, then track end
- FR-9: First track selection SHALL vary by mix style (low energy for journey, medium for contextual)
- FR-10: CLI SHALL accept `--style` flag to override auto-detected style

## Non-Goals

- No config file support (CLI flags only)
- No machine learning-based selection (rule-based only)
- No real-time mixing (offline processing only)
- No modification to Essentia analysis (uses existing provider output)
- No changes to audio rendering (tempo curves, EQ mixing already implemented)

## Design Considerations

### Mix Style Detection

The system auto-detects based on track count:
- ≤12 tracks: Journey style (build → peak → wind-down arc)
- >12 tracks: Contextual style (match energy, slight build preferred)

User can override with `--style=journey` or `--style=contextual`.

### Journey Arc Energy Profile

```
Position:  0.0    0.4    0.7    1.0
Energy:    0.3 →  0.8 →  0.9 →  0.4
Phase:     BUILD   PEAK   WIND-DOWN
```

### Confidence Thresholds

| Feature | Threshold | Behavior |
|---------|------------|----------|
| Key matching | ≥ 0.8 | Strict (±1 Camelot) |
| Key matching | 0.6-0.8 | Extended (±2 Camelot) |
| Key matching | < 0.6 | Any key accepted |
| BPM tolerance | ≥ 0.6 | ±5% |
| BPM tolerance | < 0.6 | ±8% |

### Weights for Track Scoring

| Factor | Weight | Rationale |
|--------|--------|-----------|
| Danceability | 0.3 | Important for flow |
| Energy | 0.5 | Critical for arc |
| Confidence | 0.2 | Quality signal |

## Technical Considerations

### Existing Code to Modify

- `autodj/spinner.py`: Add style parameter, new scoring methods, first track selection
- `autodj/engines/pydub_engine.py`: Update `_get_exit_point()` to use breakdowns

### New Files to Create

- `autodj/harmonic.py`: `ConfidenceWeightedKeyMatcher` class
- `autodj/energy_arc.py`: `EnergyArc` class

### Existing Code to Reuse

- `autodj/models.py`: Add `MixStyle` enum
- `autodj/cli.py`: Add `--style` option to `spin` command
- `autodj/providers/essentia_provider.py`: Already provides all required metadata

### Performance

- Key matching: O(1) Camelot lookup
- Track scoring: O(n) where n = candidates after filtering
- No database queries during mix generation (all data in-memory)

## Success Metrics

- Track selection considers all 5 Essentia features (danceability, BPM confidence, key confidence, key mode, breakdowns)
- Journey arc mixes show clear energy progression (build → peak → wind-down)
- Contextual mixes maintain energy with slight build
- CLI `--style` flag works correctly
- All existing tests pass (83 tests)
- New tests pass for all new components

## Open Questions

- Should we add `--energy-arc` flag for custom energy profiles?
- Should journey arc thresholds (40%, 70%) be configurable?
- Should we expose key confidence threshold values as CLI options?