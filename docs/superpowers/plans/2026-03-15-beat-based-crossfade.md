# Beat-Based Crossfade Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change crossfade duration from fixed 5 seconds to beat-based timing using master BPM, with EQ crossfade as default.

**Architecture:** Add `crossfade_beats` parameter to both mix methods in `PydubAudioEngine`. Calculate `crossfade_ms = beats * 60000 / bpm`. Update CLI to use `--crossfade-beats` (default 16) and `--no-eq` (inverted logic from `--eq`).

**Tech Stack:** Python, pytest, pydub, librosa

---

## Chunk 1: Interface and Engine Changes

### Task 1: Update AudioEngine Interface

**Files:**
- Modify: `autodj/interfaces.py:12,31`

- [ ] **Step 1: Add crossfade_beats parameter to mix() signature**

```python
@abstractmethod
def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3", crossfade_beats: int = 16) -> str:
    pass
```

- [ ] **Step 2: Add crossfade_beats parameter to mix_with_curves() signature**

```python
@abstractmethod
def mix_with_curves(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3", use_eq: bool = True, crossfade_beats: int = 16) -> str:
    pass
```

- [ ] **Step 3: Commit interface changes**

```bash
git add autodj/interfaces.py
git commit -m "feat: add crossfade_beats parameter to AudioEngine interface"
```

### Task 2: Update mix() Method in PydubAudioEngine

**Files:**
- Modify: `autodj/engines/pydub_engine.py:14-103`
- Test: `tests/test_pydub_engine.py`

- [ ] **Step 1: Write failing test for beat-based crossfade in mix()**

Add to `tests/test_pydub_engine.py`:

```python
def test_mix_beat_based_crossfade(engine):
    """mix() uses beat-based crossfade calculation."""
    # 16 beats at 120 BPM = 16 * 60000 / 120 = 8000ms
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load', return_value=(np.zeros(44100), 44100)):
        with patch('soundfile.write'):
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg1 = MagicMock()
                mock_seg2 = MagicMock()
                mock_seg1.__len__.return_value = 30000
                mock_seg2.__len__.return_value = 40000
                mock_seg1.normalize.return_value = mock_seg1
                mock_seg2.normalize.return_value = mock_seg2
                mock_seg1.__getitem__.return_value = mock_seg1
                mock_from_file.side_effect = [mock_seg1, mock_seg2]

                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined

                engine.mix(tracks, crossfade_beats=16)

                # 16 beats at 120 BPM = 8000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=8000)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pydub_engine.py::test_mix_beat_based_crossfade -v`
Expected: FAIL with "TypeError: mix() got an unexpected keyword argument 'crossfade_beats'" or wrong crossfade value

- [ ] **Step 3: Update mix() signature and calculate beat-based crossfade**

Modify `autodj/engines/pydub_engine.py` lines 14-33:

```python
def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3", crossfade_beats: int = 16) -> str:
    """
    Mixes a list of tracks into a single audio file with tempo matching and crossfading.

    Args:
        tracks: List of tracks to mix
        output_path: Output file path
        crossfade_beats: Crossfade duration in beats (default: 16)
    """
    if not tracks:
        raise ValueError("No tracks provided for mixing.")

    # Target BPM is the BPM of the first track
    target_bpm = tracks[0].bpm
    combined_mix = None

    # Validate crossfade_beats and calculate duration
    if crossfade_beats <= 0:
        crossfade_beats = 16
    # beats * 60000ms / bpm = crossfade in milliseconds
    crossfade_ms = int(crossfade_beats * 60000 / target_bpm)

    # ... rest of the method unchanged (track position tracking and loop)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_pydub_engine.py::test_mix_beat_based_crossfade -v`
Expected: PASS

- [ ] **Step 5: Write test for custom beat count**

Add to `tests/test_pydub_engine.py`:

```python
def test_mix_custom_beat_count(engine):
    """mix() respects custom crossfade_beats parameter."""
    # 8 beats at 120 BPM = 8 * 60000 / 120 = 4000ms
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load', return_value=(np.zeros(44100), 44100)):
        with patch('soundfile.write'):
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg1 = MagicMock()
                mock_seg2 = MagicMock()
                mock_seg1.__len__.return_value = 30000
                mock_seg2.__len__.return_value = 40000
                mock_seg1.normalize.return_value = mock_seg1
                mock_seg2.normalize.return_value = mock_seg2
                mock_seg1.__getitem__.return_value = mock_seg1
                mock_from_file.side_effect = [mock_seg1, mock_seg2]

                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined

                engine.mix(tracks, crossfade_beats=8)

                # 8 beats at 120 BPM = 4000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=4000)
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_pydub_engine.py::test_mix_custom_beat_count -v`
Expected: PASS

- [ ] **Step 7: Write test for zero beats fallback**

Add to `tests/test_pydub_engine.py`:

```python
def test_mix_zero_beats_fallback(engine):
    """mix() falls back to default 16 beats when crossfade_beats <= 0."""
    tracks = [
        TrackMetadata(path="track1.mp3", bpm=120.0, key="C", energy_profile=[], cue_points=[10.0]),
        TrackMetadata(path="track2.mp3", bpm=120.0, key="G", energy_profile=[], cue_points=[10.0])
    ]

    with patch('librosa.load', return_value=(np.zeros(44100), 44100)):
        with patch('soundfile.write'):
            with patch('pydub.AudioSegment.from_file') as mock_from_file:
                mock_seg1 = MagicMock()
                mock_seg2 = MagicMock()
                mock_seg1.__len__.return_value = 30000
                mock_seg2.__len__.return_value = 40000
                mock_seg1.normalize.return_value = mock_seg1
                mock_seg2.normalize.return_value = mock_seg2
                mock_seg1.__getitem__.return_value = mock_seg1
                mock_from_file.side_effect = [mock_seg1, mock_seg2]

                mock_combined = MagicMock()
                mock_seg1.append.return_value = mock_combined

                engine.mix(tracks, crossfade_beats=0)

                # Falls back to 16 beats at 120 BPM = 8000ms
                mock_seg1.append.assert_called_once_with(mock_seg2, crossfade=8000)
```

- [ ] **Step 8: Run test to verify it passes**

Run: `pytest tests/test_pydub_engine.py::test_mix_zero_beats_fallback -v`
Expected: PASS

- [ ] **Step 9: Commit mix() changes**

```bash
git add autodj/engines/pydub_engine.py tests/test_pydub_engine.py
git commit -m "feat: add beat-based crossfade to mix() method"
```

### Task 3: Update mix_with_curves() Method

**Files:**
- Modify: `autodj/engines/pydub_engine.py:202-340`
- Test: `tests/test_mix_with_curves.py`

- [ ] **Step 1: Write failing test for beat-based crossfade in mix_with_curves()**

Add to `tests/test_mix_with_curves.py`:

```python
def test_mix_with_curves_beat_based_crossfade(engine, mock_tracks, tmp_path):
    """mix_with_curves uses beat-based crossfade calculation."""
    # mock_tracks have BPM 120, 124, 128 - first track is 120
    # 16 beats at 120 BPM = 16 * 60000 / 120 = 8000ms
    output = str(tmp_path / "output_beats.mp3")
    result = engine.mix_with_curves(mock_tracks, output_path=output, crossfade_beats=16)

    assert result == output
    assert os.path.exists(output)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_mix_with_curves.py::test_mix_with_curves_beat_based_crossfade -v`
Expected: FAIL with TypeError for unexpected keyword argument

- [ ] **Step 3: Update mix_with_curves() signature and calculation**

Modify `autodj/engines/pydub_engine.py` starting at line 202:

Replace the function signature and early lines:
```python
# OLD (line 202-208):
def mix_with_curves(
    self,
    tracks: List[TrackMetadata],
    output_path: str = "mix.mp3",
    use_eq: bool = True,
    crossfade_duration: float = 5.0
) -> str:

# NEW:
def mix_with_curves(
    self,
    tracks: List[TrackMetadata],
    output_path: str = "mix.mp3",
    use_eq: bool = True,
    crossfade_beats: int = 16
) -> str:
```

Update the docstring (line 209-225) to reflect new parameter.

Replace the calculation at line 231:
```python
# OLD (line 229-231):
combined_mix = None
current_bpm = tracks[0].bpm
crossfade_ms = int(crossfade_duration * 1000)

# NEW:
combined_mix = None
current_bpm = tracks[0].bpm
master_bpm = tracks[0].bpm

# Validate crossfade_beats and calculate duration
if crossfade_beats <= 0:
    crossfade_beats = 16
crossfade_ms = int(crossfade_beats * 60000 / master_bpm)
```

Remove the redundant `master_bpm = tracks[0].bpm` assignment inside the loop (around line 259) since it's now defined earlier.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_mix_with_curves.py::test_mix_with_curves_beat_based_crossfade -v`
Expected: PASS

- [ ] **Step 5: Update the existing custom crossfade test**

Modify `tests/test_mix_with_curves.py` lines 78-87:

```python
# OLD:
def test_mix_with_curves_custom_crossfade(engine, mock_tracks, tmp_path):
    """mix_with_curves accepts custom crossfade duration."""
    output = str(tmp_path / "output_custom.mp3")
    result = engine.mix_with_curves(
        mock_tracks,
        output_path=output,
        crossfade_duration=5.0
    )
    assert result == output

# NEW:
def test_mix_with_curves_custom_beats(engine, mock_tracks, tmp_path):
    """mix_with_curves accepts custom crossfade_beats."""
    # 8 beats at 120 BPM = 4000ms
    output = str(tmp_path / "output_custom.mp3")
    result = engine.mix_with_curves(
        mock_tracks,
        output_path=output,
        crossfade_beats=8
    )
    assert result == output
```

- [ ] **Step 6: Run all mix_with_curves tests**

Run: `pytest tests/test_mix_with_curves.py -v`
Expected: All PASS

- [ ] **Step 7: Commit mix_with_curves() changes**

```bash
git add autodj/engines/pydub_engine.py tests/test_mix_with_curves.py
git commit -m "feat: add beat-based crossfade to mix_with_curves() method"
```

---

## Chunk 2: CLI Changes

### Task 4: Update CLI Arguments

**Files:**
- Modify: `autodj/cli.py:193-200`
- Test: `tests/test_cli_style.py` (append to existing file)

- [ ] **Step 1: Write test for new CLI flag --crossfade-beats**

Append to `tests/test_cli_style.py`:

```python
def test_spin_crossfade_beats_in_help():
    """spin command has --crossfade-beats option."""
    from autodj.cli import main
    import sys
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        sys.argv = ['autodj', 'spin', '--help']
        try:
            main()
        except SystemExit:
            pass
        help_output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout

    assert '--crossfade-beats' in help_output or 'crossfade-beats' in help_output.lower()

def test_spin_no_eq_in_help():
    """spin command has --no-eq option."""
    from autodj.cli import main
    import sys
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        sys.argv = ['autodj', 'spin', '--help']
        try:
            main()
        except SystemExit:
            pass
        help_output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout

    assert '--no-eq' in help_output or 'no-eq' in help_output.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_cli_style.py::test_spin_crossfade_beats_in_help tests/test_cli_style.py::test_spin_no_eq_in_help -v`
Expected: FAIL (flags don't exist yet)

- [ ] **Step 3: Add --crossfade-beats argument to CLI**

Modify `autodj/cli.py` after line 199 (after --style argument):

```python
spin_parser.add_argument("--crossfade-beats", type=int, default=16,
                         help="Crossfade duration in beats (default: 16)")
```

- [ ] **Step 4: Replace --eq with --no-eq**

Modify `autodj/cli.py` line 197:

```python
# OLD:
spin_parser.add_argument("--eq", action="store_true", help="Use EQ crossfade for transitions")

# NEW:
spin_parser.add_argument("--no-eq", action="store_true",
                         help="Disable EQ crossfade (use standard linear crossfade)")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_cli_style.py::test_spin_crossfade_beats_in_help tests/test_cli_style.py::test_spin_no_eq_in_help -v`
Expected: PASS

- [ ] **Step 6: Commit CLI argument changes**

```bash
git add autodj/cli.py tests/test_cli_style.py
git commit -m "feat: add --crossfade-beats and --no-eq CLI flags"
```

### Task 5: Update cmd_spin() Logic

**Files:**
- Modify: `autodj/cli.py:30-66`

- [ ] **Step 1: Update cmd_spin() to use new flags**

Modify `autodj/cli.py` lines 58-66:

```python
    # BEFORE:
    if args.eq:
        print("Using EQ crossfade for smoother transitions...")
        output_path = engine.mix_with_curves(sequence, args.output, use_eq=True)
    else:
        output_path = engine.mix(sequence, args.output)

    # AFTER:
    crossfade_beats = args.crossfade_beats

    if args.no_eq:
        print(f"Using standard crossfade ({crossfade_beats} beats at {sequence[0].bpm:.1f} BPM)...")
        output_path = engine.mix(sequence, args.output, crossfade_beats=crossfade_beats)
    else:
        print(f"Using EQ crossfade ({crossfade_beats} beats at {sequence[0].bpm:.1f} BPM)...")
        output_path = engine.mix_with_curves(sequence, args.output, use_eq=True,
                                             crossfade_beats=crossfade_beats)
```

- [ ] **Step 2: Add validation for crossfade_beats**

Add after the style detection block (around line 41):

```python
    # Validate crossfade_beats
    if args.crossfade_beats <= 0:
        print(f"Error: crossfade-beats must be positive, got {args.crossfade_beats}")
        sys.exit(1)
```

- [ ] **Step 3: Commit cmd_spin() changes**

```bash
git add autodj/cli.py
git commit -m "feat: wire up beat-based crossfade and EQ-as-default in CLI"
```

---

## Chunk 3: Integration Testing

### Task 6: Integration Tests

**Files:**
- Modify: `tests/test_integration.py`

- [ ] **Step 1: Read existing test_integration.py to understand patterns**

Run: `cat tests/test_integration.py | head -100`
Understand the existing test setup patterns for creating mock tracks and databases.

- [ ] **Step 2: Write integration test for default behavior**

Append to `tests/test_integration.py`:

```python
def test_spin_default_eq_crossfade(tmp_path):
    """spin command uses EQ crossfade by default with 16 beats."""
    import sys
    from autodj.cli import main
    from autodj.database import Database
    from autodj.models import TrackMetadata
    from pydub import AudioSegment
    import numpy as np

    # Create test database with tracks
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)

    # Create simple audio files
    for i, bpm in enumerate([120, 124]):
        sr = 44100
        duration = 5
        t = np.linspace(0, duration, int(sr * duration))
        samples = np.sin(2 * np.pi * 440 * t)
        samples = (samples * 32767 * 0.5).astype(np.int16)
        audio = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)
        path = str(tmp_path / f"track{i}.mp3")
        audio.export(path, format="mp3")

        track = TrackMetadata(
            path=path, bpm=float(bpm), key="Am",
            energy_profile=[0.5] * 100, cue_points=[2.0, 4.0]
        )
        db.upsert(track)

    db.close()

    # Run spin command
    output_path = str(tmp_path / "mix.mp3")
    sys.argv = ["autodj", "spin", "--db", db_path, "--count", "2", "--output", output_path]
    main()

    # Verify output exists
    assert os.path.exists(output_path)
```

- [ ] **Step 3: Write integration test for --no-eq flag**

Append to `tests/test_integration.py`:

```python
def test_spin_no_eq_flag(tmp_path):
    """spin command respects --no-eq flag."""
    import sys
    from autodj.cli import main
    from autodj.database import Database
    from autodj.models import TrackMetadata
    from pydub import AudioSegment
    import numpy as np

    # Create test database (same setup as above)
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)

    for i, bpm in enumerate([120, 124]):
        sr = 44100
        duration = 5
        t = np.linspace(0, duration, int(sr * duration))
        samples = np.sin(2 * np.pi * 440 * t)
        samples = (samples * 32767 * 0.5).astype(np.int16)
        audio = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)
        path = str(tmp_path / f"track{i}.mp3")
        audio.export(path, format="mp3")

        track = TrackMetadata(
            path=path, bpm=float(bpm), key="Am",
            energy_profile=[0.5] * 100, cue_points=[2.0, 4.0]
        )
        db.upsert(track)

    db.close()

    output_path = str(tmp_path / "mix_no_eq.mp3")
    sys.argv = ["autodj", "spin", "--db", db_path, "--count", "2", "--no-eq", "--output", output_path]
    main()

    assert os.path.exists(output_path)
```

- [ ] **Step 4: Write integration test for --crossfade-beats flag**

Append to `tests/test_integration.py`:

```python
def test_spin_custom_crossfade_beats(tmp_path):
    """spin command respects --crossfade-beats flag."""
    import sys
    from autodj.cli import main
    from autodj.database import Database
    from autodj.models import TrackMetadata
    from pydub import AudioSegment
    import numpy as np

    # Create test database (same setup)
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)

    for i, bpm in enumerate([120, 124]):
        sr = 44100
        duration = 5
        t = np.linspace(0, duration, int(sr * duration))
        samples = np.sin(2 * np.pi * 440 * t)
        samples = (samples * 32767 * 0.5).astype(np.int16)
        audio = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)
        path = str(tmp_path / f"track{i}.mp3")
        audio.export(path, format="mp3")

        track = TrackMetadata(
            path=path, bpm=float(bpm), key="Am",
            energy_profile=[0.5] * 100, cue_points=[2.0, 4.0]
        )
        db.upsert(track)

    db.close()

    output_path = str(tmp_path / "mix_8beats.mp3")
    sys.argv = ["autodj", "spin", "--db", db_path, "--count", "2", "--crossfade-beats", "8", "--output", output_path]
    main()

    assert os.path.exists(output_path)
```

- [ ] **Step 5: Run integration tests**

Run: `pytest tests/test_integration.py -v`
Expected: All PASS

- [ ] **Step 6: Run full test suite**

Run: `pytest tests/ -v`
Expected: All PASS

- [ ] **Step 7: Commit integration tests**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests for beat-based crossfade"
```

---

## Chunk 4: Final Validation

### Task 7: Manual Testing and Final Commit

- [ ] **Step 1: Run manual test with default settings**

```bash
python -m autodj.cli spin --count 3 --output test_default.mp3
# Verify output shows "Using EQ crossfade (16 beats at X BPM)"
```

- [ ] **Step 2: Run manual test with custom beats**

```bash
python -m autodj.cli spin --count 3 --crossfade-beats 8 --output test_8beats.mp3
# Verify output shows "Using EQ crossfade (8 beats at X BPM)"
```

- [ ] **Step 3: Run manual test with --no-eq**

```bash
python -m autodj.cli spin --count 3 --no-eq --output test_no_eq.mp3
# Verify output shows "Using standard crossfade (16 beats at X BPM)"
```

- [ ] **Step 4: Verify invalid crossfade_beats is rejected**

```bash
python -m autodj.cli spin --count 3 --crossfade-beats 0
# Should exit with error message: "Error: crossfade-beats must be positive"
```

- [ ] **Step 5: Clean up test files**

```bash
rm -f test_default.mp3 test_8beats.mp3 test_no_eq.mp3
```

- [ ] **Step 6: Final commit with all changes**

```bash
git add -A
git commit -m "feat: implement beat-based crossfade with EQ as default

- Change crossfade from fixed 5s to beat-based duration (default 16 beats)
- Make EQ crossfade the default, add --no-eq to disable
- Add --crossfade-beats CLI flag for customization
- Update AudioEngine interface with crossfade_beats parameter
"
```

- [ ] **Step 7: Push to remote**

```bash
git push
```