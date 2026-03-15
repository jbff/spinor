# Beat-Based Crossfade Design

## Problem

The current crossfade implementation uses a fixed 5-second duration for all transitions. This doesn't account for tempo — at 100 BPM, 5 seconds is ~8 beats, while at 140 BPM it's ~11.5 beats. A beat-based approach makes transitions rhythmically consistent across tempos.

## Solution

Calculate crossfade duration based on a configurable number of beats using the master BPM at the mix point.

## Breaking Changes

1. **Default behavior change**: Users previously getting standard crossfade (no flag) will now get EQ crossfade by default. This produces audibly different output.

2. **Flag change**: `--eq` flag is replaced by `--no-eq`. Existing scripts using `--eq` will error. Users should:
   - Remove `--eq` entirely to keep EQ crossfade (new default)
   - Add `--no-eq` to disable EQ and use standard crossfade

## Changes

### 1. Beat-Based Timing Calculation

**Formula:**
```
crossfade_ms = beats × 60000 / master_bpm
```

**Example durations:**
- 16 beats at 128 BPM = 7.5 seconds
- 16 beats at 100 BPM = 9.6 seconds
- 16 beats at 140 BPM = 6.86 seconds
- 8 beats at 128 BPM = 3.75 seconds

### 2. CLI Changes

**New flag: `--crossfade-beats`**
- Default: 16
- Type: int
- Description: "Crossfade duration in beats (default: 16)"

**Changed flag: `--eq` → `--no-eq`**
- Inverted logic: EQ crossfade is now default
- Use `--no-eq` to disable and use standard linear crossfade
- Remove existing `--eq` flag entirely

### 3. Engine Changes (`autodj/engines/pydub_engine.py`)

**`mix()` method:**
- Add `crossfade_beats: int = 16` parameter
- Remove hardcoded `crossfade_ms = 5000`
- Calculate `crossfade_ms = int(crossfade_beats * 60000 / target_bpm)` where `target_bpm` is already defined as `tracks[0].bpm` (line 29)
- Apply calculation at line 33

**`mix_with_curves()` method:**
- Add `crossfade_beats: int = 16` parameter
- Replace `crossfade_duration: float = 5.0` with beat-based calculation
- Calculate `crossfade_ms = int(crossfade_beats * 60000 / master_bpm)` where `master_bpm` is defined at line 259

### 4. CLI Handler Changes (`autodj/cli.py`)

**Update argument definitions:**
```python
# Add new flag
spin_parser.add_argument("--crossfade-beats", type=int, default=16,
                         help="Crossfade duration in beats (default: 16)")

# Replace --eq with --no-eq (inverted logic)
spin_parser.add_argument("--no-eq", action="store_true",
                         help="Disable EQ crossfade (use standard linear crossfade)")
```

**Update `cmd_spin()`:**
```python
# Before (lines 58-62):
if args.eq:
    print("Using EQ crossfade for smoother transitions...")
    output_path = engine.mix_with_curves(sequence, args.output, use_eq=True)
else:
    output_path = engine.mix(sequence, args.output)

# After:
if args.no_eq:
    print(f"Using standard crossfade ({args.crossfade_beats} beats)...")
    output_path = engine.mix(sequence, args.output, crossfade_beats=args.crossfade_beats)
else:
    print(f"Using EQ crossfade ({args.crossfade_beats} beats)...")
    output_path = engine.mix_with_curves(sequence, args.output, use_eq=True,
                                          crossfade_beats=args.crossfade_beats)
```

### 5. Interface Changes (`autodj/interfaces.py`)

**Update `AudioEngine` interface:**
- Add `crossfade_beats: int = 16` parameter to `mix()` and `mix_with_curves()` signatures

### 6. Input Validation

**CLI validation in `cmd_spin()`:**
- Check if `args.crossfade_beats <= 0`
- Print error and exit with code 1: "Error: crossfade-beats must be positive"

**Engine fallback (defensive):**
- If `crossfade_beats <= 0`, use default of 16
- This handles edge cases where CLI validation is bypassed

## Usage Examples

```bash
# Default: 16-beat EQ crossfade
autodj spin --count 5 --output mix.mp3

# Shorter 8-beat crossfade
autodj spin --count 5 --crossfade-beats 8

# Longer 32-beat crossfade
autodj spin --count 5 --crossfade-beats 32

# Disable EQ (use standard linear crossfade)
autodj spin --count 5 --no-eq

# Combine: 8-beat linear crossfade
autodj spin --count 5 --crossfade-beats 8 --no-eq
```

## Edge Cases

1. **Very short tracks:** If calculated crossfade exceeds available audio, clamp to available duration (existing behavior at lines 81-83 and 300-303)

2. **BPM edge cases:** If BPM is 0 or invalid, fall back to 5-second crossfade with warning message

3. **Zero or negative beats:**
   - CLI validates and rejects with error message
   - Engine falls back to default of 16 if beats <= 0 (defensive)

## Files Modified

1. `autodj/cli.py` — CLI argument changes, validation, cmd_spin logic
2. `autodj/engines/pydub_engine.py` — Beat-based calculation in both mix methods
3. `autodj/interfaces.py` — Interface signature updates

## Testing

1. Generate mixes at different BPMs (100, 128, 140) and verify crossfade timing
2. Test with `--crossfade-beats 8`, `--crossfade-beats 16`, `--crossfade-beats 32`
3. Verify `--no-eq` produces standard linear crossfade
4. Verify default behavior uses EQ crossfade with 16 beats
5. Test edge cases: `--crossfade-beats 0`, `--crossfade-beats -5`