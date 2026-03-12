# AutoDJ Script Design

**Date:** 2026-03-11
**Status:** Approved

## Goal
Create a basic AutoDJ script with `scan` (analysis) and `spin` (mixing) modes. The system should identify matching tracks based on BPM, key, and energy, and perform seamless transitions between them.

## Architecture
The system uses a **Plugin-based Provider Pattern** to allow for future integration of advanced libraries like `essentia` or `pyo`.

### Core Components
1. **`FeatureProvider` (Interface):** Defines methods for audio analysis.
   - Initial Implementation: `LibrosaFeatureProvider` (uses `librosa`).
2. **`AudioEngine` (Interface):** Defines methods for audio manipulation and playback/export.
   - Initial Implementation: `PydubAudioEngine` (uses `pydub`).
3. **`TrackMetadata`:** Data structure for storing path, BPM, key (Camelot), energy profile, and phrase-aligned cue points.
4. **`Database`:** Simple JSON file (`metadata.json`) to persist track features.

## Data Flow

### Scan Mode (Analysis)
1. **Directory Traversal:** Recursively scan folders for audio files.
2. **Feature Extraction:**
   - **BPM & Beat Tracking:** Calculate tempo and beat timestamps.
   - **Key Detection:** Estimate musical key and convert to Camelot scale.
   - **Energy Profiling:** Calculate RMS energy to find "build-ups" and "drops".
   - **Phrase Detection:** Identify 8/16/32 bar boundaries based on onsets.
3. **Persistence:** Save metadata for all scanned tracks.

### Spin Mode (Mixing)
1. **Candidate Selection:** Filter the database for tracks matching the current track's BPM (±5%) and Key (harmonic matching).
2. **Selection Logic:** Rank candidates by energy compatibility (e.g., transition from a high-energy outro to a rising-energy intro).
3. **Alignment & Mixing:**
   - **Tempo Sync:** Time-stretch the next track to match the current BPM.
   - **Beat Alignment:** Offset the start of the next track to align its "one" with the current track's phrase boundary.
   - **Crossfade:** Perform a 16-bar crossfade using `pydub`.
4. **Output:** Generate a continuous `mix.mp3`.

## Future Extensions
- **Real-time Playback:** Integrate `pyo` or `sounddevice` for live sets.
- **Advanced Analysis:** Swap in `Essentia` for more accurate MIR features.
- **Multi-track Layering:** Support 3-4 simultaneous tracks.

## Success Criteria
- [ ] Successfully scan a directory and generate `metadata.json`.
- [ ] Successfully generate a mix of at least 3 tracks with beat-matched transitions.
- [ ] Transitions occur at phrase boundaries (detected via energy/onsets).
