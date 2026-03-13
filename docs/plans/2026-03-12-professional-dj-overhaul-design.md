# AutoDJ Professional DJ Overhaul Design

**Date:** 2026-03-12
**Status:** Approved

## Goal

Transform AutoDJ from a basic beat-matching script into a professional DJ tool with intelligent tempo transitions, drop-aware mixing, EQ crossfades, and persistent SQLite database storage.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        CLI (cli.py)                          │
│   Commands: scan, spin, db (query/manage database)          │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    Core Services                             │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────────┐  │
│  │  Database   │  │   Spinner     │  │   MixingEngine     │  │
│  │  (SQLite)   │  │  (Selection)  │  │  (TempoCurves+EQ)  │  │
│  └─────────────┘  └──────────────┘  └────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    Analysis Layer                            │
│  ┌─────────────────────────────────────────────────────────┐│
│  │              EssentiaFeatureProvider                     ││
│  │  BPM │ Key(Confidence) │ Drops │ Energy │ Danceability  ││
│  └─────────────────────────────────────────────────────────┘│
│  ┌─────────────────────────────────────────────────────────┐│
│  │              LibrosaFeatureProvider (fallback)           ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. SQLite Database

Persistent storage with incremental updates.

```sql
CREATE TABLE tracks (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,

    -- Musical features
    bpm REAL NOT NULL,
    bpm_confidence REAL,
    key TEXT NOT NULL,
    key_confidence REAL,
    key_mode TEXT,

    -- Energy & Structure
    energy_profile BLOB,
    danceability REAL,

    -- Mix points
    drop_times BLOB,
    breakdown_times BLOB,
    intro_end REAL,
    outro_start REAL,
    cue_points BLOB,

    -- File tracking
    file_mtime REAL,
    file_hash TEXT,
    analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_bpm ON tracks(bpm);
CREATE INDEX idx_key ON tracks(key);
CREATE INDEX idx_path ON tracks(path);
```

**Features:**
- Incremental scanning (only analyze new/modified files)
- Location: `~/.autodj/tracks.db` (configurable)
- `db` command for management: stats, list, search, rebuild, prune

### 2. Essentia Analysis Provider

Primary analyzer with superior accuracy for electronic music.

**Extracted Features:**
- **BPM:** `RhythmExtractor2013` with confidence score
- **Key:** `KeyExtractor` with mode and confidence
- **Drops/Breakdowns:** `NoveltyCurve` + energy analysis
- **Structure:** Intro/outro detection, phrase boundaries
- **Danceability:** Score for energy ranking

**Fallback:** LibrosaFeatureProvider if Essentia unavailable

### 3. Mixing Engine with Tempo Curves

**Tempo Transition Strategy:**
1. Pre-mix ramp: Adjust outgoing track tempo toward target (last 8-16 beats)
2. Crossfade: Both tracks at matched tempo
3. Post-mix ramp: Bring incoming track to natural tempo (first 8-16 beats)

**Maximum Tempo Change:** ±6% (configurable) to avoid artifacts

**EQ Mixing:**
- Low-shelf filter on outgoing track during crossfade
- High-pass on incoming track, bring bass in after crossfade
- Classic DJ technique for clean transitions

**Drop-Aware Mixing:**
- Start mixing just before detected drops
- Time crossfades to outro sections
- Prefer breakdown → drop transitions for energy builds

### 4. Enhanced Track Selection (Spinner)

**Selection Criteria:**
- Harmonic matching (Camelot wheel)
- BPM proximity with tempo curve support
- Energy arc management (build/flat/journey profiles)
- Drop/structure awareness

**New Options:**
- `--bpm-range X-Y`: Constrain tempo window
- `--style progressive/techno/trance`: Transition presets
- `--energy-arc build/flat/journey`: Energy flow control
- `--dry-run`: Preview without rendering

### 5. CLI Commands

```bash
# Scan (incremental)
autodj scan --dir ~/Music/EDM --db ~/.autodj/tracks.db

# Spin with options
autodj spin --count 10 --output my_set.mp3 \
            --bpm-range 124-128 --style progressive

# Database management
autodj db stats
autodj db list --key 8A
autodj db search "tiesto"
autodj db rebuild
autodj db prune
```

## Dependencies

**New:**
- `essentia` - Advanced audio analysis
- `essentia-tensorflow` - ML models for key/BPM

**Existing:**
- `librosa` - Fallback analysis
- `pydub` - Audio manipulation
- `numpy`, `scipy` - Math operations

## File Structure

```
autodj/
├── __init__.py
├── cli.py              # Updated with db commands
├── models.py           # Enhanced TrackMetadata
├── interfaces.py       # Updated interfaces
├── database.py         # NEW: SQLite management
├── scanner.py          # Updated: incremental scanning
├── spinner.py          # Updated: tempo-aware selection
├── providers/
│   ├── __init__.py
│   ├── librosa_provider.py    # Fallback
│   └── essentia_provider.py   # NEW: Primary
└── engines/
    ├── __init__.py
    └── pydub_engine.py  # Updated: tempo curves + EQ
```

## Success Criteria

- [ ] SQLite database persists tracks across sessions
- [ ] Incremental scanning only analyzes new/modified files
- [ ] Essentia provides accurate BPM, key, and drop detection
- [ ] Tempo curves create smooth transitions between different BPMs
- [ ] EQ mixing produces professional-sounding crossfades
- [ ] Mix respects detected drops and structure
- [ ] CLI supports database management commands