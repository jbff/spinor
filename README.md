# AutoDJ

A professional-grade autonomous audio mixing system that uses signal processing and music theory to create seamless DJ sets.

## Features

- **Audio Analysis:** Extracts BPM, Key (Camelot scale), Energy profile, and phrase-aligned cue points using Librosa or Essentia.
- **Intelligent Selection:** Matches tracks based on harmonic compatibility (Camelot wheel), BPM filtering (±5% range), and gradual energy build-ups.
- **Professional Mixing Engine:**
  - Tempo-matched crossfades with automatic gain normalization
  - EQ crossfade technique (bass swap) for smoother transitions
  - Tempo curves for gradual BPM transitions
  - Structure-aware mixing using drops, breakdowns, and intro/outro detection
- **SQLite Database:** Persistent storage with incremental scanning (only analyze new/modified files).
- **Modular Architecture:** Plugin-based design for easy extension.

## Installation

### Prerequisites

- **Python 3.10+**
- **FFmpeg:** Required by `pydub` for audio manipulation.
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/spinor.git
   cd spinor
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Install Essentia for enhanced analysis:
   ```bash
   pip install essentia
   ```
   Essentia provides professional-grade audio analysis including:
   - More accurate BPM detection with confidence scores
   - Key detection with major/minor mode
   - Danceability estimation
   - Structure analysis (drops, breakdowns, intro/outro)

4. (Optional) Install the package in editable mode:
   ```bash
   pip install -e .
   ```

## Usage

AutoDJ operates in three primary modes: `scan` (database building), `spin` (mix generation), and `db` (database management).

### 1. Scan Mode (Analysis)

Scan a directory and analyze audio files. Results are stored in a SQLite database for persistence.

```bash
# Using SQLite database (recommended)
python -m autodj.cli scan --dir /path/to/music --db music.db

# Legacy JSON output
python -m autodj.cli scan --dir /path/to/music --output metadata.json
```

Options:
- `--dir`: **(Required)** Path to the directory containing audio files.
- `--db`: SQLite database path for persistent storage.
- `--output`: JSON output file (legacy mode, ignored if `--db` used).
- `--threads`: Number of parallel analysis threads.
- `--force`: Force re-analysis of all files (ignore cache).
- `--librosa`: Use Librosa instead of Essentia (if both installed).

### 2. Spin Mode (Mixing)

Generate a DJ mix from analyzed tracks.

```bash
# Using database
python -m autodj.cli spin --db music.db --count 10 --output mix.mp3

# Using JSON metadata (legacy)
python -m autodj.cli spin --metadata metadata.json --count 10 --output mix.mp3

# With EQ crossfade for smoother transitions
python -m autodj.cli spin --db music.db --count 10 --output mix.mp3 --eq
```

Options:
- `--db`: SQLite database path.
- `--metadata`: JSON metadata file (if not using database).
- `--count`: Number of tracks to include (default: 5).
- `--output`: Output file path (default: `mix.mp3`).
- `--start`: Starting track path (optional).
- `--eq`: Use EQ crossfade for bass-swap transitions.

### 3. Database Commands

Manage the track database:

```bash
# Show statistics
python -m autodj.cli db --db music.db stats

# List tracks
python -m autodj.cli db --db music.db list

# Filter by key
python -m autodj.cli db --db music.db list --key Am

# Filter by BPM range
python -m autodj.cli db --db music.db list --bpm-min 120 --bpm-max 128

# Search by filename
python -m autodj.cli db --db music.db search --query "trackname"

# Remove tracks with missing files
python -m autodj.cli db --db music.db prune --dry-run
```

## How it Works

### Analysis (Librosa / Essentia)

Both providers analyze each track's spectral content to extract:

- **BPM:** Tempo detection with confidence score (Essentia only)
- **Key:** Musical key with major/minor mode (Essentia provides confidence)
- **Energy Profile:** RMS-based energy curve across the track
- **Cue Points:** Phrase boundaries every 32 beats
- **Structure:** Drops, breakdowns, intro end, outro start (Essentia only)

### Selection (Spinner)

The `Spinner` implements intelligent track matching:

1. **BPM Filter:** Only considers tracks within ±5% of current tempo
2. **Harmonic Match:** Prioritizes compatible tracks on the **Camelot Wheel**
3. **Energy Ranking:** Prefers tracks with slightly higher energy for gradual builds

### Mixing (Pydub Audio Engine)

The `PydubAudioEngine` creates seamless transitions:

1. **Tempo Sync:** Time-stretches incoming track to match current BPM
2. **Structure Awareness:** Uses detected drops, breakdowns for mix points
3. **EQ Crossfade:** Optionally swaps bass lines during transitions
4. **Tempo Curves:** Gradual BPM transitions between tracks

## Project Structure

```
autodj/
├── cli.py              # Command-line interface
├── database.py         # SQLite database management
├── engines/
│   └── pydub_engine.py # Audio mixing engine
├── interfaces.py       # Abstract base classes
├── models.py           # Data models (TrackMetadata)
├── providers/
│   ├── __init__.py     # Provider factory
│   ├── librosa_provider.py  # Librosa analysis
│   └── essentia_provider.py  # Essentia analysis
├── scanner.py          # Directory scanner with incremental support
├── spinner.py          # DJ track selection logic
└── tempo_curve.py      # Smooth tempo transition curves
```

## Example Workflow

```bash
# 1. Scan your music library
python -m autodj.cli scan --dir ~/Music --db my_library.db

# 2. Check what was analyzed
python -m autodj.cli db --db my_library.db stats
python -m autodj.cli db --db my_library.db list --key Am

# 3. Generate a mix with EQ transitions
python -m autodj.cli spin --db my_library.db --count 10 --output dj_set.mp3 --eq

# 4. Add new music later (only analyzes new files)
python -m autodj.cli scan --dir ~/Music --db my_library.db
```

## License

MIT