# AutoDJ

Analyzes a music library, picks tracks that go together, and renders them into one beat-matched DJ mix.

## Features

- **Analysis:** exact tempo and beat grid, bars and phrases, key, loudness, energy, and the arrangement (intro, breakdowns, drops, outro).
- **Selection:** matches tempo, key (Camelot wheel), energy and danceability, and avoids playing two versions of the same song.
- **Mixing:**
  - Beats and bars of both tracks line up during the crossfade
  - Each crossfade ends where the old track's main part stops and the new one's begins
  - The bass changes over on a single beat, once the new track's bass is there
  - Every track plays at the same loudness, with a limiter instead of clipping
- **Incremental scanning:** results are kept in SQLite, and only new or changed files are analyzed.

The analysis assumes dance music with a constant tempo. Tracks without a steady beat, such as live recordings, are faded without aligning beats.

## Installation

You need **Python 3.13+** and **FFmpeg** (macOS: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`). An FFmpeg with the `rubberband` filter sounds best; `ffmpeg -filters` lists it.

```bash
uv sync
```

or

```bash
pip install -r requirements.txt
```

Essentia is recommended but optional. Without it, Librosa does the analysis: keys are less reliable, and there is no tempo confidence or danceability.

## Usage

There are three commands: `scan` analyzes music, `spin` renders a mix, and `db` manages the database. The global option `--db` names the SQLite database (default: `music.db`) and goes before the command.

### Scan

```bash
python -m autodj.cli --db music.db scan --dir /path/to/music
```

- `--dir`: **(Required)** Folder to scan, including subfolders and linked folders.
- `--threads`: Number of parallel workers (default: up to 8). Each needs about 500 MB, and up to 2.5 GB for an hour-long file.
- `--force`: Analyze all files again, also those that failed before.
- `--librosa`: Use Librosa even if Essentia is installed. Existing Essentia results are kept unless `--force` is given.

Files that cannot be decoded are reported once and then left alone until they change.

### Spin

```bash
python -m autodj.cli --db music.db spin --count 10 --output mix.mp3

# Fade the bass like everything else instead of swapping it
python -m autodj.cli --db music.db spin --count 10 --output mix.mp3 --no-eq

# See why each track was selected
python -m autodj.cli --db music.db spin --count 10 --verbose
```

- `--count`: Number of tracks (default: 5).
- `--output`: Output file (default: `mix.mp3`). The extension sets the format: mp3 (320 kbit/s), wav, flac, ogg, aiff or m4a.
- `--start`: Path of the first track (optional). It sets the tempo of the whole mix.
- `--style`: `journey` (energy builds, peaks and winds down) or `contextual` (steady energy). Default: `journey` up to 12 tracks.
- `--crossfade-beats`: Crossfade length in beats (default: 16).
- `--no-eq`: Use a plain crossfade instead of the bass swap.
- `--max-minutes`: Leave out longer files, such as recorded sets (default: 15).
- `--seed`: Every run picks different tracks and prints its seed. Pass that number to get the same choice again.
- `--verbose`: Show the candidates and scores behind each selection.

### Database

```bash
# Show statistics
python -m autodj.cli --db music.db db stats

# List tracks
python -m autodj.cli --db music.db db list

# Filter by key, by name or Camelot code
python -m autodj.cli --db music.db db list --key Am
python -m autodj.cli --db music.db db list --key 8A

# Filter by BPM range
python -m autodj.cli --db music.db db list --bpm-min 120 --bpm-max 128

# Search by file name or key
python -m autodj.cli --db music.db db search --query "trackname"

# Remove tracks with missing files
python -m autodj.cli --db music.db db prune --dry-run
```

`db prune` refuses to run if most files are missing, because that usually means a drive is not mounted. `--force` overrides this.

## How it works

### Analysis

Essentia or Librosa reports rough beats and the key. `analysis.py` does the rest from the audio:

1. **Beat grid:** finds the one tempo at which the hits of the whole track coincide, and puts beat 1 on the kick drum.
2. **Bars and phrases:** sections start on a downbeat, so the beats where the arrangement changes show where bars begin.
3. **Arrangement:** bars that reach the level and bass of the fuller parts form the main part. What comes before and after is intro and outro, and pauses of four bars or more are breakdowns. A drop is where the main part returns.
4. **Energy:** how busy the music is, independent of how loud it was mastered.

### Selection

1. **Opener:** a track with a certain tempo that many others share, and the energy its mix style starts with.
2. **Next track:** within ±6% of the opener's tempo (half and double tempo count) and in a compatible key. If there is none, any key, and then the nearest tempo.
3. **Score:** energy for this point of the mix, danceability and confidence, less penalties for stretching and for distant keys.

### Mixing

1. Every track is stretched to the opener's tempo at constant pitch. Beyond ±8% a track plays at its own tempo instead.
2. A track is left at its last breakdown if that comes after 60% of its length, otherwise at the outro. It is never left at a drop.
3. The beats are aligned by the grid, then fine-tuned by comparing the kick drums.

## Project structure

```
autodj/
├── cli.py              # Command-line interface
├── audio.py            # Decoding, loudness and export with FFmpeg
├── analysis.py         # Beat grid, bars, arrangement, energy
├── scanner.py          # Finds and analyzes new files
├── isolation.py        # Crash-safe analysis processes
├── providers/          # Beats and key from Essentia or Librosa
├── database.py         # SQLite storage
├── spinner.py          # Track selection
├── harmonic.py         # Key names and Camelot matching
├── energy_arc.py       # Energy curve of a journey mix
├── transitions.py      # Where and how tracks are joined
├── engines/
│   └── mix_engine.py   # Renders the mix
├── interfaces.py       # Abstract base classes
└── models.py           # Track metadata and mix styles
```

## Development

```bash
uv run pytest
```

## License

MIT
