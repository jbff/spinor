"""AutoDJ CLI - Command line interface for DJ mix generation."""

import argparse
import os
import random
import sqlite3
import sys
import unicodedata

from autodj import audio
from autodj.database import Database
from autodj.engines.mix_engine import MixEngine
from autodj.harmonic import canonical_key
from autodj.interfaces import ANALYSIS_VERSION
from autodj.models import MixStyle
from autodj.providers import get_provider
from autodj.scanner import DEFAULT_WORKERS, Scanner
from autodj.spinner import Spinner


def positive_int(text: str) -> int:
    """Argument type for whole numbers from 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def musical_key(text: str) -> str:
    """Argument type for key names and Camelot codes."""
    key = canonical_key(text)
    if not key:
        raise argparse.ArgumentTypeError(f"unknown key {text!r}; use a name like Am or a Camelot code like 8A")
    return key


def track_key(row: dict) -> str:
    """Key of a database row, including its mode."""
    return canonical_key(row.get('key'), row.get('key_mode')) or '?'


def print_rows(rows: list, limit: int):
    """Print database rows as a numbered list."""
    for i, row in enumerate(rows[:limit], 1):
        print(f"{i}. {os.path.basename(row['path'])} ({row['bpm']:.1f} BPM, {track_key(row)})")
    if len(rows) > limit:
        print(f"... and {len(rows) - limit} more")


def fail(message: str):
    """Print an error and end the program."""
    print(f"Error: {message}")
    sys.exit(1)


def cmd_scan(args):
    """Handle the scan command."""
    if not os.path.isdir(args.dir):
        fail(f"{args.dir} is not a directory.")

    provider = get_provider(prefer_essentia=not args.librosa)
    db = Database(args.db)
    print(f"Scanning {args.dir} with {provider.analyzer.split('-')[0]}, storing in {args.db}...")
    Scanner(provider=provider, database=db).scan_directory(
        args.dir, num_threads=args.threads, force_reanalyze=args.force)
    print(f"Database now has {db.count()} tracks.")
    db.close()


def check_output(path: str, library: list):
    """Refuse an output path that would only fail, or do damage, after rendering."""
    audio.export_options(path)
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        fail(f"the folder {folder} does not exist.")
    if os.path.realpath(path) in {os.path.realpath(t.path) for t in library}:
        fail(f"{path} is a track of the library and would be overwritten.")


def cmd_spin(args):
    """Handle the spin command."""
    if args.style:
        style = MixStyle(args.style)
        print(f"Using requested mix style: {style.value}")
    else:
        style = MixStyle.auto_detect(args.count)
        reason = "shorter mix" if style == MixStyle.JOURNEY else "longer mix"
        print(f"Auto-detected mix style: {style.value} ({reason})")

    seed = random.randrange(100000) if args.seed is None else args.seed
    db = Database(args.db, create=False)
    spinner = Spinner.from_database(db, style=style, skip_missing=True, max_minutes=args.max_minutes,
                                    rng=random.Random(seed))
    check_output(args.output, db.load_tracks())
    db.close()

    if args.start and not spinner.find_track(args.start):
        fail(f"start track {args.start} is not in the database, has no BPM, is too long or is missing.")

    sequence = spinner.create_sequence(args.start, args.count, verbose=args.verbose)
    if not sequence:
        fail("the database has no usable tracks. Scan a music folder first.")
    if len(sequence) < args.count:
        print(f"The library has only {len(sequence)} usable tracks, so the mix is shorter than requested.")
    outdated = sum(not (t.analyzer or '').endswith(f"-{ANALYSIS_VERSION}") for t in sequence)
    if outdated:
        print(f"Note: {outdated} of these tracks were analyzed by an older version, so their beats "
              f"cannot be aligned. Scan the library again.")

    print(f"Selected {len(sequence)} tracks for the mix (repeat this choice with --seed {seed}):")
    for i, track in enumerate(sequence, 1):
        print(f"{i}. {track.path} ({track.bpm:.1f} BPM, {canonical_key(track.key, track.key_mode)})")

    print(f"Generating mix with {'plain' if args.no_eq else 'EQ'} crossfades of {args.crossfade_beats} beats...")
    output_path = MixEngine().mix(sequence, args.output, use_eq=not args.no_eq,
                                  crossfade_beats=args.crossfade_beats)
    print(f"Mix generated successfully at {output_path}")


def cmd_db(args):
    """Handle database commands."""
    db = Database(args.db, create=False)
    {"stats": lambda: _cmd_db_stats(db),
     "list": lambda: _cmd_db_list(db, args),
     "search": lambda: _cmd_db_search(db, args),
     "prune": lambda: _cmd_db_prune(db, args)}[args.db_command]()
    db.close()


def _cmd_db_stats(db):
    """Show database statistics."""
    print("Database Statistics")
    print("===================")
    print(f"Total tracks: {db.count()}")
    print()

    low, high = db.get_bpm_range()
    if low is not None:
        print(f"BPM Range: {low:.1f} - {high:.1f}")
        print()

    distribution = db.get_key_distribution()
    if distribution:
        print("Key Distribution:")
        for key, count in distribution.items():
            print(f"  {key or '?'}: {count}")


def _cmd_db_list(db, args):
    """List tracks in database."""
    tracks = [
        t for t in db.get_all()
        if (args.key is None or track_key(t) == args.key)
        and (args.bpm_min is None or t['bpm'] >= args.bpm_min)
        and (args.bpm_max is None or t['bpm'] <= args.bpm_max)
    ]
    print(f"Found {len(tracks)} tracks:")
    print_rows(tracks, args.limit)


def _cmd_db_search(db, args):
    """Search tracks by file name or key."""
    def plain(text):
        # macOS stores accented letters as two characters
        return unicodedata.normalize('NFC', text).casefold()

    query, key = plain(args.query), canonical_key(args.query)
    matches = [t for t in db.get_all()
               if query in plain(os.path.basename(t['path'])) or (key and track_key(t) == key)]
    print(f"Found {len(matches)} matching tracks:")
    print_rows(matches, args.limit)


def _cmd_db_prune(db, args):
    """Remove tracks with missing files."""
    tracks = db.get_all()
    missing = [t for t in tracks if not os.path.exists(t['path'])]
    if args.dry_run:
        for track in missing:
            print(f"Would remove: {track['path']}")
        print(f"Dry run: would remove {len(missing)} tracks")
        return
    if len(missing) > len(tracks) / 2 and not args.force:
        fail(f"{len(missing)} of {len(tracks)} files are missing. Is a drive not mounted? "
             f"Use --force to remove their tracks anyway.")
    for track in missing:
        db.delete(track['id'])
        print(f"Removed: {track['path']}")
    print(f"Removed {len(missing)} tracks with missing files")


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(description="AutoDJ CLI - Professional DJ Mix Generation")
    parser.add_argument("--db", type=str, default="music.db", help="SQLite database path (default: music.db)")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Scan directory and analyze audio files")
    scan_parser.add_argument("--dir", type=str, required=True, help="Directory to scan")
    scan_parser.add_argument("--threads", type=positive_int, default=DEFAULT_WORKERS,
                             help=f"Number of parallel workers (default: {DEFAULT_WORKERS})")
    scan_parser.add_argument("--force", action="store_true", help="Analyze all files again, also those that failed")
    scan_parser.add_argument("--librosa", action="store_true", help="Use Librosa instead of Essentia; keeps existing Essentia results unless --force is given")

    # Spin command
    spin_parser = subparsers.add_parser("spin", help="Generate a DJ mix")
    spin_parser.add_argument("--count", type=positive_int, default=5, help="Number of tracks in mix")
    spin_parser.add_argument("--output", type=str, default="mix.mp3", help="Output file; mp3, wav, flac, ogg, aiff or m4a")
    spin_parser.add_argument("--start", type=str, help="Starting track path")
    spin_parser.add_argument("--no-eq", action="store_true",
                            help="Fade the bass like everything else instead of swapping it")
    spin_parser.add_argument("--style", type=str, choices=["journey", "contextual"],
                            default=None, help="Mix style (auto-detected if not specified)")
    spin_parser.add_argument("--crossfade-beats", type=positive_int, default=16,
                            help="Crossfade duration in beats (default: 16)")
    spin_parser.add_argument("--max-minutes", type=positive_int, default=15,
                            help="Leave out longer files, such as recorded sets (default: 15)")
    spin_parser.add_argument("--seed", type=int, help="Number that repeats an earlier choice of tracks")
    spin_parser.add_argument("--verbose", action="store_true",
                            help="Show why each track was selected")

    # Database command group
    db_parser = subparsers.add_parser("db", help="Database management commands")
    db_subparsers = db_parser.add_subparsers(dest="db_command", required=True, help="Database commands")

    # db stats
    db_subparsers.add_parser("stats", help="Show database statistics")

    # db list
    db_list = db_subparsers.add_parser("list", help="List tracks in database")
    db_list.add_argument("--key", type=musical_key, help="Filter by key (e.g., 'Am', 'C' or Camelot '8A')")
    db_list.add_argument("--bpm-min", type=float, help="Minimum BPM")
    db_list.add_argument("--bpm-max", type=float, help="Maximum BPM")
    db_list.add_argument("--limit", type=positive_int, default=20, help="Maximum tracks to show")

    # db search
    db_search = db_subparsers.add_parser("search", help="Search tracks by file name or key")
    db_search.add_argument("--query", type=str, required=True, help="Search query")
    db_search.add_argument("--limit", type=positive_int, default=20, help="Maximum results")

    # db prune
    db_prune = db_subparsers.add_parser("prune", help="Remove tracks with missing files")
    db_prune.add_argument("--dry-run", action="store_true", help="Show what would be removed")
    db_prune.add_argument("--force", action="store_true", help="Remove tracks even if most files are missing")

    return parser


def main():
    # File names may hold characters the terminal's encoding lacks
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')

    parser = build_parser()
    args = parser.parse_args()

    commands = {"scan": cmd_scan, "spin": cmd_spin, "db": cmd_db}
    if args.command not in commands:
        parser.print_help()
        return
    try:
        commands[args.command](args)
    except (audio.AudioError, FileNotFoundError, sqlite3.Error) as e:
        fail(str(e))
    except KeyboardInterrupt:
        print("Interrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
