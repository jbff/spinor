"""AutoDJ CLI - Command line interface for DJ mix generation."""

import argparse
import sys
import os
from autodj.scanner import Scanner
from autodj.spinner import Spinner
from autodj.engines.pydub_engine import PydubAudioEngine
from autodj.database import Database
from autodj.providers import get_provider
from autodj.models import MixStyle


def cmd_scan(args):
    """Handle the scan command."""
    if not os.path.isdir(args.dir):
        print(f"Error: {args.dir} is not a directory.")
        sys.exit(1)

    # Use database if specified
    db = None
    if args.db:
        db = Database(args.db)

    provider = get_provider(prefer_essentia=not args.librosa)
    scanner = Scanner(provider=provider, database=db)

    if args.db:
        print(f"Scanning {args.dir} and storing in {args.db}...")
        scanner.scan_directory(args.dir, force_reanalyze=args.force)
        print(f"Database now has {db.count()} tracks.")
        db.close()
    else:
        scanner.scan_directory(args.dir, args.output, num_threads=args.threads)


def cmd_spin(args):
    """Handle the spin command."""
    # Determine style
    if args.style:
        style = MixStyle(args.style)
    else:
        # Auto-detect based on track count
        style = MixStyle.auto_detect(args.count)

    # Determine if using database or JSON
    if args.db:
        db = Database(args.db)
        spinner = Spinner.from_database(db, style=style)
    elif args.metadata:
        if not os.path.exists(args.metadata):
            print(f"Error: {args.metadata} does not exist. Run 'scan' first.")
            sys.exit(1)
        spinner = Spinner(args.metadata, style=style)
    else:
        print("Error: Specify either --db or --metadata")
        sys.exit(1)

    sequence = spinner.create_sequence(args.start, args.count)

    if not sequence:
        print("Error: Could not create a track sequence. Check your metadata and filters.")
        sys.exit(1)

    print(f"Selected {len(sequence)} tracks for the mix:")
    for i, track in enumerate(sequence):
        print(f"{i+1}. {track.path} ({track.bpm:.1f} BPM, {track.key})")

    print(f"Generating mix: {args.output}")
    engine = PydubAudioEngine()

    if args.eq:
        print("Using EQ crossfade for smoother transitions...")
        output_path = engine.mix_with_curves(sequence, args.output, use_eq=True)
    else:
        output_path = engine.mix(sequence, args.output)

    print(f"Mix generated successfully at {output_path}")

    if args.db:
        db.close()


def cmd_db(args):
    """Handle database commands."""
    if not args.db:
        print("Error: --db is required for database commands")
        sys.exit(1)

    db = Database(args.db)

    if args.db_command == "stats":
        _cmd_db_stats(db)
    elif args.db_command == "list":
        _cmd_db_list(db, args)
    elif args.db_command == "search":
        _cmd_db_search(db, args)
    elif args.db_command == "prune":
        _cmd_db_prune(db, args)
    else:
        print(f"Unknown database command: {args.db_command}")
        sys.exit(1)

    db.close()


def _cmd_db_stats(db):
    """Show database statistics."""
    count = db.count()
    bpm_range = db.get_bpm_range()
    key_dist = db.get_key_distribution()

    print(f"Database Statistics")
    print(f"===================")
    print(f"Total tracks: {count}")
    print()

    if bpm_range[0] and bpm_range[1]:
        print(f"BPM Range: {bpm_range[0]:.1f} - {bpm_range[1]:.1f}")
        print()

    if key_dist:
        print("Key Distribution:")
        for key, cnt in sorted(key_dist.items(), key=lambda x: -x[1]):
            print(f"  {key}: {cnt}")


def _cmd_db_list(db, args):
    """List tracks in database."""
    tracks = db.get_all()

    if args.key:
        tracks = [t for t in tracks if t.get('key') == args.key]

    if args.bpm_min:
        tracks = [t for t in tracks if t.get('bpm', 0) >= args.bpm_min]

    if args.bpm_max:
        tracks = [t for t in tracks if t.get('bpm', 0) <= args.bpm_max]

    print(f"Found {len(tracks)} tracks:")
    for i, track in enumerate(tracks[:args.limit], 1):
        bpm = track.get('bpm', 0)
        key = track.get('key', '?')
        path = track.get('path', '?')
        filename = os.path.basename(path)
        print(f"{i}. {filename} ({bpm:.1f} BPM, {key})")

    if len(tracks) > args.limit:
        print(f"... and {len(tracks) - args.limit} more")


def _cmd_db_search(db, args):
    """Search tracks in database."""
    if not args.query:
        print("Error: --query is required for search")
        sys.exit(1)

    tracks = db.get_all()
    query = args.query.lower()

    matches = []
    for track in tracks:
        path = track.get('path', '').lower()
        key = track.get('key', '').lower()
        if query in path or query in key:
            matches.append(track)

    print(f"Found {len(matches)} matching tracks:")
    for i, track in enumerate(matches[:args.limit], 1):
        bpm = track.get('bpm', 0)
        key = track.get('key', '?')
        path = track.get('path', '?')
        filename = os.path.basename(path)
        print(f"{i}. {filename} ({bpm:.1f} BPM, {key})")


def _cmd_db_prune(db, args):
    """Remove tracks with missing files."""
    tracks = db.get_all()
    removed = 0

    for track in tracks:
        path = track.get('path')
        if path and not os.path.exists(path):
            if not args.dry_run:
                db.delete(track['id'])
                removed += 1
                print(f"Removed: {path}")
            else:
                print(f"Would remove: {path}")

    if args.dry_run:
        print(f"Dry run: would remove {removed} tracks")
    else:
        print(f"Removed {removed} tracks with missing files")


def main():
    parser = argparse.ArgumentParser(description="AutoDJ CLI - Professional DJ Mix Generation")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Scan directory and analyze audio files")
    scan_parser.add_argument("--dir", type=str, required=True, help="Directory to scan")
    scan_parser.add_argument("--output", type=str, default="metadata.json", help="Output JSON file (ignored if --db used)")
    scan_parser.add_argument("--threads", type=int, default=os.cpu_count(), help="Number of threads")
    scan_parser.add_argument("--db", type=str, help="SQLite database path for persistent storage")
    scan_parser.add_argument("--force", action="store_true", help="Force re-analysis of all files")
    scan_parser.add_argument("--librosa", action="store_true", help="Use Librosa instead of Essentia")

    # Spin command
    spin_parser = subparsers.add_parser("spin", help="Generate a DJ mix")
    spin_parser.add_argument("--metadata", type=str, default="metadata.json", help="Metadata JSON file (if not using --db)")
    spin_parser.add_argument("--db", type=str, help="SQLite database path")
    spin_parser.add_argument("--count", type=int, default=5, help="Number of tracks in mix")
    spin_parser.add_argument("--output", type=str, default="mix.mp3", help="Output file path")
    spin_parser.add_argument("--start", type=str, help="Starting track path")
    spin_parser.add_argument("--eq", action="store_true", help="Use EQ crossfade for transitions")
    spin_parser.add_argument("--style", type=str, choices=["journey", "contextual"],
                            default=None, help="Mix style (auto-detected if not specified)")

    # Database command group
    db_parser = subparsers.add_parser("db", help="Database management commands")
    db_parser.add_argument("--db", type=str, required=True, help="SQLite database path")

    db_subparsers = db_parser.add_subparsers(dest="db_command", help="Database commands")

    # db stats
    db_stats = db_subparsers.add_parser("stats", help="Show database statistics")

    # db list
    db_list = db_subparsers.add_parser("list", help="List tracks in database")
    db_list.add_argument("--key", type=str, help="Filter by key (e.g., 'Am', 'C')")
    db_list.add_argument("--bpm-min", type=float, help="Minimum BPM")
    db_list.add_argument("--bpm-max", type=float, help="Maximum BPM")
    db_list.add_argument("--limit", type=int, default=20, help="Maximum tracks to show")

    # db search
    db_search = db_subparsers.add_parser("search", help="Search tracks by name")
    db_search.add_argument("--query", type=str, required=True, help="Search query")
    db_search.add_argument("--limit", type=int, default=20, help="Maximum results")

    # db prune
    db_prune = db_subparsers.add_parser("prune", help="Remove tracks with missing files")
    db_prune.add_argument("--dry-run", action="store_true", help="Show what would be removed")

    args = parser.parse_args()

    if args.command == "scan":
        cmd_scan(args)
    elif args.command == "spin":
        cmd_spin(args)
    elif args.command == "db":
        cmd_db(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()