import argparse
import sys
import os
from autodj.scanner import Scanner
from autodj.spinner import Spinner
from autodj.engines.pydub_engine import PydubAudioEngine

def main():
    parser = argparse.ArgumentParser(description="AutoDJ CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Scan a directory for audio files and analyze them")
    scan_parser.add_argument("--dir", type=str, required=True, help="Directory to scan")
    scan_parser.add_argument("--output", type=str, default="metadata.json", help="Output JSON file path")
    scan_parser.add_argument("--threads", type=int, default=os.cpu_count(), help="Number of threads for parallel scanning")

    # Spin command
    spin_parser = subparsers.add_parser("spin", help="Generate a mix from metadata")
    spin_parser.add_argument("--metadata", type=str, default="metadata.json", help="Metadata JSON file path")
    spin_parser.add_argument("--count", type=int, default=5, help="Number of tracks to include in the mix")
    spin_parser.add_argument("--output", type=str, default="mix.mp3", help="Output MP3 file path")
    spin_parser.add_argument("--start", type=str, help="Path to the starting track")

    args = parser.parse_args()

    if args.command == "scan":
        if not os.path.isdir(args.dir):
            print(f"Error: {args.dir} is not a directory.")
            sys.exit(1)
        
        scanner = Scanner()
        scanner.scan_directory(args.dir, args.output, num_threads=args.threads)
    elif args.command == "spin":
        if not os.path.exists(args.metadata):
            print(f"Error: {args.metadata} does not exist. Run 'scan' first.")
            sys.exit(1)
            
        spinner = Spinner(args.metadata)
        sequence = spinner.create_sequence(args.start, args.count)
        
        if not sequence:
            print("Error: Could not create a track sequence. Check your metadata and filters.")
            sys.exit(1)
            
        print(f"Selected {len(sequence)} tracks for the mix:")
        for i, track in enumerate(sequence):
            print(f"{i+1}. {track.path} ({track.bpm:.1f} BPM, {track.key})")
            
        print(f"Generating mix: {args.output}")
        print(f"Starting mix generation for {len(sequence)} tracks...")
        engine = PydubAudioEngine()
        output_path = engine.mix(sequence, args.output)
        print(f"Mix generated successfully at {output_path}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
