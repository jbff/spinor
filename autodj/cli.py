import argparse
import sys
import os
from autodj.scanner import Scanner

def main():
    parser = argparse.ArgumentParser(description="AutoDJ CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Scan a directory for audio files and analyze them")
    scan_parser.add_argument("--dir", type=str, required=True, help="Directory to scan")
    scan_parser.add_argument("--output", type=str, default="metadata.json", help="Output JSON file path")

    args = parser.parse_args()

    if args.command == "scan":
        if not os.path.isdir(args.dir):
            print(f"Error: {args.dir} is not a directory.")
            sys.exit(1)
        
        scanner = Scanner()
        scanner.scan_directory(args.dir, args.output)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
