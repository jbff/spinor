"""Audio file scanner with analysis and database integration."""

import os
import json
import hashlib
import concurrent.futures
from dataclasses import asdict
from typing import List, Optional, Union

from autodj.models import TrackMetadata
from autodj.database import Database


class Scanner:
    """
    Scanner for finding and analyzing audio files.

    Supports:
    - Recursive directory scanning
    - SQLite database for incremental scanning
    - Parallel analysis with thread pool
    - Both Essentia (preferred) and Librosa providers
    """

    AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aiff')

    def __init__(self, provider=None, database: Optional[Database] = None):
        """
        Initialize scanner.

        Args:
            provider: FeatureProvider instance (default: auto-detect best available)
            database: Optional Database instance for persistent storage
        """
        self.database = database
        self.provider = provider or self._get_default_provider()

    def _get_default_provider(self):
        """Get the best available feature provider."""
        try:
            from autodj.providers.essentia_provider import EssentiaFeatureProvider
            if EssentiaFeatureProvider.is_available():
                return EssentiaFeatureProvider()
        except ImportError:
            pass

        from autodj.providers.librosa_provider import LibrosaFeatureProvider
        return LibrosaFeatureProvider()

    def find_audio_files(self, directory: str) -> List[str]:
        """
        Recursively find audio files in a directory.

        Args:
            directory: Root directory to scan

        Returns:
            Sorted list of audio file paths
        """
        audio_files = []
        for root, _, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(self.AUDIO_EXTENSIONS):
                    audio_files.append(os.path.join(root, file))
        return sorted(audio_files)

    def _get_file_hash(self, path: str) -> str:
        """
        Compute a quick hash for change detection.

        Uses first and last 8KB of file for speed.
        """
        hasher = hashlib.md5()
        file_size = os.path.getsize(path)

        with open(path, 'rb') as f:
            # Hash first 8KB
            hasher.update(f.read(8192))
            # Hash last 8KB for files > 16KB
            if file_size > 16384:
                f.seek(-8192, 2)
                hasher.update(f.read(8192))

        return hasher.hexdigest()

    def _get_file_mtime(self, path: str) -> float:
        """Get file modification time."""
        return os.path.getmtime(path)

    def scan_directory(
        self,
        directory: str,
        output_file: Optional[str] = None,
        num_threads: Optional[int] = None,
        force_reanalyze: bool = False
    ) -> List[TrackMetadata]:
        """
        Scan directory and analyze audio files.

        Args:
            directory: Root directory to scan
            output_file: Optional JSON output file (for backward compatibility)
            num_threads: Number of parallel threads (default: CPU count)
            force_reanalyze: Re-analyze all files even if unchanged

        Returns:
            List of TrackMetadata for analyzed files
        """
        audio_paths = self.find_audio_files(directory)
        results = []
        total = len(audio_paths)

        if not audio_paths:
            print(f"No audio files found in {directory}")
            return results

        # Filter files that need analysis
        files_to_analyze = []
        if self.database and not force_reanalyze:
            for path in audio_paths:
                mtime = self._get_file_mtime(path)
                file_hash = self._get_file_hash(path)
                if self.database.needs_analysis(path, mtime, file_hash):
                    files_to_analyze.append((path, mtime, file_hash))
                else:
                    # File already analyzed and unchanged
                    existing = self.database.get_by_path(path)
                    if existing:
                        print(f"[skip] {path} (unchanged)")
            print(f"Found {total} files, {len(files_to_analyze)} need analysis")
        else:
            files_to_analyze = [
                (path, self._get_file_mtime(path), self._get_file_hash(path))
                for path in audio_paths
            ]
            print(f"Found {total} files. Starting analysis with {num_threads or os.cpu_count()} threads...")

        if not files_to_analyze:
            print("All files up to date.")
            if output_file:
                # Still write output file if requested
                all_data = self.database.get_all() if self.database else []
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(all_data, f, indent=4)
                print(f"Saved metadata for {len(all_data)} files to {output_file}")
            return results

        # Build mapping from path to (mtime, file_hash)
        path_to_meta = {path: (mtime, file_hash) for path, mtime, file_hash in files_to_analyze}

        # Analyze files in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            future_to_path = {
                executor.submit(self._analyze_file, path, mtime, file_hash): path
                for path, mtime, file_hash in files_to_analyze
            }

            for i, future in enumerate(concurrent.futures.as_completed(future_to_path), 1):
                path = future_to_path[future]
                try:
                    metadata = future.result()
                    results.append(metadata)

                    # Store in database if available
                    if self.database:
                        mtime, file_hash = path_to_meta[path]
                        self.database.insert(metadata, file_mtime=mtime, file_hash=file_hash)

                    print(f"[{i}/{len(files_to_analyze)}] Analyzed: {os.path.basename(path)}")
                except Exception as e:
                    print(f"Error analyzing {path}: {e}")

        # Write JSON output if requested (backward compatibility)
        if output_file:
            all_data = self.database.get_all() if self.database else [asdict(m) for m in results]
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(all_data, f, indent=4)
            print(f"Saved metadata for {len(all_data)} files to {output_file}")

        return results

    def _analyze_file(self, path: str, mtime: float, file_hash: str) -> TrackMetadata:
        """Analyze a single file and attach file tracking info."""
        metadata = self.provider.analyze(path)
        metadata.file_mtime = mtime
        metadata.file_hash = file_hash
        return metadata

    def get_all_tracks(self) -> List[dict]:
        """
        Get all tracks from database.

        Returns:
            List of track dictionaries

        Raises:
            RuntimeError: If no database is configured
        """
        if not self.database:
            raise RuntimeError("No database configured. Initialize Scanner with database=Database(...)")
        return self.database.get_all()