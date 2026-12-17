"""Finds audio files and analyzes those that are new or changed."""

import concurrent.futures
import hashlib
import os
import threading
from typing import List, NamedTuple, Optional

from autodj.database import Database
from autodj.interfaces import FeatureProvider
from autodj.isolation import IsolatedProvider, WorkerError, check_importable
from autodj.models import TrackMetadata
from autodj.providers import get_provider

# A worker needs 500 MB or more, so do not start one per CPU
DEFAULT_WORKERS = min(8, os.cpu_count() or 1)


def printable(path: str) -> str:
    """A path that can be printed even if its bytes are not valid UTF-8."""
    return path.encode('utf-8', 'backslashreplace').decode('utf-8')


class AudioFile(NamedTuple):
    """A file as it was when the scan looked at it."""
    path: str
    mtime: float
    size: int


class Scanner:
    """Analyzes the audio files of a folder in parallel and stores the results."""

    AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aiff')

    def __init__(self, provider: Optional[FeatureProvider] = None, database: Optional[Database] = None,
                 timeout: float = 300.0):
        """
        Args:
            provider: FeatureProvider instance (default: the best one installed)
            database: Where to store results and look up unchanged files
            timeout: Seconds one file may take in an isolated provider
        """
        self.database = database
        self.timeout = timeout
        self.provider = provider or get_provider()

    def find_audio_files(self, directory: str) -> List[str]:
        """Find audio files in a folder, its subfolders and linked folders, sorted by path."""
        def report(error: OSError):
            print(f"Skipping unreadable folder {printable(str(error.filename))}: {error.strerror}")

        found = set()
        visited = set()
        for folder, subfolders, names in os.walk(os.path.realpath(directory), onerror=report, followlinks=True):
            # A link may lead to a folder that is also reached directly, or back up
            real = os.path.realpath(folder)
            if real in visited:
                subfolders.clear()
                continue
            visited.add(real)
            for name in names:
                # macOS stores attributes of "x.mp3" in "._x.mp3" on foreign drives
                if name.lower().endswith(self.AUDIO_EXTENSIONS) and not name.startswith('._'):
                    found.add(os.path.join(real, name))
        return sorted(found)

    def _get_file_hash(self, path: str) -> str:
        """Hash the first and last 8 KB, which is quick and catches changed tags and audio."""
        hasher = hashlib.md5()
        with open(path, 'rb') as f:
            hasher.update(f.read(8192))
            if os.path.getsize(path) > 16384:
                f.seek(-8192, os.SEEK_END)
                hasher.update(f.read(8192))
        return hasher.hexdigest()

    def scan_directory(self, directory: str, *, num_threads: Optional[int] = None,
                       force_reanalyze: bool = False) -> List[TrackMetadata]:
        """
        Analyze the audio files of a folder.

        Files that cannot be read or analyzed are reported and skipped.

        Args:
            directory: Folder to scan
            num_threads: Number of parallel workers (default: up to 8)
            force_reanalyze: Analyze all files, even unchanged ones

        Returns:
            The tracks analyzed in this scan

        Raises:
            sqlite3.Error: If a result cannot be stored
        """
        if self.provider.isolated:
            check_importable()
        workers = num_threads or DEFAULT_WORKERS
        print("Looking for new and changed files...")
        paths = self.find_audio_files(directory)
        if not paths:
            print(f"No audio files found in {directory}")
            return []

        files, failed_before = self._select_files(paths, force_reanalyze)
        note = f" ({failed_before} failed earlier; --force tries them again)" if failed_before else ""
        print(f"Found {len(paths)} files, {len(files)} need analysis{note}")
        if not files:
            return []
        print(f"Starting analysis with {workers} workers...")
        return self._analyze_files(files, workers)

    def _analyze_files(self, files: List[AudioFile], workers: int) -> List[TrackMetadata]:
        results = []
        failed = []

        def handle(future):
            """Store and report one finished file."""
            file = futures.pop(future)
            progress = f"[{len(results) + len(failed) + 1}/{len(files)}]"
            try:
                track = future.result()
            except Exception as e:
                failed.append(file.path)
                print(f"{progress} Error analyzing {printable(file.path)}: {e}")
                if self.database and not isinstance(e, WorkerError):
                    self.database.record_failure(*file, self.provider.analyzer, str(e))
                return
            if self.database:
                self.database.insert(track)
            results.append(track)
            print(f"{progress} Analyzed: {printable(os.path.basename(file.path))}")

        local = threading.local()
        isolated = []
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        futures = {executor.submit(self._analyze_file, file, local, isolated): file for file in files}
        try:
            for future in concurrent.futures.as_completed(list(futures)):
                handle(future)
        except KeyboardInterrupt:
            print("\nInterrupted. Finishing the files in progress; press Ctrl-C again to stop them...")
            self._finish_running(executor, futures, handle)
            raise
        finally:
            # Stop the workers first, or the threads would wait for their current files
            executor.shutdown(wait=False, cancel_futures=True)
            for provider in isolated:
                provider.stop()
            executor.shutdown(wait=True)
            for provider in isolated:
                provider.close()
            print(f"{len(results)} analyzed, {len(failed)} failed")
        return results

    @staticmethod
    def _finish_running(executor, futures, handle):
        """Drop queued files and handle those in progress."""
        executor.shutdown(wait=True, cancel_futures=True)
        for future in list(futures):
            if not future.cancelled():
                handle(future)

    def _select_files(self, paths: List[str], force_reanalyze: bool):
        """Get the files that need analysis, and how many are left out because they failed before."""
        selected = []
        failed_before = 0
        for path in paths:
            try:
                path.encode('utf-8')  # The database cannot store other names
                info = os.stat(path)
                file = AudioFile(path, info.st_mtime, info.st_size)
                if not os.access(path, os.R_OK):
                    raise PermissionError
                if self.database and not force_reanalyze:
                    if self._is_up_to_date(file):
                        continue
                    failure = self.database.find_failure(*file)
                    if failure and self.provider.accepts(failure[0]):
                        failed_before += 1
                        continue
            except (OSError, UnicodeError) as e:
                print(f"Skipping unreadable file {printable(path)}: {type(e).__name__}")
                continue
            selected.append(file)
        return selected, failed_before

    def _is_up_to_date(self, file: AudioFile) -> bool:
        """Whether the database holds a current analysis of this very file."""
        analyzer = self.database.find_unchanged(*file)
        if analyzer is None:
            analyzer = self.database.find_unchanged(*file, self._get_file_hash(file.path))
        return self.provider.accepts(analyzer)

    def _analyze_file(self, file: AudioFile, local: threading.local,
                      isolated: List[IsolatedProvider]) -> TrackMetadata:
        """Analyze a single file and attach file tracking info.

        Each thread keeps its own process in local; isolated collects them all.
        """
        provider = self.provider
        if provider.isolated:
            if not hasattr(local, 'provider'):
                local.provider = IsolatedProvider(type(provider), self.timeout)
                isolated.append(local.provider)
            provider = local.provider
        file_hash = self._get_file_hash(file.path)
        track = provider.analyze(file.path)
        track.analyzer = self.provider.analyzer
        track.file_mtime, track.file_size, track.file_hash = file.mtime, file.size, file_hash
        return track
