"""Runs a feature provider in a separate process.

A native crash or an endless analysis then costs one file instead of the
whole scan.
"""

import multiprocessing
import signal
from typing import Optional, Type

try:
    import resource
except ImportError:   # Windows
    resource = None

from autodj.interfaces import FeatureProvider
from autodj.models import TrackMetadata


class AnalysisError(Exception):
    """A file could not be analyzed."""


class WorkerError(AnalysisError):
    """The worker process could not be started, so nothing is known about the file."""


def check_importable():
    """Raise RuntimeError inside a worker that is importing the calling script."""
    if getattr(multiprocessing.current_process(), '_inheriting', False):
        raise RuntimeError("Analysis uses worker processes, which import the script that started them. "
                           "Put the call under: if __name__ == '__main__':")


def _serve(conn, provider_class: Type[FeatureProvider], limit: float):
    """Worker process: analyze the paths that arrive until the pipe closes."""
    # Ctrl-C reaches the whole process group; the parent decides what to do
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Crashes are expected and reported, so do not fill the disk with core dumps
    if resource is not None:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    provider = provider_class()
    while True:
        try:
            path = conn.recv()
        except EOFError:
            return
        # The parent stops a hung worker, but it may have been killed itself.
        # The default action of the alarm ends the process even inside native code.
        if hasattr(signal, 'setitimer'):
            signal.setitimer(signal.ITIMER_REAL, limit)
        try:
            result = (provider.analyze(path), None)
        except Exception as e:
            result = (None, f"{type(e).__name__}: {e}")
        if hasattr(signal, 'setitimer'):
            signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            conn.send(result)
        except OSError:
            return


class IsolatedProvider:
    """One worker process, restarted whenever it crashes or hangs."""

    def __init__(self, provider_class: Type[FeatureProvider], timeout: float):
        """
        Args:
            provider_class: Provider to create inside the process
            timeout: Seconds one file may take
        """
        self._provider_class = provider_class
        self._timeout = timeout
        self._grace = 10.0   # The worker's own limit comes this much later
        # Not fork: the parent runs threads
        self._context = multiprocessing.get_context("spawn")
        self._process: Optional[multiprocessing.process.BaseProcess] = None
        self._conn = None

    def analyze(self, path: str) -> TrackMetadata:
        """Analyze a file, or raise AnalysisError."""
        if self._process is not None and not self._process.is_alive():
            self.close()   # It died after its last file, which is not this one's fault
        if self._process is None:
            self._start()
        try:
            self._conn.send(path)
            if not self._conn.poll(self._timeout):
                self.close()
                raise AnalysisError(f"no result after {self._timeout:g} seconds")
            metadata, error = self._conn.recv()
        except (EOFError, OSError):
            self._process.join()
            code = self._process.exitcode
            self.close()
            raise AnalysisError(f"the analysis process crashed (exit code {code})") from None
        if error:
            raise AnalysisError(error)
        return metadata

    def _start(self):
        conn, child = self._context.Pipe()
        process = self._context.Process(
            target=_serve, args=(child, self._provider_class, self._timeout + self._grace), daemon=True)
        try:
            process.start()
        except OSError as e:
            conn.close()
            raise WorkerError(f"cannot start an analysis process: {e}") from None
        finally:
            child.close()
        self._conn, self._process = conn, process

    def stop(self):
        """Kill the process from another thread; a running analyze() then raises AnalysisError."""
        process = self._process
        if process is not None:
            process.kill()

    def close(self):
        """Stop the process and release the pipe."""
        if self._process is not None:
            self._process.kill()
            self._process.join()
            self._conn.close()
            self._process = None
