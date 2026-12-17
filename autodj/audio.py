"""Decoding, loudness measurement and export.

Audio is float32 of shape (samples, 2) at SAMPLE_RATE everywhere. Analysis and
mixing both decode with ffmpeg, so a time measured in one is right in the other.
"""

import functools
import math
import os
import subprocess
import tempfile
from typing import Optional

import numpy as np
from scipy.signal import sosfilt

SAMPLE_RATE = 44100

# Highest sample of a mix. MP3 encoding adds up to 1.3 dB, so leave room for it.
PEAK_LIMIT = 10 ** (-1.5 / 20)

# ffmpeg output options by file extension
EXPORT_OPTIONS = {
    '.mp3': ['-f', 'mp3', '-c:a', 'libmp3lame', '-b:a', '320k'],
    '.m4a': ['-f', 'ipod', '-c:a', 'aac', '-b:a', '256k'],
    '.ogg': ['-f', 'ogg', '-c:a', 'libvorbis', '-b:a', '256k'],
    '.flac': ['-f', 'flac', '-c:a', 'flac', '-sample_fmt', 's16'],
    '.wav': ['-f', 'wav', '-c:a', 'pcm_s16le', '-rf64', 'auto'],
    '.aiff': ['-f', 'aiff', '-c:a', 'pcm_s16be'],
}


class AudioError(Exception):
    """A file could not be decoded or written."""


@functools.lru_cache(maxsize=None)
def _has_rubberband() -> bool:
    result = subprocess.run(['ffmpeg', '-hide_banner', '-filters'], capture_output=True, text=True)
    return ' rubberband ' in result.stdout


def load(path: str, start: float = 0.0, end: Optional[float] = None, rate: float = 1.0) -> np.ndarray:
    """Decode a file or a part of it.

    Args:
        path: Audio file
        start: First second to decode
        end: Last second to decode (default: the end of the file)
        rate: Speed change at constant pitch; 1.05 plays 5% faster

    Raises:
        AudioError: If nothing can be decoded
    """
    # Renumbering the samples first makes the cut exact whatever the timestamps say
    filters = [f'aresample={SAMPLE_RATE}', 'asetpts=N/SR/TB']
    if start > 0 or end is not None:
        stop = '' if end is None else f':end_sample={round(end * SAMPLE_RATE)}'
        filters.append(f'atrim=start_sample={round(max(0.0, start) * SAMPLE_RATE)}{stop}')
        filters.append('asetpts=N/SR/TB')
    if rate != 1.0:
        # Stretching both channels together keeps the stereo image
        filters.append(f'rubberband=tempo={rate:.8f}:channels=together' if _has_rubberband()
                       else f'atempo={rate:.8f}')
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-i', f'file:{path}', '-map', '0:a:0',
               '-af', ','.join(filters), '-ac', '2', '-ar', str(SAMPLE_RATE), '-f', 'f32le', '-']
    result = subprocess.run(command, capture_output=True)
    usable = len(result.stdout) // 8 * 8
    if not usable:
        reason = result.stderr.decode('utf-8', 'replace').strip().splitlines()
        raise AudioError(f"cannot decode {path}: {reason[-1] if reason else 'no audio'}")
    return np.frombuffer(result.stdout[:usable], np.float32).reshape(-1, 2)


def _k_weighting() -> np.ndarray:
    """Filters of ITU-R BS.1770 for SAMPLE_RATE: a high shelf and a high-pass."""
    k = math.tan(math.pi * 1681.974450955533 / SAMPLE_RATE)
    q = 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    k = math.tan(math.pi * 38.13547087602444 / SAMPLE_RATE)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    high_pass = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, high_pass])


def loudness(audio: np.ndarray) -> Optional[float]:
    """Integrated loudness in LUFS (EBU R128), or None for silence."""
    step = SAMPLE_RATE // 10
    steps = len(audio) // step
    if steps < 4:
        return None
    weighted = sosfilt(_k_weighting(), audio[:steps * step], axis=0)
    power = (weighted ** 2).reshape(steps, step, 2).mean(axis=1).sum(axis=1)
    # Blocks of 400 ms, overlapping by 75%
    blocks = np.convolve(power, np.ones(4) / 4, mode='valid')
    blocks = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not len(blocks):
        return None
    blocks = blocks[blocks > blocks.mean() / 10]
    return float(-0.691 + 10 * math.log10(blocks.mean()))


def export_options(path: str) -> list:
    """ffmpeg options for a file's extension, or AudioError for an unknown one."""
    extension = os.path.splitext(path)[1].lower()
    if extension not in EXPORT_OPTIONS:
        known = ', '.join(e[1:] for e in EXPORT_OPTIONS)
        raise AudioError(f"cannot write {path}: unknown extension {extension or '(none)'!r}, use one of {known}")
    return EXPORT_OPTIONS[extension]


class Export:
    """Context manager that limits and encodes audio as it arrives.

    The file appears under its name only once it is complete, so a failed or
    interrupted export leaves an existing file alone.
    """

    def __init__(self, path: str):
        self._path = path
        self._options = export_options(path)

    def __enter__(self) -> 'Export':
        folder = os.path.dirname(os.path.abspath(self._path))
        try:
            handle, self._temporary = tempfile.mkstemp(prefix='.mix-', suffix='.part', dir=folder)
            os.close(handle)
        except OSError as e:
            raise AudioError(f"cannot write to {folder}: {e.strerror}") from None
        self._log = tempfile.TemporaryFile()
        command = ['ffmpeg', '-nostdin', '-v', 'error', '-y',
                   '-f', 'f32le', '-ar', str(SAMPLE_RATE), '-ac', '2', '-i', 'pipe:0',
                   '-af', f'alimiter=limit={PEAK_LIMIT:.4f}:level=false:attack=5:release=80:latency=true',
                   *self._options, f'file:{self._temporary}']
        # In its own session, so that Ctrl-C reaches only this process, which then cleans up
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self._log,
                                         start_new_session=True)
        return self

    def write(self, audio: np.ndarray):
        """Append audio of shape (samples, 2)."""
        try:
            self._process.stdin.write(np.ascontiguousarray(audio, np.float32).data)
        except BrokenPipeError:
            raise AudioError(self._failure()) from None

    def _failure(self) -> str:
        self._process.wait()
        self._log.seek(0)
        return f"cannot write {self._path}: {self._log.read().decode('utf-8', 'replace').strip()}"

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                try:
                    self._process.stdin.close()
                except BrokenPipeError:
                    pass
                if self._process.wait() != 0:
                    raise AudioError(self._failure())
                # mkstemp creates private files; give this one the usual permissions
                mask = os.umask(0)
                os.umask(mask)
                os.chmod(self._temporary, 0o666 & ~mask)
                os.replace(self._temporary, self._path)
        finally:
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait()
            try:
                self._process.stdin.close()
            except OSError:
                pass
            self._log.close()
            if os.path.exists(self._temporary):
                os.remove(self._temporary)
