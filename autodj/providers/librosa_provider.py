"""Feature provider that needs only Librosa."""

from typing import Optional, Tuple

import librosa
import numpy as np

from autodj import audio
from autodj.analysis import analyze
from autodj.interfaces import ANALYSIS_VERSION, FeatureProvider
from autodj.models import TrackMetadata

PITCH_CLASSES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# How much each scale degree contributes to a key (Krumhansl and Kessler)
KEY_PROFILES = {
    'major': [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    'minor': [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
}

# Correlation with a key's profile that counts as full confidence
CERTAIN_CORRELATION = 0.95


def estimate_key(chroma: np.ndarray) -> Tuple[str, str, float]:
    """Find (root, mode, confidence) of the key whose profile fits 12 pitch-class strengths best."""
    if np.ptp(chroma) < 1e-9:
        return 'C', 'major', 0.0
    fits = [(float(np.corrcoef(np.roll(profile, root), chroma)[0, 1]), root, mode)
            for mode, profile in KEY_PROFILES.items() for root in range(12)]
    correlation, root, mode = max(fits)
    return PITCH_CLASSES[root], mode, min(1.0, max(0.0, correlation / CERTAIN_CORRELATION))


class LibrosaFeatureProvider(FeatureProvider):
    """The fallback. autodj.analysis refines its beats and finds the structure."""

    analyzer = f"librosa-{ANALYSIS_VERSION}"

    @classmethod
    def accepts(cls, analyzer: Optional[str]) -> bool:
        # Essentia's results are better, so keep them
        return analyzer in (cls.analyzer, f"essentia-{ANALYSIS_VERSION}")

    def analyze(self, path: str) -> TrackMetadata:
        samples = audio.load(path)
        rate = audio.SAMPLE_RATE // 2
        mono = librosa.resample(samples.mean(axis=1), orig_sr=audio.SAMPLE_RATE, target_sr=rate,
                                res_type='polyphase')
        tempo, beats = librosa.beat.beat_track(y=mono, sr=rate, units='time')
        harmonic = librosa.feature.chroma_cqt(y=mono, sr=rate).mean(axis=1)
        key, mode, key_confidence = estimate_key(harmonic)
        return TrackMetadata(path=path, key=key, key_mode=mode, key_confidence=key_confidence,
                             analyzer=self.analyzer,
                             **vars(analyze(samples, beats, float(np.atleast_1d(tempo)[0]))))
