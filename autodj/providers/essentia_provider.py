"""Feature provider that uses Essentia for tempo, key and danceability."""

import importlib.util

from autodj import audio
from autodj.analysis import analyze
from autodj.interfaces import ANALYSIS_VERSION, FeatureProvider
from autodj.models import TrackMetadata, normalize_bpm_confidence

# Tempo confidence of a track without a steady beat is at most this
UNSTEADY_CONFIDENCE = 0.3


class EssentiaFeatureProvider(FeatureProvider):
    """The preferred provider. autodj.analysis refines its beats and finds the structure."""

    analyzer = f"essentia-{ANALYSIS_VERSION}"

    # Holds the interpreter lock while it works
    isolated = True

    def analyze(self, path: str) -> TrackMetadata:
        import essentia
        essentia.log.infoActive = False
        essentia.log.warningActive = False
        import essentia.standard as es

        samples = audio.load(path)
        mono = samples.mean(axis=1)
        bpm, beats, beat_confidence, _, _ = es.RhythmExtractor2013()(mono)
        key, scale, key_strength = es.KeyExtractor()(mono)
        danceability, _ = es.Danceability()(mono)

        result = analyze(samples, beats, float(bpm))
        confidence = normalize_bpm_confidence(float(beat_confidence))
        if result.beat_offset is None:
            confidence = min(confidence, UNSTEADY_CONFIDENCE)
        return TrackMetadata(
            path=path, key=key, key_mode=scale, key_confidence=float(key_strength),
            bpm_confidence=confidence, danceability=float(danceability),
            analyzer=self.analyzer, **vars(result))

    @staticmethod
    def is_available() -> bool:
        """Check if Essentia is installed, without loading it."""
        return importlib.util.find_spec("essentia") is not None
