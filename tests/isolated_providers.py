"""Providers for the process-isolation tests. Worker processes import these by name."""

import os
import signal
import time

from autodj.interfaces import FeatureProvider
from autodj.models import TrackMetadata


class FragileProvider(FeatureProvider):
    """Segfaults, hangs or raises depending on the file name."""

    isolated = True
    analyzer = "fragile-1"

    def analyze(self, path):
        name = os.path.basename(path)
        if name.startswith("segfault"):
            os.kill(os.getpid(), signal.SIGSEGV)
        if name.startswith("hang"):
            time.sleep(60)
        if name.startswith("raise"):
            raise ValueError("cannot decode")
        if name.startswith("corelimit"):
            import resource
            return TrackMetadata(path=path, bpm=float(resource.getrlimit(resource.RLIMIT_CORE)[0]), key="C",
                                 energy_profile=[], cue_points=[])
        return TrackMetadata(path=path, bpm=120.0, key="C", energy_profile=[0.1], cue_points=[0.0])
