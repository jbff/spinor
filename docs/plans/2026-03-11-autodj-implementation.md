# AutoDJ Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Python AutoDJ script with scan and spin modes using librosa and pydub.

**Architecture:** Modular design with `FeatureProvider` and `AudioEngine` interfaces to allow for future integration of advanced audio analysis/mixing libraries.

**Tech Stack:** Python, `librosa`, `pydub`, `numpy`, `scipy`.

---

### Task 1: Environment Setup & Dependencies

**Files:**
- Create: `requirements.txt`
- Create: `setup.py`

**Step 1: Write requirements.txt**
```text
librosa
pydub
numpy
scipy
```

**Step 2: Install dependencies**
Run: `pip install -r requirements.txt`

**Step 3: Verify installation**
Run: `python -c "import librosa; import pydub; print('Ready')"`
Expected: PASS with "Ready"

**Step 4: Commit**
```bash
git add requirements.txt
git commit -m "chore: add dependencies"
```

### Task 2: Core Interfaces & Data Models

**Files:**
- Create: `autodj/models.py`
- Create: `autodj/interfaces.py`

**Step 1: Define TrackMetadata**
```python
from dataclasses import dataclass
from typing import List

@dataclass
class TrackMetadata:
    path: str
    bpm: float
    key: str
    energy_profile: List[float]
    cue_points: List[float]
```

**Step 2: Define Interfaces**
```python
from abc import ABC, abstractmethod

class FeatureProvider(ABC):
    @abstractmethod
    def analyze(self, path: str) -> TrackMetadata:
        pass

class AudioEngine(ABC):
    @abstractmethod
    def mix(self, tracks: List[TrackMetadata]) -> str:
        pass
```

**Step 3: Commit**
```bash
git add autodj/models.py autodj/interfaces.py
git commit -m "feat: add core interfaces and models"
```

### Task 3: Librosa Analysis Provider

**Files:**
- Create: `autodj/providers/librosa_provider.py`
- Test: `tests/test_librosa_provider.py`

**Step 1: Implement LibrosaFeatureProvider**
Implement `analyze` using `librosa.beat.beat_track` for BPM and chromagram for key.

**Step 2: Write tests for analysis**
Mock audio and verify BPM/Key extraction.

**Step 3: Commit**
```bash
git add autodj/providers/librosa_provider.py tests/test_librosa_provider.py
git commit -m "feat: implement librosa analysis provider"
```

### Task 4: Scan Mode Implementation

**Files:**
- Create: `autodj/cli.py`
- Create: `autodj/scanner.py`

**Step 1: Implement directory walker**
Find audio files recursively.

**Step 2: Implement metadata storage**
Save `TrackMetadata` to `metadata.json`.

**Step 3: Commit**
```bash
git add autodj/cli.py autodj/scanner.py
git commit -m "feat: implement scan mode"
```

### Task 5: Pydub Mixing Engine

**Files:**
- Create: `autodj/engines/pydub_engine.py`
- Test: `tests/test_pydub_engine.py`

**Step 1: Implement PydubAudioEngine**
Implement crossfading and tempo matching (using `librosa` for time-stretch if needed).

**Step 2: Commit**
```bash
git add autodj/engines/pydub_engine.py tests/test_pydub_engine.py
git commit -m "feat: implement pydub mixing engine"
```

### Task 6: Spin Mode (Match & Mix)

**Files:**
- Modify: `autodj/cli.py`
- Create: `autodj/spinner.py`

**Step 1: Implement track selection logic**
Harmonic matching (Camelot wheel) and BPM filtering.

**Step 2: Implement mix generation**
Generate `mix.mp3`.

**Step 3: Commit**
```bash
git add autodj/cli.py autodj/spinner.py
git commit -m "feat: implement spin mode"
```
