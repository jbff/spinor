import librosa
import numpy as np
from autodj.interfaces import FeatureProvider
from autodj.models import TrackMetadata

class LibrosaFeatureProvider(FeatureProvider):
    def analyze(self, path: str) -> TrackMetadata:
        # Load audio (preserving stereo if present)
        y, sr = librosa.load(path, mono=False)
        
        # Convert to mono for analysis functions that expect it
        y_mono = librosa.to_mono(y) if y.ndim > 1 else y
        
        # 1. BPM and beat frames
        tempo, beat_frames = librosa.beat.beat_track(y=y_mono, sr=sr)
        # librosa 0.10+ returns tempo as an array if not specified, 
        # but usually it's a float or a 1-element array.
        if isinstance(tempo, np.ndarray):
            bpm = float(tempo[0])
        else:
            bpm = float(tempo)
        
        # 2. Key Estimation (Simple major/minor)
        # Using chroma features
        chroma = librosa.feature.chroma_stft(y=y_mono, sr=sr)
        chroma_sum = np.sum(chroma, axis=1)
        
        # Pitch classes
        pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        # Find dominant pitch class
        key_idx = int(np.argmax(chroma_sum))
        
        # Basic major/minor heuristic:
        # Check relative energy of minor third (idx+3) vs major third (idx+4)
        minor_3rd_idx = (key_idx + 3) % 12
        major_3rd_idx = (key_idx + 4) % 12
        
        if chroma_sum[minor_3rd_idx] > chroma_sum[major_3rd_idx]:
            key_name = f"{pitch_classes[key_idx]}m"
        else:
            key_name = f"{pitch_classes[key_idx]}"
        
        # 3. Energy Profile
        # RMS energy
        rms = librosa.feature.rms(y=y_mono)[0]
        # Resample energy profile to a fixed number of points (e.g., 100)
        num_points = 100
        if len(rms) > 0:
            # Simple downsampling by averaging blocks
            block_size = max(1, len(rms) // num_points)
            energy_profile = []
            for i in range(0, len(rms), block_size):
                if len(energy_profile) < num_points:
                    energy_profile.append(float(np.mean(rms[i:i+block_size])))
        else:
            energy_profile = [0.0] * num_points
            
        # Ensure it has exactly num_points if possible
        while len(energy_profile) < num_points:
            energy_profile.append(0.0)
        energy_profile = energy_profile[:num_points]

        # 4. Cue Points (e.g., every 32 beats)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        # Identify phrase boundaries (every 32 beats)
        cue_points = [float(t) for i, t in enumerate(beat_times) if i % 32 == 0]
        
        return TrackMetadata(
            path=path,
            bpm=bpm,
            key=key_name,
            energy_profile=energy_profile,
            cue_points=cue_points
        )
