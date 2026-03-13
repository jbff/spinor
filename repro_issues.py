import librosa
import numpy as np
import io
import soundfile as sf
from pydub import AudioSegment
from autodj.engines.pydub_engine import PydubAudioEngine
from autodj.models import TrackMetadata

def test_mono_vs_stereo():
    # Create a dummy stereo signal
    sr = 22050
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration))
    # Left channel: 440Hz, Right channel: 880Hz
    left = np.sin(2 * np.pi * 440 * t)
    right = np.sin(2 * np.pi * 880 * t)
    stereo = np.vstack([left, right]) # (2, samples)
    
    path = "stereo_test.wav"
    sf.write(path, stereo.T, sr)
    
    # Load with librosa.load(path, sr=None) as in the engine
    y, loaded_sr = librosa.load(path, sr=None)
    print(f"Loaded shape: {y.shape}")
    if len(y.shape) == 1:
        print("RESULT: Audio loaded as MONO (Issue confirmed)")
    else:
        print(f"RESULT: Audio loaded with {y.shape[0]} channels")

def test_crossfade_logic():
    engine = PydubAudioEngine()
    # Mock tracks
    # Track 1: 10s long, exit at 9s. Crossfade 5s.
    # Expected: crossfade from 9s to 10s (only 1s crossfade possible starting at 9s)
    # Current code: will crossfade 5s ending at 10s -> starts at 5s.
    
    sr = 22050
    t1 = np.zeros(sr * 10)
    t2 = np.zeros(sr * 10)
    
    sf.write("t1.wav", t1, sr)
    sf.write("t2.wav", t2, sr)
    
    tracks = [
        TrackMetadata(path="t1.wav", bpm=120.0, key="C", energy_profile=[], cue_points=[9.0]),
        TrackMetadata(path="t2.wav", bpm=120.0, key="C", energy_profile=[], cue_points=[9.0])
    ]
    
    # We can't easily check the internal state without more mocks or instrumenting, 
    # but we can check the total length of the mix.
    # Track 1 (10s) + Track 2 (10s) - crossfade.
    # If crossfade is 5s, length is 15s.
    # If crossfade is 1s, length is 19s.
    
    output = engine.mix(tracks)
    mix = AudioSegment.from_file(output)
    print(f"Mix length: {len(mix)}ms")
    # 10s + 10s - 5s = 15s = 15000ms
    # If it correctly reduced crossfade to 1s: 10s + 10s - 1s = 19s = 19000ms
    
    if len(mix) == 15000:
        print("RESULT: Crossfade was 5s, starting at 5s instead of 9s (Issue confirmed)")
    else:
        print(f"RESULT: Mix length is {len(mix)}ms")

if __name__ == "__main__":
    test_mono_vs_stereo()
    print("-" * 20)
    test_crossfade_logic()
