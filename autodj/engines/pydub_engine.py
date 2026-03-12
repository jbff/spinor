import io
import os
import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment
from typing import List
from autodj.interfaces import AudioEngine
from autodj.models import TrackMetadata

class PydubAudioEngine(AudioEngine):
    def mix(self, tracks: List[TrackMetadata]) -> str:
        """
        Mixes a list of tracks into a single audio file with tempo matching and crossfading.
        
        For each track, it:
        1. Loads the audio.
        2. Adjusts the tempo to match the target BPM (from the first track) using librosa.
        3. Converts the audio to a pydub AudioSegment.
        4. Normalizes the gain.
        5. Crossfades it with the previous mix at a phrase boundary (cue point).
        """
        if not tracks:
            raise ValueError("No tracks provided for mixing.")

        # Target BPM is the BPM of the first track
        target_bpm = tracks[0].bpm
        combined_mix = None
        
        # 5-second crossfade
        crossfade_ms = 5000

        # To track where the current track starts relative to the start of the entire mix
        last_track_start_in_mix_ms = 0
        # To track the exit point of the current track
        last_track_exit_point_s = 0.0

        for i, track in enumerate(tracks):
            # 1. Load audio and adjust tempo if necessary
            y, sr = librosa.load(track.path, sr=None)
            
            rate = 1.0
            if abs(track.bpm - target_bpm) > 0.01:
                rate = target_bpm / track.bpm
                y = librosa.effects.time_stretch(y, rate=rate)

            # 2. Convert to pydub AudioSegment via a WAV buffer
            buffer = io.BytesIO()
            sf.write(buffer, y, sr, format='WAV')
            buffer.seek(0)
            track_segment = AudioSegment.from_file(buffer, format="wav")

            # 3. Gain adjustment / Normalization
            track_segment = track_segment.normalize()

            # Adjust cue points based on time stretch
            # Since the audio was stretched by 'rate', times are scaled by 1/rate
            adjusted_cue_points = [cp / rate for cp in track.cue_points]

            if combined_mix is None:
                combined_mix = track_segment
                last_track_start_in_mix_ms = 0
                # Default exit point: last cue point or the end of the track
                last_track_exit_point_s = adjusted_cue_points[-1] if adjusted_cue_points else (len(track_segment) / 1000.0)
            else:
                # 4. Crossfading logic
                # exit_point_in_mix_ms is the point where we want the crossfade to BEGIN
                exit_point_in_mix_ms = last_track_start_in_mix_ms + int(last_track_exit_point_s * 1000)
                
                # Trim the combined mix to transition point + crossfade duration
                # pydub.append(crossfade=ms) will crossfade the last 'ms' of the first segment
                combined_mix = combined_mix[:exit_point_in_mix_ms + crossfade_ms]
                
                # Ensure the segments are long enough for the crossfade
                actual_crossfade = min(crossfade_ms, len(combined_mix), len(track_segment))
                if actual_crossfade < 10: # Minimum crossfade
                     combined_mix = combined_mix.append(track_segment, crossfade=0)
                else:
                     combined_mix = combined_mix.append(track_segment, crossfade=actual_crossfade)
                
                # Update tracking for the next iteration
                # The newly added track starts at the exit point of the previous mix
                last_track_start_in_mix_ms = exit_point_in_mix_ms
                last_track_exit_point_s = adjusted_cue_points[-1] if adjusted_cue_points else (len(track_segment) / 1000.0)

        output_path = "mix.mp3"
        combined_mix.export(output_path, format="mp3")
        return output_path
