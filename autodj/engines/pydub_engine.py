import io
import os
import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment
from pydub.effects import low_pass_filter, high_pass_filter
from typing import List, Tuple, Optional
from autodj.interfaces import AudioEngine
from autodj.models import TrackMetadata
from autodj.tempo_curve import TempoCurve, CurveType, get_transition_curve

class PydubAudioEngine(AudioEngine):
    def mix(self, tracks: List[TrackMetadata], output_path: str = "mix.mp3") -> str:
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
            print(f"Processing track [{i+1}/{len(tracks)}]: {os.path.basename(track.path)}")
            
            # 1. Load audio (preserving stereo) and adjust tempo if necessary
            y, sr = librosa.load(track.path, sr=None, mono=False)
            
            rate = 1.0
            if abs(track.bpm - target_bpm) > 0.01:
                print(f"  - Time-stretching from {track.bpm:.1f} to {target_bpm:.1f} BPM...")
                rate = target_bpm / track.bpm
                y = librosa.effects.time_stretch(y, rate=rate)

            print("  - Loading and normalizing...")
            # 2. Convert to pydub AudioSegment via a WAV buffer
            buffer = io.BytesIO()
            # soundfile expects (samples, channels), librosa returns (channels, samples) for stereo
            y_to_write = y.T if y.ndim > 1 else y
            sf.write(buffer, y_to_write, sr, format='WAV')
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
                print(f"  - Applying {crossfade_ms/1000:.1f}s crossfade...")
                # 4. Crossfading logic
                # exit_point_in_mix_ms is the point where we want the crossfade to BEGIN
                exit_point_in_mix_ms = last_track_start_in_mix_ms + int(last_track_exit_point_s * 1000)
                
                # Ensure the crossfade doesn't start earlier than intended if a track is short.
                # The crossfade should overlap the end of combined_mix with the start of track_segment.
                # If combined_mix doesn't have enough audio after exit_point_in_mix_ms, we reduce crossfade.
                available_after_exit = max(0, len(combined_mix) - exit_point_in_mix_ms)
                actual_crossfade = min(crossfade_ms, len(track_segment), available_after_exit)
                
                # Trim the combined mix to transition point + actual crossfade duration
                combined_mix = combined_mix[:exit_point_in_mix_ms + actual_crossfade]
                
                if actual_crossfade < 10: # Minimum crossfade to avoid pydub issues
                     combined_mix = combined_mix.append(track_segment, crossfade=0)
                else:
                     combined_mix = combined_mix.append(track_segment, crossfade=actual_crossfade)
                
                # Update tracking for the next iteration
                # The newly added track starts at the exit point of the previous mix
                last_track_start_in_mix_ms = exit_point_in_mix_ms
                last_track_exit_point_s = adjusted_cue_points[-1] if adjusted_cue_points else (len(track_segment) / 1000.0)

        combined_mix.export(output_path, format="mp3")
        return output_path

    def apply_low_cut(self, audio: AudioSegment, cutoff_hz: float = 100.0) -> AudioSegment:
        """
        Apply high-pass filter to remove bass frequencies.

        Args:
            audio: AudioSegment to process
            cutoff_hz: Frequency cutoff in Hz (default: 100 Hz)

        Returns:
            Processed AudioSegment with bass frequencies removed
        """
        return high_pass_filter(audio, cutoff_hz)

    def apply_high_cut(self, audio: AudioSegment, cutoff_hz: float = 8000.0) -> AudioSegment:
        """
        Apply low-pass filter to remove high frequencies.

        Args:
            audio: AudioSegment to process
            cutoff_hz: Frequency cutoff in Hz (default: 8000 Hz)

        Returns:
            Processed AudioSegment with high frequencies removed
        """
        return low_pass_filter(audio, cutoff_hz)

    def eq_crossfade(
        self,
        track1: AudioSegment,
        track2: AudioSegment,
        duration_ms: int,
        bass_cutoff: float = 100.0
    ) -> AudioSegment:
        """
        Crossfade with bass swap EQ technique.

        During the crossfade:
        - Track 1: Bass frequencies removed (high-pass filtered)
        - Track 2: Only bass frequencies (low-pass filtered)
        - Gradually transition from track1+bass_track2 to track2

        This creates a smoother transition by swapping bass lines.

        Args:
            track1: Outgoing track (AudioSegment)
            track2: Incoming track (AudioSegment)
            duration_ms: Crossfade duration in milliseconds
            bass_cutoff: Bass frequency cutoff in Hz (default: 100 Hz)

        Returns:
            Crossfaded AudioSegment
        """
        # Ensure tracks are long enough for crossfade
        if len(track1) < duration_ms:
            duration_ms = len(track1)
        if len(track2) < duration_ms:
            duration_ms = len(track2)

        # Get the crossfade sections
        track1_tail = track1[-duration_ms:]
        track2_head = track2[:duration_ms]

        # Apply EQ filters
        track1_tail_high = high_pass_filter(track1_tail, bass_cutoff)
        track2_head_bass = low_pass_filter(track2_head, bass_cutoff)

        # First half: track1 (no bass) + track2 (bass only)
        # Second half: standard crossfade to track2
        half_duration = duration_ms // 2

        # First half: overlay bass from track2 on track1
        first_half_high = track1_tail_high[:half_duration]
        first_half_bass = track2_head_bass[:half_duration]
        first_half = first_half_high.overlay(first_half_bass)

        # Second half: standard crossfade from mixed to track2
        second_half_high = track1_tail_high[half_duration:duration_ms]
        second_half_full = track2_head[half_duration:duration_ms]

        # Crossfade second half
        if len(second_half_high) > 10:
            second_half = second_half_high.append(
                second_half_full,
                crossfade=min(len(second_half_high) // 2, len(second_half_full))
            )
        else:
            second_half = second_half_full

        # Combine
        result = first_half + second_half

        # Add the non-crossfade parts
        track1_main = track1[:-duration_ms]
        final = track1_main + result + track2[duration_ms:]

        return final

    def mix_with_curves(
        self,
        tracks: List[TrackMetadata],
        output_path: str = "mix.mp3",
        use_eq: bool = True,
        crossfade_duration: float = 5.0
    ) -> str:
        """
        Mix tracks with smooth tempo transitions and optional EQ mixing.

        This is an enhanced version of mix() that:
        1. Uses tempo curves for gradual BPM changes
        2. Optionally uses EQ crossfade for bass-swap transitions
        3. Considers track structure (drops, breakdowns) for better cue points

        Args:
            tracks: List of tracks to mix
            output_path: Output file path
            use_eq: Whether to use EQ crossfade (default: True)
            crossfade_duration: Crossfade duration in seconds (default: 5.0)

        Returns:
            Path to the output file
        """
        if not tracks:
            raise ValueError("No tracks provided for mixing.")

        combined_mix = None
        current_bpm = tracks[0].bpm
        crossfade_ms = int(crossfade_duration * 1000)

        for i, track in enumerate(tracks):
            print(f"Processing track [{i+1}/{len(tracks)}]: {os.path.basename(track.path)}")

            # Load audio
            y, sr = librosa.load(track.path, sr=None, mono=False)

            # Apply tempo curve transition if BPM changes
            if i > 0 and abs(track.bpm - current_bpm) > 1.0:
                print(f"  - Creating tempo transition from {current_bpm:.1f} to {track.bpm:.1f} BPM...")
                curve = get_transition_curve(current_bpm, track.bpm)
                # For now, we do a simple tempo change
                # Full tempo curve implementation would segment and stretch
                rate = track.bpm / current_bpm
            else:
                rate = 1.0
                # If transitioning to track with different BPM, update current
                if abs(track.bpm - current_bpm) > 1.0:
                    current_bpm = track.bpm

            # Time-stretch if needed
            if abs(rate - 1.0) > 0.01:
                print(f"  - Time-stretching from {track.bpm:.1f} to {current_bpm:.1f} BPM...")
                y = librosa.effects.time_stretch(y, rate=rate)

            print("  - Loading and normalizing...")
            # Convert to AudioSegment
            buffer = io.BytesIO()
            y_to_write = y.T if y.ndim > 1 else y
            sf.write(buffer, y_to_write, sr, format='WAV')
            buffer.seek(0)
            track_segment = AudioSegment.from_file(buffer, format="wav")
            track_segment = track_segment.normalize()

            # Adjust cue points
            adjusted_cue_points = [cp / rate for cp in track.cue_points]

            # Get transition point (use drops/intro if available)
            exit_point = self._get_exit_point(track, adjusted_cue_points, track_segment)
            intro_point = self._get_intro_point(track, adjusted_cue_points)

            if combined_mix is None:
                # First track - play from intro if available
                intro_ms = int(intro_point * 1000) if intro_point else 0
                combined_mix = track_segment[intro_ms:]
            else:
                # Crossfade transition
                print(f"  - Applying {'EQ ' if use_eq else ''}crossfade...")

                exit_ms = len(combined_mix) - crossfade_ms

                # Adjust crossfade duration if track is short
                actual_crossfade = min(crossfade_ms, len(track_segment), len(combined_mix) - exit_ms)
                actual_crossfade = max(actual_crossfade, 10)

                # Trim combined mix to exit point
                combined_mix = combined_mix[:exit_ms + actual_crossfade]

                # Get intro section of new track
                intro_ms = int(intro_point * 1000) if intro_point else 0
                track_intro = track_segment[intro_ms:intro_ms + actual_crossfade]

                if use_eq and actual_crossfade >= 100:
                    # Use EQ crossfade for smoother transition
                    transition = self.eq_crossfade(
                        combined_mix[-actual_crossfade:],
                        track_intro,
                        duration_ms=actual_crossfade,
                        bass_cutoff=100.0
                    )
                    combined_mix = combined_mix[:-actual_crossfade] + transition + track_segment[intro_ms + actual_crossfade:]
                else:
                    # Standard crossfade
                    if actual_crossfade < 10:
                        combined_mix = combined_mix.append(track_segment[intro_ms:], crossfade=0)
                    else:
                        combined_mix = combined_mix.append(track_segment[intro_ms:], crossfade=actual_crossfade)

        combined_mix.export(output_path, format="mp3")
        return output_path

    def _get_exit_point_with_type(
        self,
        track: TrackMetadata,
        cue_points: List[float],
        segment: AudioSegment
    ) -> Tuple[str, float]:
        """Get the best exit point for a track with type information.

        Priority order:
        1. Last drop (at least 30s before end)
        2. Last breakdown (if no drops)
        3. Last cue point (phrase boundary)
        4. Track end

        Returns:
            Tuple of (type, time_in_seconds)
        """
        track_duration = len(segment) / 1000.0

        # Priority 1: Last drop before outro
        if track.drops:
            for drop in reversed(track.drops):
                if drop < track_duration - 30:
                    return ("drop", float(drop))

        # Priority 2: Last breakdown before outro
        if track.breakdowns:
            for breakdown in reversed(track.breakdowns):
                if breakdown < track_duration - 30:
                    return ("breakdown", float(breakdown))

        # Priority 3: Last cue point
        if cue_points:
            return ("cue", cue_points[-1])

        # Priority 4: End
        return ("end", track_duration)

    def _get_exit_point(
        self,
        track: TrackMetadata,
        cue_points: List[float],
        segment: AudioSegment
    ) -> float:
        """Get the best exit point for a track (in seconds)."""
        _, time = self._get_exit_point_with_type(track, cue_points, segment)
        return time

    def _get_intro_point(self, track: TrackMetadata, cue_points: List[float]) -> Optional[float]:
        """Get the intro end point for a track (in seconds)."""
        # Use intro_end if available
        if track.intro_end is not None:
            return track.intro_end

        # Use first cue point if available
        if cue_points:
            return cue_points[0]

        return None
