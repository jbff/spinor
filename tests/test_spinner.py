import unittest
import json
import os
from autodj.spinner import Spinner
from autodj.models import TrackMetadata, MixStyle

class TestSpinner(unittest.TestCase):
    def setUp(self):
        # Create a mock metadata file
        self.metadata = [
            {
                "path": "track1.mp3",
                "bpm": 120.0,
                "key": "C",
                "energy_profile": [0.5] * 100,
                "cue_points": [0.0, 10.0]
            },
            {
                "path": "track2.mp3",
                "bpm": 122.0,
                "key": "G", # 9B (Camelot) - Adjacent to 8B (C)
                "energy_profile": [0.6] * 100,
                "cue_points": [0.0, 10.0]
            },
            {
                "path": "track3.mp3",
                "bpm": 128.0, # Too fast (>5% of 120)
                "key": "C",
                "energy_profile": [0.7] * 100,
                "cue_points": [0.0, 10.0]
            },
            {
                "path": "track4.mp3",
                "bpm": 118.0,
                "key": "Am", # 8A (Camelot) - Same number as 8B (C)
                "energy_profile": [0.55] * 100,
                "cue_points": [0.0, 10.0]
            }
        ]
        self.metadata_path = "test_metadata.json"
        with open(self.metadata_path, "w") as f:
            json.dump(self.metadata, f)

        # Use CONTEXTUAL style for energy preference test
        self.spinner = Spinner(self.metadata_path, style=MixStyle.CONTEXTUAL)

    def tearDown(self):
        if os.path.exists(self.metadata_path):
            os.remove(self.metadata_path)

    def test_load_metadata(self):
        self.assertEqual(len(self.spinner.tracks), 4)
        self.assertIsInstance(self.spinner.tracks[0], TrackMetadata)

    def test_get_camelot_key(self):
        self.assertEqual(self.spinner._get_camelot_key("C"), "8B")
        self.assertEqual(self.spinner._get_camelot_key("Am"), "8A")
        self.assertEqual(self.spinner._get_camelot_key("F#m"), "11A")

    def test_is_harmonic_match(self):
        # 8B matches 8B, 7B, 9B, 8A
        self.assertTrue(self.spinner._is_harmonic_match("8B", "8B"))
        self.assertTrue(self.spinner._is_harmonic_match("8B", "7B"))
        self.assertTrue(self.spinner._is_harmonic_match("8B", "9B"))
        self.assertTrue(self.spinner._is_harmonic_match("8B", "8A"))
        
        self.assertFalse(self.spinner._is_harmonic_match("8B", "7A"))
        self.assertFalse(self.spinner._is_harmonic_match("8B", "10B"))
        
        # Wrap around 12-1
        self.assertTrue(self.spinner._is_harmonic_match("12B", "1B"))
        self.assertTrue(self.spinner._is_harmonic_match("1B", "12B"))

    def test_energy_preference(self):
        # track1 energy: 0.5
        # Candidates:
        # track4: energy 0.55 (diff +0.05) -> Match, Ideal diff
        # track2: energy 0.60 (diff +0.10) -> Match
        
        current_track = self.spinner.tracks[0] # track1, 120bpm, C (8B), energy 0.5
        
        # We need to make sure track2 and track4 are both valid candidates for track1
        # track2: 122bpm (1.6%), G (9B) -> Valid
        # track4: 118bpm (1.6%), Am (8A) -> Valid
        
        # Based on our logic, track4 (diff +0.05) should be preferred over track2 (diff +0.10)
        next_track = self.spinner.pick_next_track(current_track, exclude=[current_track.path])
        self.assertEqual(next_track.path, "track4.mp3")

if __name__ == '__main__':
    unittest.main()
