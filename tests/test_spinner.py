import unittest
from autodj.spinner import Spinner
from autodj.models import TrackMetadata, MixStyle

class TestSpinner(unittest.TestCase):
    def setUp(self):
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
        # Use CONTEXTUAL style for energy preference test
        self.spinner = Spinner([TrackMetadata(**m) for m in self.metadata], style=MixStyle.CONTEXTUAL)

    def test_load_metadata(self):
        self.assertEqual(len(self.spinner.tracks), 4)
        self.assertIsInstance(self.spinner.tracks[0], TrackMetadata)


if __name__ == '__main__':
    unittest.main()
