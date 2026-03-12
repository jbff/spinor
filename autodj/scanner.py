import os
import json
from dataclasses import asdict
from typing import List, Optional
from autodj.models import TrackMetadata
from autodj.providers.librosa_provider import LibrosaFeatureProvider

class Scanner:
    def __init__(self, provider: Optional[LibrosaFeatureProvider] = None):
        self.provider = provider or LibrosaFeatureProvider()

    def find_audio_files(self, directory: str) -> List[str]:
        """Recursively find .mp3, .wav, .flac files in a given directory."""
        audio_files = []
        extensions = ('.mp3', '.wav', '.flac')
        for root, _, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(extensions):
                    audio_files.append(os.path.join(root, file))
        return sorted(audio_files)

    def scan_directory(self, directory: str, output_file: str = "metadata.json"):
        """Scan directory, analyze files, and save to output_file."""
        audio_paths = self.find_audio_files(directory)
        results = []

        for path in audio_paths:
            try:
                print(f"Analyzing: {path}")
                metadata = self.provider.analyze(path)
                results.append(asdict(metadata))
            except Exception as e:
                print(f"Error analyzing {path}: {e}")

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4)
        
        print(f"Saved metadata for {len(results)} files to {output_file}")
