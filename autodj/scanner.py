import os
import json
import concurrent.futures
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

    def scan_directory(self, directory: str, output_file: str = "metadata.json", num_threads: Optional[int] = None):
        """Scan directory, analyze files, and save to output_file."""
        audio_paths = self.find_audio_files(directory)
        results = []
        total = len(audio_paths)

        if not audio_paths:
            print(f"No audio files found in {directory}")
            return

        print(f"Found {total} files. Starting analysis with {num_threads or os.cpu_count()} threads...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            future_to_path = {executor.submit(self.provider.analyze, path): path for path in audio_paths}
            
            for i, future in enumerate(concurrent.futures.as_completed(future_to_path), 1):
                path = future_to_path[future]
                try:
                    metadata = future.result()
                    results.append(asdict(metadata))
                    print(f"[{i}/{total}] Analyzed: {path}")
                except Exception as e:
                    print(f"Error analyzing {path}: {e}")

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4)
        
        print(f"Saved metadata for {len(results)} files to {output_file}")
