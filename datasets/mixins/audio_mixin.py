from pathlib import Path

import librosa

from datasets.data_types import AudioData
from datasets.exceptions import AudioNotFoundError


class AudioMixin:
    """to open audio with librosa."""

    def _load_single_data(self, path: Path) -> AudioData:
        """Opens an audio file and return (waveform, sampling rate)."""
        # librosa 1.0 gives a RuntimeError (not FileNotFoundError) for missing files
        try:
            waveform, sampling_rate = librosa.load(path, sr=None)
        except (FileNotFoundError, RuntimeError) as error:
            raise AudioNotFoundError(path) from error
        return waveform, sampling_rate
