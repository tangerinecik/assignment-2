"""Demo: print data[0] of each dataset, then show the image or play the audio."""

import io
import sys

import cv2
import matplotlib.pyplot as plt
import soundfile

from datasets import (
    Dataset,
    EagerAudioDataset,
    EagerImageDataset,
    LazyAudioDataset,
    LazyImageDataset,
)
from datasets.data_types import AudioData, ImageData

if sys.platform == "win32":
    import winsound


def show_image(image: ImageData) -> None:
    """Show the image, cv2 uses BGR so we flip it to RGB first."""
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.show()


def play_audio(audio: AudioData) -> None:
    """Play the audio (only works on windows)."""
    if sys.platform != "win32":
        print("Playing audio only works on Windows, skipped.")
        return

    waveform, sampling_rate = audio
    wav_file = io.BytesIO()
    soundfile.write(wav_file, waveform, int(sampling_rate), format="WAV")
    winsound.PlaySound(wav_file.getvalue(), winsound.SND_MEMORY)


def demonstrate(dataset: Dataset) -> None:
    """Print data[0] and show or play dataset[0]."""
    print(f"\n----- {type(dataset).__name__} -----")
    print("data[0] =", dataset.data[0])

    data_point, label = dataset[0]
    print("label =", label)

    if isinstance(data_point, tuple):  # audio is (waveform, sampling rate)
        play_audio(data_point)
    else:
        show_image(data_point)


def main() -> None:
    """Run the demo for all 4 datasets."""
    demonstrate(LazyImageDataset("data/images"))
    demonstrate(EagerImageDataset("data/images"))
    demonstrate(LazyAudioDataset("data/audio"))
    demonstrate(EagerAudioDataset("data/audio"))


if __name__ == "__main__":
    main()
