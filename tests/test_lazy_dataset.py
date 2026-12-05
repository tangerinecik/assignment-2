from pathlib import Path

import numpy as np
import pytest

from datasets import LazyAudioDataset, LazyImageDataset
from tests.conftest import FAKE_IMAGE, FAKE_WAVEFORM, FILES, SAMPLING_RATE


@pytest.mark.parametrize("dataset_class", [LazyImageDataset, LazyAudioDataset])
def test_lazy_loading(
    dataset_class: type[LazyImageDataset | LazyAudioDataset],
    dataset_folder: Path,
    opened_files: list[str],
) -> None:
    dataset = dataset_class(dataset_folder)

    assert [(str(path), label) for path, label in dataset.data] == FILES
    assert opened_files == []


def test_lazy_image_getitem(dataset_folder: Path, opened_files: list[str]) -> None:
    """dataset[i] opens only that image."""
    dataset = LazyImageDataset(dataset_folder)

    image, label = dataset[2]

    assert opened_files == [FILES[2][0]]
    assert label == FILES[2][1]
    assert isinstance(image, np.ndarray)
    assert np.array_equal(image, FAKE_IMAGE)


def test_lazy_audio_getitem(dataset_folder: Path, opened_files: list[str]) -> None:
    """dataset[i] opens only that audio file."""
    dataset = LazyAudioDataset(dataset_folder)

    (waveform, sampling_rate), label = dataset[0]

    assert opened_files == [FILES[0][0]]
    assert label == FILES[0][1]
    assert sampling_rate == SAMPLING_RATE
    assert np.array_equal(waveform, FAKE_WAVEFORM)
