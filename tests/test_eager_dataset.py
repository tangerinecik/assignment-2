from pathlib import Path

import numpy as np

from datasets import EagerAudioDataset, EagerImageDataset
from tests.conftest import FAKE_IMAGE, FAKE_WAVEFORM, FILES, SAMPLING_RATE

ALL_PATHS = [path for path, _ in FILES]
ALL_LABELS = [label for _, label in FILES]


def test_eager_image_loading(dataset_folder: Path, opened_files: list[str]) -> None:
    dataset = EagerImageDataset(dataset_folder)

    assert opened_files == ALL_PATHS
    assert [label for _, label in dataset.data] == ALL_LABELS
    assert all(np.array_equal(image, FAKE_IMAGE) for image, _ in dataset.data)


def test_eager_audio_loading(dataset_folder: Path, opened_files: list[str]) -> None:
    dataset = EagerAudioDataset(dataset_folder)

    assert opened_files == ALL_PATHS
    assert [label for _, label in dataset.data] == ALL_LABELS
    assert all(rate == SAMPLING_RATE for (_, rate), _ in dataset.data)


def test_eager_image_getitem(dataset_folder: Path, opened_files: list[str]) -> None:
    dataset = EagerImageDataset(dataset_folder)
    opened_files.clear()

    image, label = dataset[1]

    assert opened_files == []
    assert label == FILES[1][1]
    assert isinstance(image, np.ndarray)
    assert np.array_equal(image, FAKE_IMAGE)


def test_eager_audio_getitem(dataset_folder: Path, opened_files: list[str]) -> None:
    dataset = EagerAudioDataset(dataset_folder)
    opened_files.clear()

    (waveform, sampling_rate), label = dataset[2]

    assert opened_files == []
    assert label == FILES[2][1]
    assert sampling_rate == SAMPLING_RATE
    assert np.array_equal(waveform, FAKE_WAVEFORM)
