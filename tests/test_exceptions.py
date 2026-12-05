from pathlib import Path

import pytest

from datasets import (
    AudioNotFoundError,
    ImageNotFoundError,
    LazyAudioDataset,
    LazyImageDataset,
)


def make_file(root: Path, name: str) -> Path:
    file = root / "category" / name
    file.parent.mkdir()
    file.touch()
    return file


def test_image_not_found(tmp_path: Path) -> None:
    file = make_file(tmp_path, "cat.png")
    dataset = LazyImageDataset(tmp_path)
    file.unlink()  # delete it after the dataset saved the path

    with pytest.raises(ImageNotFoundError):
        dataset[0]


def test_audio_not_found(tmp_path: Path) -> None:
    file = make_file(tmp_path, "yes.wav")
    dataset = LazyAudioDataset(tmp_path)
    file.unlink()

    with pytest.raises(AudioNotFoundError):
        dataset[0]
