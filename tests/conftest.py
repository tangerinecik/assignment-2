""" dataset folder and cv2.imread """

from pathlib import Path

import cv2
import librosa
import numpy as np
import pytest
from pyfakefs.fake_filesystem import FakeFilesystem

ROOT = Path("/dataset")

# folders get sorted, so cats = 0 and dogs = 1
FILES = [
    (str(ROOT / "cats" / "cat_1.png"), 0),
    (str(ROOT / "cats" / "cat_2.png"), 0),
    (str(ROOT / "dogs" / "dog_1.png"), 1),
]

FAKE_IMAGE = np.zeros((4, 4, 3), dtype=np.uint8)
FAKE_WAVEFORM = np.zeros(10, dtype=np.float32)
SAMPLING_RATE = 8000

# librosa loads this lazily, which breaks inside pyfakefs, so load it now
REAL_LIBROSA_LOAD = librosa.load


@pytest.fixture
def dataset_folder(fs: FakeFilesystem) -> Path:
    """Make the fake dataset folder."""
    for path, _ in FILES:
        fs.create_file(path)
    return ROOT


@pytest.fixture
def opened_files(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace cv2.imread and librosa.load and keep a list of opened files."""
    opened: list[str] = []

    def imread(path: str) -> np.ndarray:
        opened.append(str(path))
        return FAKE_IMAGE

    def load(path: str, sr: int | None = None) -> tuple[np.ndarray, int]:  # noqa: ARG001
        opened.append(str(path))
        return FAKE_WAVEFORM, SAMPLING_RATE

    monkeypatch.setattr(cv2, "imread", imread)
    monkeypatch.setattr(librosa, "load", load)
    return opened
