from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path

from datasets.data_types import DataPoint


class Dataset(ABC):
    """Base class for a dataset   """

    def __init__(self, root: str | Path) -> None:
        """Save the root folder and load the data"""
        self._root = Path(root)
        self._data = self._load()

    @property
    def root(self) -> Path:
        """Root folder of the dataset """
        return self._root

    @property
    def data(self) -> list:
        """Copy of the (item, label) pairs"""
        return deepcopy(self._data)

    def _find_files(self) -> list[tuple[Path, int]]:
        """Get (path, label) for every file"""
        folders = sorted(folder for folder in self._root.iterdir() if folder.is_dir())
        return [
            (file, label)
            for label, folder in enumerate(folders)
            for file in sorted(folder.iterdir())
        ]

    @abstractmethod
    def _load(self) -> list:
        """Make the list of (item, label) pairs"""

    @abstractmethod
    def _load_single_data(self, path: Path) -> DataPoint:
        """Open one file and return what's in it (no label)."""

    @abstractmethod
    def __getitem__(self, index: int) -> tuple[DataPoint, int]:
        """Return (data point, label) at this index."""
