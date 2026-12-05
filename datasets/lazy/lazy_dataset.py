from pathlib import Path
from typing import override

from datasets.data_types import DataPoint
from datasets.dataset import Dataset


class LazyDataset(Dataset):
    """Lazy"""

    @override
    def _load(self) -> list[tuple[Path, int]]:
        """store the paths and labels"""
        return self._find_files()

    @override
    def __getitem__(self, index: int) -> tuple[DataPoint, int]:
        path, label = self._data[index]
        return self._load_single_data(path), label
