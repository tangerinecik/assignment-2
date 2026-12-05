from copy import deepcopy
from typing import override

from datasets.data_types import DataPoint
from datasets.dataset import Dataset


class EagerDataset(Dataset):
    """Loads every file into memory when the dataset is made"""

    @override
    def _load(self) -> list[tuple[DataPoint, int]]:
        """Open every file now and store it with its label"""
        return [
            (self._load_single_data(path), label) for path, label in self._find_files()
        ]

    @override
    def __getitem__(self, index: int) -> tuple[DataPoint, int]:
        """Return a copy of the already loaded data point and its label"""
        data_point, label = self._data[index]
        return deepcopy(data_point), label
