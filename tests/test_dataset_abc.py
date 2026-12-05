import inspect

import pytest

from datasets import Dataset


def test_dataset_is_abstract() -> None:
    assert inspect.isabstract(Dataset)
    with pytest.raises(TypeError):
        Dataset("data")  # ty: ignore[abstract-class-instantiation]


def test_dataset_has_getitem() -> None:
    assert hasattr(Dataset, "__getitem__")
    assert callable(Dataset.__getitem__)


def test_dataset_abstract_methods() -> None:
    assert Dataset.__abstractmethods__ == {
        "_load",
        "_load_single_data",
        "__getitem__",
    }


@pytest.mark.parametrize("name", ["root", "data"])
def test_dataset_read_only_properties(name: str) -> None:
    attribute = getattr(Dataset, name)
    assert isinstance(attribute, property)
    assert attribute.fset is None
