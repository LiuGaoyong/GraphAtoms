# ruff: noqa D103
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, override
import weakref
import numpy as np
import pytest

from graphatoms.base import NDArray, OurBaseModel, numpy_validator


###########################################################################
# Test for OurBaseModel (arrays.py & model.py & serialize.py & arrow_schema.py)
class Mock(OurBaseModel):  # noqa: D101
    frequencies: Annotated[NDArray, numpy_validator()] | None = None
    energy: float | None = None

    def _string(self) -> str:
        return "Mock"

    @cached_property
    @override
    def hash(self) -> str:
        return ""


@pytest.fixture(scope="module")
def mock_object() -> Mock:
    return Mock(
        frequencies=np.random.rand(10, 3),
        energy=1.0,
    )


@pytest.mark.parametrize("format", OurBaseModel.SUPPORTED_IO_FORMATS())
def test_io_for_OurBaseModel(mock_object: Mock, format) -> None:
    print(mock_object.__slots__)
    print(weakref.ref(mock_object))
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / f"mock.{format}"
        p = mock_object.write(p)
        if format not in ("npz", "pickle", "pkl"):
            print("\n", "=" * 32, format, "=" * 32)
            print(p.read_text(), "\n")
        new = Mock.read(p, allow_pickle=True)  # we wrote this file ourselves
        assert new == mock_object


def test_read_refuses_pickle_by_default(mock_object: Mock) -> None:
    with TemporaryDirectory() as tmp:
        p = mock_object.write(Path(tmp) / "mock.pkl")
        with pytest.raises(ValueError, match="allow_pickle"):
            Mock.read(p)


@pytest.mark.parametrize("format", OurBaseModel.SUPPORTED_CONVERT_FORMATS())
def test_convert_for_OurBaseModel(mock_object: Mock, format) -> None:
    print()
    print("\n", "=" * 32, format, "=" * 32)
    print("Original object:\n", repr(mock_object), "\n")
    obj = mock_object.convert_to(format)
    print("Converted object:\n", obj, "\n")
    if isinstance(obj, (str, bytes)):
        print("The length of converted object:", len(obj), "\n")
    new = Mock.convert_from(obj, format)
    print("Reconstructed object:\n", repr(new), "\n")
    assert new == mock_object


def test_get_pyarrow_schema() -> None:
    print(Mock.get_pyarrow_schema())
