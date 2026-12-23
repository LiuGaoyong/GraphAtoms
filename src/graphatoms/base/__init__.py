"""Pydantic/numpydantic base models, array validators and serialization."""

from typing import TYPE_CHECKING, Any

from graphatoms.base.arrays import NDArray, numpy_validator
from graphatoms.base.model import OurBaseModel, OurFrozenModel

if TYPE_CHECKING:
    from graphatoms.base.arrow_schema import get_pyarrow_schema

__all__ = [
    "NDArray",
    "OurBaseModel",
    "OurFrozenModel",
    "get_pyarrow_schema",
    "numpy_validator",
]


def __getattr__(name: str) -> Any:
    """Lazily expose optional PyArrow schema helper."""
    if name == "get_pyarrow_schema":
        from graphatoms.base.arrow_schema import get_pyarrow_schema

        globals()[name] = get_pyarrow_schema
        return get_pyarrow_schema
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
