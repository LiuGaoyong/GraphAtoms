from abc import abstractmethod
from collections.abc import Mapping, Sequence
from functools import cached_property
import math
from numbers import Real
from typing import TYPE_CHECKING, Any, Self, override

import numpy as np
import pydantic
from numpy.typing import ArrayLike

from graphatoms.base.serialize import (
    PydanticIoFactoryMixin as PydanticFactoryMixin,
)

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["OurBaseModel", "OurFrozenModel"]


class _IndexMaskMixin:
    """Mixin for index and mask operations on arrays."""

    @staticmethod
    def get_mask_or_index(k: ArrayLike, n: int) -> np.ndarray:
        """Convert input to index array.

        Args:
            k: Boolean mask or integer indices.
            n: Total length.

        Returns:
            Index array (integers).
        """
        if np.isscalar(k):
            if isinstance(k, bool | np.bool_):
                return np.full(n, bool(k), dtype=bool)
            elif isinstance(k, int | np.integer):
                k = [int(k)]
            else:
                raise TypeError(f"Unsupported type({type(k)}): {k}.")
        subset = np.asarray(k).ravel()
        if subset.dtype == bool:
            if subset.size != n:
                raise KeyError(
                    f"Except {n} boolean array, but {subset.size} got."
                )
            return subset
        subset = np.unique(subset.astype(int))
        if subset.size and (subset[0] < 0 or subset[-1] >= n):
            raise KeyError(
                f"Except 0-{n - 1} integer array, but got values in "
                f"[{int(subset[0])}, {int(subset[-1])}]."
            )
        return subset

    @classmethod
    def get_index(cls, k: ArrayLike, n: int) -> np.ndarray:
        """Get integer indices from mask or index array."""
        result = cls.get_mask_or_index(k=k, n=n)
        if result.dtype == bool:
            result = np.flatnonzero(result)
        return result.astype(int, copy=False)

    @classmethod
    def get_mask(cls, k: ArrayLike, n: int) -> np.ndarray:
        """Get boolean mask from mask or index array."""
        result = cls.get_mask_or_index(k=k, n=n)
        if result.dtype != bool:
            mask = np.zeros(n, dtype=bool)
            mask[result] = True
            return mask
        return result.astype(bool, copy=False)


class OurBaseModel(PydanticFactoryMixin, _IndexMaskMixin):
    """Extended base class for Pydantic models with I/O support.

    Supports: json, npz, pickle, yaml/yml, toml, bytes (with compression).
    Only numpy ndarray and numpy-compatible scalars are supported.
    """

    @classmethod
    def get_pyarrow_schema(cls) -> "pa.Schema":
        """Get the pyarrow schema of this class."""
        import pyarrow as pa

        from graphatoms.base.arrow_schema import get_pyarrow_schema

        schema: pa.Schema = get_pyarrow_schema(cls)
        if "hashes" not in cls.__pydantic_fields__:
            return schema
        else:
            target_index: int = schema.get_field_index("hashes")
            new_field = schema.field("hashes").with_type(pa.string())
            return schema.set(target_index, new_field)

    def __repr__(self) -> str:
        return super().__repr__()

    def __getstate__(self) -> dict[str, Any]:
        """Serialize Pydantic model state while dropping derived caches."""
        state = super().__getstate__()
        fields = type(self).__pydantic_fields__
        state["__dict__"] = {
            k: v for k, v in state["__dict__"].items() if k in fields
        }
        return state

    @override
    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Copy the model, dropping every cached derived value.

        pydantic copies the instance ``__dict__``, which also holds the
        results of ``functools.cached_property``. After ``update`` those
        cached values describe the *old* data (e.g. ``area`` after new
        positions), so they are removed and recomputed on demand.
        """
        new = super().model_copy(update=update, deep=deep)
        fields = type(self).__pydantic_fields__
        state: dict[str, Any] = vars(new)  # the real, mutable instance dict
        for k in [k for k in state if k not in fields]:
            del state[k]
        return new

    def __eq__(self, other) -> bool:
        if not isinstance(other, self.__class__):
            return False
        for k in self.__pydantic_fields__:
            v0 = getattr(self, k, None)
            v1 = getattr(other, k, None)
            if (v0 is None) != (v1 is None):
                return False
            elif v0 is None and v1 is None:
                continue
            elif np.isscalar(v0) and np.isscalar(v1):
                is_bool0 = isinstance(v0, bool | np.bool_)
                is_bool1 = isinstance(v1, bool | np.bool_)
                if is_bool0 != is_bool1:
                    return False
                if (
                    isinstance(v0, Real)
                    and isinstance(v1, Real)
                    and not is_bool0
                ):
                    f0, f1 = float(v0), float(v1)
                    if math.isnan(f0) or math.isnan(f1):
                        return False
                    if abs(f0 - f1) > 1e-9:
                        return False
                elif v0 != v1:
                    return False
                continue

            type0, type1 = type(v0), type(v1)
            if type0 is not type1:
                return False
            elif issubclass(type0, pydantic.BaseModel | Sequence | Mapping):
                if not v0.__eq__(v1):
                    return False
            elif type0 is np.ndarray:
                assert isinstance(v0, np.ndarray)  # noqa: S101 - type narrowing
                assert isinstance(v1, np.ndarray)  # noqa: S101 - type narrowing
                if v0.shape != v1.shape:
                    return False
                if np.array_equal(v0, v1):
                    continue
                if (
                    np.issubdtype(v0.dtype, np.number)
                    and np.issubdtype(v1.dtype, np.number)
                    and np.allclose(v0, v1)
                ):
                    continue
                return False
            else:
                raise NotImplementedError(
                    "Unsupported type for __eq__: ", type0
                )
        return True

    @override
    def __str__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}({self._string()})"

    @abstractmethod
    def _string(self) -> str:
        """The string representation of this class.

        The expression like `str(obj)` will output
        `f"{self.__class__.__name__}({this_value})"`.
        """


class OurFrozenModel(OurBaseModel):
    """Immutable version of OurBaseModel.

    All instances are frozen (hashable, immutable).
    """

    model_config = pydantic.ConfigDict(frozen=True)

    @override
    def __hash__(self) -> int:
        """Hash based on content."""
        return hash(self.hash)

    @cached_property
    def hash(self) -> str:
        """Get the HASH string of this object."""
        raise NotImplementedError("hash is not implemented for this class.")
