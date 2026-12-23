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


def _freeze_model_arrays(
    instance: pydantic.BaseModel,
    *,
    force_copy_keys: frozenset[str] = frozenset(),
) -> None:
    """Ensure every ``np.ndarray`` field on a frozen model is read-only.

    Copies arrays that are still writeable (e.g. after ``deepcopy`` or
    ``pickle.loads``) or supplied via ``model_copy(update=...)`` so the model
    never shares mutable memory with caller-held arrays.
    """
    state: dict[str, Any] = vars(instance)
    for k in type(instance).__pydantic_fields__:
        val = state.get(k)
        if isinstance(val, np.ndarray) and (
            val.flags.writeable or k in force_copy_keys
        ):
            arr = np.array(val, copy=True)
            arr.setflags(write=False)
            state[k] = arr


class _IndexMaskMixin:
    """Mixin for index and mask operations on arrays."""

    @staticmethod
    def get_mask_or_index(k: ArrayLike, n: int) -> np.ndarray:
        """Convert input to boolean mask or sorted unique integer indices.

        Args:
            k: Boolean mask or integer indices.
            n: Total length.

        Returns:
            Boolean mask of length ``n`` or unique integer index array.
        """
        if np.isscalar(k):
            if isinstance(k, bool | np.bool_):
                return np.full(n, bool(k), dtype=bool)
            if isinstance(k, int | np.integer):
                k = [int(k)]
            else:
                raise TypeError(f"Unsupported type({type(k)}): {k}.")
        subset = np.asarray(k).ravel()
        if subset.dtype == bool:
            if subset.size != n:
                raise KeyError(
                    f"Expected {n} boolean array, but {subset.size} got."
                )
            return subset
        if subset.size and not np.issubdtype(subset.dtype, np.integer):
            if np.issubdtype(subset.dtype, np.floating):
                if not (
                    bool(np.all(np.isfinite(subset)))
                    and bool(np.all(subset == np.trunc(subset)))
                ):
                    raise TypeError(
                        "Expected boolean or integer indices, "
                        f"got non-integral floating values ({subset.dtype})."
                    )
            else:
                raise TypeError(
                    "Expected boolean or integer indices, "
                    f"got dtype {subset.dtype}."
                )
        subset = np.unique(subset.astype(int))
        if subset.size and (subset[0] < 0 or subset[-1] >= n):
            raise KeyError(
                f"Expected 0-{n - 1} integer array, but got values in "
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

    model_config = pydantic.ConfigDict(ser_json_inf_nan="strings")

    @classmethod
    def get_pyarrow_schema(cls) -> "pa.Schema":
        """Get the pyarrow schema of this class."""
        from graphatoms.base.arrow_schema import get_pyarrow_schema

        return get_pyarrow_schema(cls)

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

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        for k in self.__pydantic_fields__:
            v0 = getattr(self, k, None)
            v1 = getattr(other, k, None)
            if (v0 is None) != (v1 is None):
                return False
            if v0 is None and v1 is None:
                continue
            if np.isscalar(v0) and np.isscalar(v1):
                is_bool0 = isinstance(v0, bool | np.bool_)
                is_bool1 = isinstance(v1, bool | np.bool_)
                if is_bool0 != is_bool1:
                    return False
                if (
                    isinstance(v0, int | np.integer)
                    and isinstance(v1, int | np.integer)
                    and not is_bool0
                ):
                    if int(v0) != int(v1):
                        return False
                elif (
                    isinstance(v0, Real)
                    and isinstance(v1, Real)
                    and not is_bool0
                ):
                    f0, f1 = float(v0), float(v1)
                    if math.isnan(f0) or math.isnan(f1):
                        return False
                    if f0 != f1 and (
                        math.isinf(f0) or math.isinf(f1) or abs(f0 - f1) > 1e-9
                    ):
                        return False
                elif v0 != v1:
                    return False
                continue

            type0, type1 = type(v0), type(v1)
            if type0 is not type1:
                return False
            if issubclass(type0, pydantic.BaseModel | Sequence | Mapping):
                if v0 != v1:
                    return False
            elif type0 is np.ndarray:
                assert isinstance(v0, np.ndarray)  # noqa: S101 - type narrowing
                assert isinstance(v1, np.ndarray)  # noqa: S101 - type narrowing
                if v0.shape != v1.shape:
                    return False
                is_bool_arr0 = v0.dtype == np.bool_
                is_bool_arr1 = v1.dtype == np.bool_
                if is_bool_arr0 != is_bool_arr1:
                    return False
                is_inexact = (
                    np.issubdtype(v0.dtype, np.floating)
                    or np.issubdtype(v0.dtype, np.complexfloating)
                    or np.issubdtype(v1.dtype, np.floating)
                    or np.issubdtype(v1.dtype, np.complexfloating)
                )
                if is_inexact:
                    if np.array_equal(v0, v1) or np.allclose(v0, v1):
                        continue
                    return False
                if np.array_equal(v0, v1):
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

    All instances are frozen (hashable, immutable) with read-only NumPy
    arrays preserved across ``model_copy``, ``deepcopy``, and ``pickle``.
    """

    model_config = pydantic.ConfigDict(frozen=True, ser_json_inf_nan="strings")

    @override
    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        new = super().model_copy(update=update, deep=deep)
        _freeze_model_arrays(
            new,
            force_copy_keys=frozenset(update.keys()) if update else frozenset(),
        )
        return new

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        _freeze_model_arrays(self)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        new = super().__deepcopy__(memo=memo)
        _freeze_model_arrays(new)
        return new

    @override
    def __hash__(self) -> int:
        """Hash based on content."""
        return hash(self.hash)

    @cached_property
    def hash(self) -> str:
        """Get the HASH string of this object."""
        raise NotImplementedError("hash is not implemented for this class.")
