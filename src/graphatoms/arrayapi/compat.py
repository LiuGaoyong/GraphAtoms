from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np

if TYPE_CHECKING:
    from graphatoms.arrayapi.typing import Array, ArrayNamespace

_NUMPY_SCALARS = (np.generic, int, float, complex, bool)
_COMPAT_NUMPY: Any = None
_BASE_NDARRAY_NS = getattr(np.ndarray, "__array_namespace__", None)


def _get_compat_numpy() -> Any:
    global _COMPAT_NUMPY
    if _COMPAT_NUMPY is None:
        from array_api_compat import numpy as compat_np

        _COMPAT_NUMPY = compat_np
    return _COMPAT_NUMPY


def _has_custom_ndarray_ns(x: Any) -> bool:
    """Return True if an ``np.ndarray`` subclass overrides namespace lookup."""
    return (
        type(x) is not np.ndarray
        and isinstance(x, np.ndarray)
        and getattr(type(x), "__array_namespace__", None)
        is not _BASE_NDARRAY_NS
    )


def get_namespace(
    *xs: Array | np.ndarray | complex | None,
    use_compat: bool | None = None,
) -> ArrayNamespace:
    """Return the array-API namespace shared by ``xs``.

    Fast-paths pure ``np.ndarray`` inputs (strict ``type(x) is np.ndarray``,
    so subclasses defining custom ``__array_namespace__`` are respected) while
    returning ``array_api_compat.numpy`` by default (or raw ``numpy`` when
    ``use_compat=False``) without loading the 10k-line vendored typing module.
    """
    if xs:
        has_ndarray = False
        all_plain_numpy_or_scalar = True
        has_custom_sub = False
        for x in xs:
            if x is None:
                continue
            if type(x) is np.ndarray and x.dtype.kind != "V":
                has_ndarray = True
            elif isinstance(x, _NUMPY_SCALARS):
                continue
            else:
                all_plain_numpy_or_scalar = False
                if _has_custom_ndarray_ns(x):
                    has_custom_sub = True
        if has_ndarray and all_plain_numpy_or_scalar:
            if use_compat is False:
                return cast("ArrayNamespace", np)
            return cast("ArrayNamespace", _get_compat_numpy())
        if has_custom_sub:
            from array_api_compat import array_namespace

            resolved: list[Any] = []
            for x in xs:
                if x is None or isinstance(x, int | float | complex | bool):
                    continue
                if _has_custom_ndarray_ns(x):
                    if use_compat is True:
                        raise ValueError(
                            "The given array does not have an "
                            "array-api-compat wrapper"
                        )
                    resolved.append(x.__array_namespace__())
                else:
                    resolved.append(
                        array_namespace(x, use_compat=use_compat)  # type: ignore[arg-type]
                    )
            unique: list[Any] = []
            for ns in resolved:
                if not any(ns is prev for prev in unique):
                    unique.append(ns)
            if len(unique) == 1:
                return cast("ArrayNamespace", unique[0])
            raise TypeError(f"Multiple namespaces for array inputs: {unique}")
    from array_api_compat import array_namespace

    return cast(
        "ArrayNamespace",
        array_namespace(*xs, use_compat=use_compat),  # type: ignore[arg-type]
    )
