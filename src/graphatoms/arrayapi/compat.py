from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from graphatoms.arrayapi.typing import Array, ArrayNamespace

_NUMPY_SCALAR_OR_NONE = (np.ndarray, np.generic, int, float, complex, bool)


def get_namespace(
    *xs: Array | complex | None,
    use_compat: bool | None = None,
) -> ArrayNamespace:
    """Return the array-API namespace shared by ``xs``.

    Fast-paths pure NumPy inputs without importing ``array_api_compat`` or the
    10k-line vendored typing module.
    """
    if use_compat is not True and xs:
        has_ndarray = False
        all_numpy_or_scalar = True
        for x in xs:
            if x is None:
                continue
            if isinstance(x, np.ndarray):
                has_ndarray = True
            elif not isinstance(x, _NUMPY_SCALAR_OR_NONE):
                all_numpy_or_scalar = False
                break
        if has_ndarray and all_numpy_or_scalar:
            return cast("ArrayNamespace", np)
    from array_api_compat import array_namespace

    return cast(
        "ArrayNamespace",
        array_namespace(*xs, use_compat=use_compat),  # type: ignore[arg-type]
    )
