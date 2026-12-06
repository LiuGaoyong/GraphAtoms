from typing import cast

from array_api_compat import array_namespace

from graphatoms.arrayapi.typing import Array, ArrayNamespace


def get_namespace(
    *xs: Array | complex | None,
    use_compat: bool | None = None,
) -> ArrayNamespace:
    """Return the array-API namespace shared by ``xs``.

    ``array_api_compat`` returns a plain module; it implements the
    ``ArrayNamespace`` protocol, so the result is typed as that protocol.
    """
    return cast(
        ArrayNamespace,
        array_namespace(*xs, use_compat=use_compat),  # type: ignore[arg-type]
    )
