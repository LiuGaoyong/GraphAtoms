"""The array api wrapper of this package."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from graphatoms.arrayapi.compat import get_namespace

if TYPE_CHECKING:
    from graphatoms.arrayapi.typing import (
        Array,
        ArrayNamespace,
        LinalgNamespace,
    )

_TYPING_EXPORTS = frozenset({"Array", "ArrayNamespace", "LinalgNamespace"})

__all__ = [
    "Array",
    "ArrayNamespace",
    "LinalgNamespace",
    "get_namespace",
]


def __getattr__(name: str) -> Any:
    if name in _TYPING_EXPORTS:
        mod = importlib.import_module("graphatoms.arrayapi.typing")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
