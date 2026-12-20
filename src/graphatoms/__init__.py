"""The chemical core classes for graph-theory analysis of atomistic systems."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphatoms.system.cluster import Cluster
    from graphatoms.system.gas import Gas
    from graphatoms.system.graph import SysGraph
    from graphatoms.system.local_key import (
        LocalAdsorptionMotif,
        SubstrateReference,
        local_adsorption_key,
        local_adsorption_keys,
        marked_core_key,
        rigid_substrate_bliss_key,
    )
    from graphatoms.system.system import System

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Cluster": ("graphatoms.system.cluster", "Cluster"),
    "Gas": ("graphatoms.system.gas", "Gas"),
    "LocalAdsorptionMotif": (
        "graphatoms.system.local_key",
        "LocalAdsorptionMotif",
    ),
    "SubstrateReference": (
        "graphatoms.system.local_key",
        "SubstrateReference",
    ),
    "SysGraph": ("graphatoms.system.graph", "SysGraph"),
    "System": ("graphatoms.system.system", "System"),
    "local_adsorption_key": (
        "graphatoms.system.local_key",
        "local_adsorption_key",
    ),
    "local_adsorption_keys": (
        "graphatoms.system.local_key",
        "local_adsorption_keys",
    ),
    "marked_core_key": ("graphatoms.system.local_key", "marked_core_key"),
    "rigid_substrate_bliss_key": (
        "graphatoms.system.local_key",
        "rigid_substrate_bliss_key",
    ),
}

__all__ = [
    "Cluster",
    "Gas",
    "LocalAdsorptionMotif",
    "SubstrateReference",
    "SysGraph",
    "System",
    "local_adsorption_key",
    "local_adsorption_keys",
    "marked_core_key",
    "rigid_substrate_bliss_key",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
