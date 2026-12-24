"""The chemical core classes for graph-theory analysis of atomistic systems."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphatoms.system.cluster import Cluster
    from graphatoms.system.gas import Gas
    from graphatoms.system.graph import SysGraph
    from graphatoms.system.local_key import (
        LocalAdsorptionMotif,
        SubstrateReconstructionReport,
        SubstrateReference,
        detect_substrate_reconstruction,
        local_adsorption_key,
        local_adsorption_keys,
        marked_core_key,
        rigid_substrate_bliss_key,
    )
    from graphatoms.system.subiso import CatalogMatcher
    from graphatoms.system.system import System

    __version__: str

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CatalogMatcher": ("graphatoms.system.subiso", "CatalogMatcher"),
    "Cluster": ("graphatoms.system.cluster", "Cluster"),
    "Gas": ("graphatoms.system.gas", "Gas"),
    "LocalAdsorptionMotif": (
        "graphatoms.system.local_key",
        "LocalAdsorptionMotif",
    ),
    "SubstrateReconstructionReport": (
        "graphatoms.system.local_key",
        "SubstrateReconstructionReport",
    ),
    "SubstrateReference": (
        "graphatoms.system.local_key",
        "SubstrateReference",
    ),
    "SysGraph": ("graphatoms.system.graph", "SysGraph"),
    "System": ("graphatoms.system.system", "System"),
    "detect_substrate_reconstruction": (
        "graphatoms.system.local_key",
        "detect_substrate_reconstruction",
    ),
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
    "CatalogMatcher",
    "Cluster",
    "Gas",
    "LocalAdsorptionMotif",
    "SubstrateReconstructionReport",
    "SubstrateReference",
    "SysGraph",
    "System",
    "__version__",
    "detect_substrate_reconstruction",
    "local_adsorption_key",
    "local_adsorption_keys",
    "marked_core_key",
    "rigid_substrate_bliss_key",
]


def __getattr__(name: str) -> Any:
    if name == "__version__":
        try:
            ver = _pkg_version("graphatoms")
        except PackageNotFoundError:
            ver = "0.0.0"
        globals()["__version__"] = ver
        return ver
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
