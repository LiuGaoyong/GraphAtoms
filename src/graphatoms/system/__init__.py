"""The module for the definition of System, Cluster and Gas.

They are the main classes for the `graphatoms` package.
    Gas         : for the gas molecule.
    System      : for the whole system.
    Cluster     : for the part of the system.
They are all inherited from the `SysGraph` class, which is
the base class based on Graph Theory.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphatoms.system.atoms import Box, Energetics, Matter, Structure
    from graphatoms.system.bonds import BondGraph
    from graphatoms.system.cluster import Cluster
    from graphatoms.system.gas import Gas
    from graphatoms.system.graph import SysGraph
    from graphatoms.system.itlee_match import match_local_itlee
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

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BondGraph": ("graphatoms.system.bonds", "BondGraph"),
    "Box": ("graphatoms.system.atoms", "Box"),
    "CatalogMatcher": ("graphatoms.system.subiso", "CatalogMatcher"),
    "Cluster": ("graphatoms.system.cluster", "Cluster"),
    "Energetics": ("graphatoms.system.atoms", "Energetics"),
    "Gas": ("graphatoms.system.gas", "Gas"),
    "LocalAdsorptionMotif": (
        "graphatoms.system.local_key",
        "LocalAdsorptionMotif",
    ),
    "Matter": ("graphatoms.system.atoms", "Matter"),
    "Structure": ("graphatoms.system.atoms", "Structure"),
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
    "match_local_itlee": ("graphatoms.system.itlee_match", "match_local_itlee"),
    "rigid_substrate_bliss_key": (
        "graphatoms.system.local_key",
        "rigid_substrate_bliss_key",
    ),
}

__all__ = [
    "BondGraph",
    "Box",
    "CatalogMatcher",
    "Cluster",
    "Energetics",
    "Gas",
    "LocalAdsorptionMotif",
    "Matter",
    "Structure",
    "SubstrateReconstructionReport",
    "SubstrateReference",
    "SysGraph",
    "System",
    "detect_substrate_reconstruction",
    "local_adsorption_key",
    "local_adsorption_keys",
    "marked_core_key",
    "match_local_itlee",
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
