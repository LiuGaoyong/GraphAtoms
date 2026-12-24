"""Geometry."""

from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphatoms.geometry.adsorption import (
        SiteFrame,
        compute_site_frame,
        generate_adsorption_poses,
    )
    from graphatoms.geometry.bond_list import bond_list
    from graphatoms.geometry.compare import ase_equivalent, pymatgen_equivalent
    from graphatoms.geometry.inner_outer import (
        atom_exposure_fraction,
        check_atom_is_inner,
        check_atoms_is_inner,
    )
    from graphatoms.geometry.itlee import (
        ITLEEReference,
        ITLEEResult,
        ITLIEEResult,
        delta_from_energy_error,
        itlee_check_permutation,
        itlee_check_rows,
        itlee_equiv,
        max_safe_delta,
    )
    from graphatoms.geometry.neighbors import (
        MICKDTree,
        PeriodicImageTree,
        SpatialNeighborIndex,
        k_hop_neighbors,
    )
    from graphatoms.geometry.sasa import (
        adsorption_contact_area,
        local_sasa,
    )
    from graphatoms.geometry.sites import (
        AdsorptionSite,
        find_sites_acat,
        find_sites_pymatgen,
    )
    from graphatoms.geometry.symmetry import (
        get_equivalent_atoms,
        get_point_group_equivalent_atoms,
        get_symmetry_dataset,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AdsorptionSite": ("graphatoms.geometry.sites", "AdsorptionSite"),
    "ITLEEReference": ("graphatoms.geometry.itlee", "ITLEEReference"),
    "ITLEEResult": ("graphatoms.geometry.itlee", "ITLEEResult"),
    "ITLIEEResult": ("graphatoms.geometry.itlee", "ITLIEEResult"),
    "MICKDTree": ("graphatoms.geometry.neighbors", "MICKDTree"),
    "PeriodicImageTree": (
        "graphatoms.geometry.neighbors",
        "PeriodicImageTree",
    ),
    "SiteFrame": ("graphatoms.geometry.adsorption", "SiteFrame"),
    "SpatialNeighborIndex": (
        "graphatoms.geometry.neighbors",
        "SpatialNeighborIndex",
    ),
    "adsorption_contact_area": (
        "graphatoms.geometry.sasa",
        "adsorption_contact_area",
    ),
    "ase_equivalent": ("graphatoms.geometry.compare", "ase_equivalent"),
    "atom_exposure_fraction": (
        "graphatoms.geometry.inner_outer",
        "atom_exposure_fraction",
    ),
    "bond_list": ("graphatoms.geometry.bond_list", "bond_list"),
    "check_atom_is_inner": (
        "graphatoms.geometry.inner_outer",
        "check_atom_is_inner",
    ),
    "check_atoms_is_inner": (
        "graphatoms.geometry.inner_outer",
        "check_atoms_is_inner",
    ),
    "compute_site_frame": (
        "graphatoms.geometry.adsorption",
        "compute_site_frame",
    ),
    "delta_from_energy_error": (
        "graphatoms.geometry.itlee",
        "delta_from_energy_error",
    ),
    "find_sites_acat": ("graphatoms.geometry.sites", "find_sites_acat"),
    "find_sites_pymatgen": (
        "graphatoms.geometry.sites",
        "find_sites_pymatgen",
    ),
    "generate_adsorption_poses": (
        "graphatoms.geometry.adsorption",
        "generate_adsorption_poses",
    ),
    "get_equivalent_atoms": (
        "graphatoms.geometry.symmetry",
        "get_equivalent_atoms",
    ),
    "get_point_group_equivalent_atoms": (
        "graphatoms.geometry.symmetry",
        "get_point_group_equivalent_atoms",
    ),
    "get_symmetry_dataset": (
        "graphatoms.geometry.symmetry",
        "get_symmetry_dataset",
    ),
    "itlee_check_permutation": (
        "graphatoms.geometry.itlee",
        "itlee_check_permutation",
    ),
    "itlee_check_rows": ("graphatoms.geometry.itlee", "itlee_check_rows"),
    "itlee_equiv": ("graphatoms.geometry.itlee", "itlee_equiv"),
    "k_hop_neighbors": ("graphatoms.geometry.neighbors", "k_hop_neighbors"),
    "local_sasa": ("graphatoms.geometry.sasa", "local_sasa"),
    "max_safe_delta": ("graphatoms.geometry.itlee", "max_safe_delta"),
    "pymatgen_equivalent": (
        "graphatoms.geometry.compare",
        "pymatgen_equivalent",
    ),
}

__all__ = [
    "AdsorptionSite",
    "ITLEEReference",
    "ITLEEResult",
    "ITLIEEResult",
    "MICKDTree",
    "PeriodicImageTree",
    "SiteFrame",
    "SpatialNeighborIndex",
    "adsorption_contact_area",
    "ase_equivalent",
    "atom_exposure_fraction",
    "bond_list",
    "check_atom_is_inner",
    "check_atoms_is_inner",
    "compute_site_frame",
    "delta_from_energy_error",
    "find_sites_acat",
    "find_sites_pymatgen",
    "generate_adsorption_poses",
    "get_equivalent_atoms",
    "get_point_group_equivalent_atoms",
    "get_symmetry_dataset",
    "itlee_check_permutation",
    "itlee_check_rows",
    "itlee_equiv",
    "k_hop_neighbors",
    "local_sasa",
    "max_safe_delta",
    "pymatgen_equivalent",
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


class _GeometryModule(types.ModuleType):
    """Prevent submodule ``bond_list`` from shadowing function ``bond_list``."""

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name == "bond_list"
            and isinstance(value, types.ModuleType)
            and hasattr(value, "bond_list")
        ):
            super().__setattr__(name, value.bond_list)
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _GeometryModule
