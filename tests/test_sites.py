"""Tests for pymatgen/acat adsorption site enumeration."""

import importlib.util
from collections import Counter

import numpy as np
import pytest
from ase.build import fcc111

from graphatoms.geometry.sites import (
    AdsorptionSite,
    find_sites_acat,
    find_sites_pymatgen,
)
from graphatoms.system import SysGraph

SIZE = {"ontop": 1, "bridge": 2, "hollow": 3, "fcc": 3, "hcp": 3}


def _slab():
    return fcc111("Pt", (4, 4, 4), vacuum=8.0)


def _check_indices(sites: list[AdsorptionSite], atoms) -> None:
    top = set(np.flatnonzero(atoms.get_tags() == 1).tolist())
    for s in sites:
        assert len(s.indices) == SIZE[s.kind], s
        assert set(s.indices.tolist()) <= top, s


def test_pymatgen_sites_pt111() -> None:
    atoms = _slab()
    sites = find_sites_pymatgen(atoms)
    counts = Counter(s.kind for s in sites)
    assert counts == {"ontop": 16, "bridge": 48, "hollow": 32}
    _check_indices(sites, atoms)
    reduced = find_sites_pymatgen(atoms, symm_reduce=0.01)
    assert Counter(s.kind for s in reduced) == {
        "ontop": 1,
        "bridge": 1,
        "hollow": 2,
    }
    # The same call works on a SysGraph.
    assert len(find_sites_pymatgen(SysGraph.from_ase(atoms))) == len(sites)


def test_acat_sites_pt111_match_pymatgen() -> None:
    pytest.importorskip("acat")
    atoms = _slab()
    acat_sites = find_sites_acat(atoms, surface="fcc111")
    acat_counts = Counter(s.kind for s in acat_sites)
    assert acat_counts == {"ontop": 16, "bridge": 48, "fcc": 16, "hcp": 16}
    _check_indices(acat_sites, atoms)
    pmg = find_sites_pymatgen(atoms)

    def keyed(sites, kinds):
        return {tuple(s.indices.tolist()) for s in sites if s.kind in kinds}

    # Both backends find the same atom sets for every site type.
    assert keyed(acat_sites, {"ontop"}) == keyed(pmg, {"ontop"})
    assert keyed(acat_sites, {"bridge"}) == keyed(pmg, {"bridge"})
    assert keyed(acat_sites, {"fcc", "hcp"}) == keyed(pmg, {"hollow"})


def test_acat_patch_is_scoped() -> None:
    pytest.importorskip("acat")
    find_sites_acat(_slab(), surface="fcc111")
    assert "in1d" not in np.__dict__


def test_acat_argument_errors() -> None:
    pytest.importorskip("acat")
    with pytest.raises(ValueError, match="surface"):
        find_sites_acat(_slab())
    if importlib.util.find_spec("asap3") is None:
        with pytest.raises(ImportError, match="asap3"):
            find_sites_acat(_slab(), kind="cluster")
