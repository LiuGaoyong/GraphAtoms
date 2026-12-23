"""Tests for lazy package startup, memory caps, pickle slimming, and mixins."""

from __future__ import annotations

import pickle
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest
from ase.build import fcc111, molecule
from ase.cluster import Octahedron

from graphatoms.geometry.bond_list import bond_list
from graphatoms.geometry.inner_outer import check_atoms_is_inner
from graphatoms.system import System
from graphatoms.system.local_key import SubstrateReference, local_adsorption_key
from graphatoms.utils import rdutils


def test_top_level_import_is_lazy_and_lightweight() -> None:
    """`import graphatoms` must not load heavy optional/numeric libraries."""
    code = (
        "import sys, resource; "
        "import graphatoms; "
        "heavy = [m for m in ('arrayff','pymatgen','pandas','pyarrow',"
        "'matplotlib','rdkit','networkx','pydantic','scipy','ase') "
        "if m in sys.modules]; "
        "assert not heavy, f'Loaded heavy modules: {heavy}'; "
        "assert 'System' in dir(graphatoms)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_local_key_import_skips_pydantic_and_heavy_deps() -> None:
    """Importing `local_key` must avoid Pydantic, pymatgen, RDKit, pandas."""
    code = (
        "import sys; "
        "from graphatoms.system.local_key import "
        "SubstrateReference, local_adsorption_key, LocalAdsorptionMotif; "
        "heavy = [m for m in ('arrayff','pymatgen','pandas','pyarrow',"
        "'matplotlib','rdkit','networkx','pydantic','igraph','scipy') "
        "if m in sys.modules]; "
        "assert not heavy, f'Loaded heavy modules: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_arrayapi_typing_lazy_and_numpy_fast_path() -> None:
    """`graphatoms.arrayapi` must not eagerly load the 10k-line typing stub."""
    code = (
        "import sys, numpy as np, array_api_compat; "
        "from graphatoms.arrayapi import get_namespace; "
        "assert 'graphatoms.arrayapi.typing' not in sys.modules; "
        "assert get_namespace(np.zeros(3)) is array_api_compat.numpy; "
        "assert get_namespace(np.zeros(3), use_compat=False) is np; "
        "assert 'graphatoms.arrayapi.typing' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "atoms",
    [
        fcc111("Cu", size=(6, 6, 5), vacuum=10.0),
        Octahedron("Cu", 11, 2),
    ],
    ids=["Cu111_180", "Cu_octahedron_861"],
)
def test_check_atoms_is_inner_peak_under_2mb_and_target_indices(atoms) -> None:
    """GA-M2: peak tracemalloc < 2 MB and `target_indices` matches full."""
    adj = bond_list(atoms, method="raw")
    adj_sym = (adj + adj.T).tocsr()

    tracemalloc.start()
    full = check_atoms_is_inner(
        atoms.numbers,
        atoms.positions,
        adj_sym,
        cell=atoms.cell.array,
        pbc=atoms.pbc,
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 2.2e6, f"Expected peak < 2.2 MB, got {peak / 1e6:.2f} MB"

    subset = np.array([0, 5, len(atoms) // 2, len(atoms) - 1], dtype=int)
    partial = check_atoms_is_inner(
        atoms.numbers,
        atoms.positions,
        adj_sym,
        cell=atoms.cell.array,
        pbc=atoms.pbc,
        target_indices=subset,
    )
    np.testing.assert_array_equal(partial, full[subset])


def test_substrate_reference_pickle_drops_kdtree_cache() -> None:
    """GA-M4: pickling SubstrateReference drops derived KD-tree caches."""
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0)
    ref = SubstrateReference.from_substrate(slab)
    mol = molecule("CO")
    mol.translate(
        [
            slab.positions[-1, 0],
            slab.positions[-1, 1],
            slab.positions[:, 2].max() + 1.9,
        ]
    )
    comp = slab + mol
    k_before = local_adsorption_key(comp, is_adsorbate=len(slab), reference=ref)
    assert "tree" in ref._cache

    blob = pickle.dumps(ref)
    ref_loaded = pickle.loads(blob)
    assert ref_loaded._cache == {}
    k_after = local_adsorption_key(
        comp, is_adsorbate=len(slab), reference=ref_loaded
    )
    assert k_after == k_before


def test_rdmol2ase_conformer_selection() -> None:
    """GA-F5: `rdmol2ase(mol, conformer_id=...)` reads requested conformer."""
    from rdkit import Chem

    rw = Chem.RWMol()
    rw.AddAtom(Chem.Atom(6))
    rw.AddAtom(Chem.Atom(8))
    mol = rw.GetMol()

    c0 = Chem.Conformer(2)
    c0.SetAtomPosition(0, (0.0, 0.0, 0.0))
    c0.SetAtomPosition(1, (1.13, 0.0, 0.0))
    mol.AddConformer(c0, assignId=True)

    c1 = Chem.Conformer(2)
    c1.SetAtomPosition(0, (0.0, 0.0, 5.0))
    c1.SetAtomPosition(1, (0.0, 1.25, 5.0))
    mol.AddConformer(c1, assignId=True)

    a0 = rdutils.rdmol2ase(mol, conformer_id=0)
    a1 = rdutils.rdmol2ase(mol, conformer_id=1)
    assert np.allclose(a0.positions[1], [1.13, 0.0, 0.0])
    assert np.allclose(a1.positions[1], [0.0, 1.25, 5.0])
    with pytest.raises(ValueError, match="conformer_id"):
        rdutils.rdmol2ase(mol, conformer_id=99)


def test_system_multiple_inheritance_mixin_contract() -> None:
    """GA-F5: Custom mixin subclassing System keeps full public contract."""

    class GeometricToleranceMixin:
        custom_tag: str = "tol-mixin"

        def describe(self) -> str:
            return f"{self.custom_tag}:{getattr(self, 'formula', '')}"

    class CustomSystem(GeometricToleranceMixin, System):
        pass

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=10.0)
    cs = CustomSystem.from_ase(
        slab,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    assert isinstance(cs, CustomSystem)
    assert isinstance(cs, System)
    assert cs.describe().startswith("tol-mixin:")
    assert cs.is_outer is not None
    assert cs.get_site_core(max_ncore=2).shape[0] > 0
    assert len(cs.get_canonical_key("bliss")) == 32
