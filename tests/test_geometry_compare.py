"""Tests for ASE/pymatgen geometric equivalence and spglib symmetry."""

import warnings

import numpy as np
import pytest
from ase.build import bulk, fcc111, molecule

from graphatoms.geometry import (
    ase_equivalent,
    get_equivalent_atoms,
    get_symmetry_dataset,
    pymatgen_equivalent,
)
from graphatoms.system import SysGraph

BOTH = [ase_equivalent, pymatgen_equivalent]


def _slab():
    return fcc111("Pt", (2, 2, 3), vacuum=8.0)


@pytest.mark.parametrize("fn", BOTH)
def test_periodic_translation_is_equivalent(fn) -> None:
    a = _slab()
    b = a.copy()
    b.translate([0.31, 0.17, 0.0])
    b.wrap()
    b = b[np.random.default_rng(1).permutation(len(b))]
    assert fn(a, b)


@pytest.mark.parametrize("fn", BOTH)
def test_periodic_difference_is_detected(fn) -> None:
    a = _slab()
    swapped = a.copy()
    swapped.numbers[0] = 46
    tags = a.get_tags()
    top = a.copy()
    top.numbers[int(np.flatnonzero(tags == 1)[0])] = 46
    middle = a.copy()
    middle.numbers[int(np.flatnonzero(tags == 2)[0])] = 46
    bottom = a.copy()
    bottom.numbers[int(np.flatnonzero(tags == 3)[0])] = 46
    assert not fn(a, top)  # different composition
    # Same composition: a surface Pd is not a subsurface Pd, while the two
    # surfaces of this symmetric slab are mirror images of each other.
    assert not fn(top, middle)
    assert fn(top, bottom)
    shaken = a.copy()
    shaken.positions[-1] += [0.0, 0.0, 0.8]
    assert not fn(a, shaken)


def test_pymatgen_molecule() -> None:
    m = molecule("CH3CH2OH")
    r = m.copy()
    r.rotate(37, "z")
    r.translate([1.0, 2.0, 3.0])
    r = r[np.random.default_rng(0).permutation(len(r))]
    assert pymatgen_equivalent(m, r)
    assert not pymatgen_equivalent(m, molecule("CH3OCH3"))
    with pytest.raises(ValueError, match="periodic"):
        pymatgen_equivalent(m, _slab())


def test_sysgraph_is_equivalent_methods() -> None:
    a = SysGraph.from_ase(_slab())
    b_atoms = _slab()
    b_atoms.translate([0.31, 0.17, 0.0])
    b_atoms.wrap()
    b = SysGraph.from_ase(b_atoms)
    assert a.is_equivalent(b, method="ase")
    assert a.is_equivalent(b, method="pymatgen")
    m = SysGraph.from_ase(molecule("H2O"))
    n_atoms = molecule("H2O")
    n_atoms.rotate(90, "x")
    n = SysGraph.from_ase(n_atoms)
    assert m.is_equivalent(
        n, method="pymatgen", geometry_kwargs={"rmsd_tol": 1e-3}
    )


def test_spglib_bulk_and_slab() -> None:
    cu = bulk("Cu", "fcc", a=3.6)
    assert get_symmetry_dataset(cu).number == 225
    slab = _slab()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        labels = get_equivalent_atoms(slab)
    assert any("vacuum" in str(x.message) for x in w)
    # Atoms are only equivalent within a layer; the 3-layer slab has a
    # mirror between top and bottom, so there are 2 classes.
    tags = slab.get_tags()
    for lab in np.unique(labels):
        assert len(set(tags[labels == lab].tolist())) <= 2
    assert set(np.unique(labels).tolist()) == set(range(labels.max() + 1))
    assert labels.max() + 1 == 2


def test_spglib_classes_refine_z_cn_colours() -> None:
    # Atoms that spglib maps onto each other have the same Z and CN.
    g = SysGraph.from_ase(_slab())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = get_equivalent_atoms(g)
    for lab in np.unique(labels):
        assert len(set(g.node_colors[labels == lab].tolist())) == 1
