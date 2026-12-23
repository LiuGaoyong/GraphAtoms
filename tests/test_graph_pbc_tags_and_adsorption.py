"""Tests for graph PBC handling, atom tags, distances, and adsorption."""

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.cluster import Octahedron
from ase.constraints import FixAtoms

from graphatoms.geometry import bond_list
from graphatoms.system import Cluster, SysGraph, System
from graphatoms.utils.subgraph import subgraph


def _layers(atoms: Atoms) -> np.ndarray:
    z = np.round(atoms.positions[:, 2], 3)
    return np.searchsorted(np.unique(z), z)


# --- is_outer ---------------------------------------------------------------
def test_is_outer_slab_marks_top_and_bottom_layers() -> None:
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    system = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    layer = _layers(slab)
    expected = (layer == 0) | (layer == layer.max())
    assert system.is_outer is not None
    np.testing.assert_array_equal(system.is_outer, expected)


def test_is_outer_cluster_matches_undercoordination() -> None:
    atoms = Octahedron("Pd", 6)  # 146 atoms; bulk-like atoms have CN 12
    system = System.from_ase(
        atoms, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    assert system.is_outer is not None
    np.testing.assert_array_equal(system.is_outer, system.CN < 12)


# --- per-axis pbc -----------------------------------------------------------
def test_slab_pbc_survives_to_ase() -> None:
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    assert slab.pbc.tolist() == [True, True, False]
    g = SysGraph.from_ase(slab, parse_bonds={"method": "raw"})
    assert g.to_ase().pbc.tolist() == [True, True, False]


def _unique_bonds(atoms: Atoms) -> int:
    m = bond_list(atoms).tocoo()
    return len(
        {
            tuple(sorted(p))
            for p in zip(m.row.tolist(), m.col.tolist(), strict=False)
        }
    )


def test_slab_bonds_do_not_cross_vacuum() -> None:
    # With a thin vacuum the top and bottom layers bond through z only if z is
    # (wrongly) treated as periodic; the inferred graph must not do that.
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=0.5)
    slab.pbc = [True, True, False]
    as_3d = slab.copy()
    as_3d.pbc = True
    assert _unique_bonds(as_3d) > _unique_bonds(slab)  # the trap is real
    g = SysGraph.from_ase(slab, parse_bonds={"method": "raw"})
    assert g.nbonds == _unique_bonds(slab)


# --- colour encoding --------------------------------------------------------
def test_colour_has_no_uint8_wraparound() -> None:
    # C with CN=4 must not collide with Sr with CN=0 (4 * 200 + 6 = 806, which
    # wraps to 38 in uint8, the atomic number of Sr).
    data = {
        "numbers": [6, 38],
        "positions": [[0, 0, 0], [5, 0, 0]],
        "coordination": [4, 0],
    }
    g = SysGraph.from_dict(data)
    colours = g.get_igcolor()
    assert colours.tolist() == [806, 38]


def test_bliss_key_independent_of_stored_coordination() -> None:
    plain = System.from_ase(molecule("CH4"), parse_bonds={"method": "raw"})
    sub = Cluster.select2sysgraph(plain, np.arange(plain.natoms))
    assert sub.coordination is not None
    assert sub.get_canonical_key("bliss") == plain.get_canonical_key("bliss")


# --- hash does not mutate the model ------------------------------------------
def test_hash_access_does_not_change_equality_or_dump() -> None:
    d = SysGraph.from_ase(
        molecule("C6H6"), parse_bonds={"method": "raw"}
    ).to_dict()
    a, b = SysGraph.from_dict(d), SysGraph.from_dict(d)
    before = a.to_str()
    _ = a.hash, a.hashes
    assert a == b
    assert a.to_str() == before
    assert "hashes" not in a.to_dict()


def test_hashes_from_input_are_ignored() -> None:
    d = SysGraph.from_ase(molecule("H2O"), parse_bonds={"method": "raw"})
    data = d.to_dict() | {"hashes": ["x", "y", "z"]}
    g = SysGraph.from_dict(data)
    assert g.hashes != ["x", "y", "z"]
    assert g.hash == d.hash


# --- only_count -------------------------------------------------------------
def test_only_count_with_default_target_layout() -> None:
    system = System.from_ase(Octahedron("Pd", 3, 1))  # 12 corners + centre
    corner = int(np.argmin(system.CN))
    pattern = Cluster.select(
        system, sub_idxs=np.array([corner]), movefixtag=np.array([0])
    )
    expected = int(np.sum(system.CN.min() == system.CN))
    assert system.get_match_mode(pattern, only_count=True) == expected
    assert (
        system.get_match_mode(
            pattern, only_count=True, return_match_target=False
        )
        == expected
    )


# --- subgraph layout --------------------------------------------------------
def test_subgraph_two_edges_needs_explicit_layout() -> None:
    # numpy arrays satisfy the array-API protocol at runtime only.
    pair: Any = np.array([[0, 1], [2, 3]])  # two bonds, shape (2, 2)
    with pytest.raises(ValueError, match="ambiguous"):
        subgraph(np.array([0, 1, 2, 3]).tolist(), pair)
    out, _, mask = subgraph(
        [0, 1],
        pair,
        relabel_nodes=True,
        return_edge_mask=True,
        edge_layout="Ex2",
    )
    assert np.asarray(out).tolist() == [[0, 1]]
    assert np.asarray(mask).tolist() == [True, False]


def test_cluster_select_keeps_cell_and_two_bonds() -> None:
    # 3 atoms (natoms == len(cell)) and 2 bonds (pair has shape (2, 2)).
    water = molecule("H2O", vacuum=5.0)
    water.pbc = True
    system = System.from_ase(water, parse_bonds={"method": "raw"})
    assert system.nbonds == 2
    sub = Cluster.select2sysgraph(system, np.array([0, 1]))
    assert sub.cell is not None and sub.cell.shape == (3, 3)
    np.testing.assert_array_equal(sub.cell, system.cell)
    assert sub.nbonds == 1


# --- bond length MIC --------------------------------------------------------
def test_bond_distance_uses_true_minimum_image_in_skewed_cell() -> None:
    # 120-degree in-plane cell (fcc(111) 1x1). For this bond vector, rounding
    # the fractional coordinates gives 2.173 A, but the true minimum image is
    # 1.255 A.
    a = 2.55
    cell = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]]
    p0 = np.array([0.0, 0.0, 10.0])
    p1 = p0 + np.array([-1.9329, 1.1394, 0.0])
    data = {
        "numbers": [78, 78],
        "positions": [p0, p1],
        "cell": cell,
        "pbc": [True, True, False],
        "pair": [[0, 1]],
    }
    g = SysGraph.from_dict(data)
    d = g.get_bond_distance_from_positions()
    assert d[0] == pytest.approx(1.255, abs=2e-3)


# --- igraph round trip ------------------------------------------------------
def test_igraph_roundtrip_keeps_atom_tags() -> None:
    atoms = molecule("CH4")
    atoms.set_constraint(FixAtoms(indices=[0]))
    g = SysGraph.from_ase(atoms, parse_bonds={"method": "raw"})
    assert g.is_fix is not None
    back = SysGraph.from_igraph(g.to_igraph())
    assert back.is_fix is not None
    np.testing.assert_array_equal(back.is_fix, g.is_fix)
    assert back.to_ase().constraints


# --- update_adsorption ------------------------------------------------------
def _slab_and_co():
    from ase.build import fcc111

    slab = System.from_ase(fcc111("Pt", (4, 4, 4), vacuum=10.0))
    top = int(np.argmax(slab.positions[:, 2]))
    co = molecule("CO")
    co.translate(slab.positions[top] + [0.0, 0.0, 1.9])
    return slab, co, top


def test_update_adsorption_bonds_the_adsorbate() -> None:
    slab, co, top = _slab_and_co()
    new = slab.update_adsorption(co)
    n = slab.natoms
    assert new.natoms == n + 2
    np.testing.assert_allclose(new.positions[:n], slab.positions)
    bonds = {tuple(sorted(p)) for p in new.P.tolist()}
    c = n + co.get_chemical_symbols().index("C")
    assert (n, n + 1) in bonds  # C-O
    assert (top, c) in bonds  # Pt-C
    # Every old slab bond is kept.
    assert {tuple(sorted(p)) for p in slab.P.tolist()} <= bonds


def test_update_adsorption_recomputes_distance() -> None:
    slab, co, _ = _slab_and_co()
    slab = slab.model_copy(
        update={"distance": slab.get_bond_distance_from_positions()}
    )
    new = slab.update_adsorption(co)
    assert new.distance is not None
    np.testing.assert_allclose(
        new.distance, new.get_bond_distance_from_positions()
    )


def test_update_adsorption_keeps_fixed_coordination() -> None:
    slab, co, top = _slab_and_co()
    sub = np.array(sorted({top, *slab.get_neighbors(np.array([top])).tolist()}))
    cluster = Cluster.select(
        slab, sub_idxs=sub, movefixtag=np.where(sub == top, 0, -1)
    )
    new = cluster.update_adsorption(co)
    assert cluster.is_fix is not None
    fixed = np.flatnonzero(cluster.is_fix)
    # Fixed atoms keep the coordination of the full system.
    np.testing.assert_array_equal(new.CN[fixed], cluster.CN[fixed])
    assert new.natoms == cluster.natoms + 2
