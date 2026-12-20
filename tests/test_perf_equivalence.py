"""Equivalence tests for the performance rewrites.

Each fast path is compared against a reference implementation that is
either the unchanged public per-item function or a verbatim copy of the
former code, so the results must agree bit for bit.
"""

import hashlib

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc111, molecule
from ase.cell import Cell
from ase.cluster import Octahedron
from ase.data import covalent_radii as COV_R
from scipy import sparse as sp

from graphatoms.geometry import (
    bond_list,
    check_atom_is_inner,
    check_atoms_is_inner,
)
from graphatoms.system import System
from graphatoms.system.bonds import canonical_key


# --- inputs ------------------------------------------------------------------
def _pt_slab() -> Atoms:
    return fcc111("Pt", size=(3, 3, 4), vacuum=10.0)


def _pd_cluster() -> Atoms:
    return Octahedron("Pd", 6)


def _pt_slab_co() -> Atoms:
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    add_adsorbate(slab, molecule("CO"), 1.9, "ontop")
    return slab


def _ptcu_slab_h2o() -> Atoms:
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=8.0)
    slab.numbers[::3] = 29
    add_adsorbate(slab, molecule("H2O"), 2.0, "bridge")
    return slab


def _cu_bulk() -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6).repeat((4, 4, 4))
    atoms.rattle(0.05, seed=1)
    return atoms


def _benzene() -> Atoms:
    return molecule("C6H6")


SYSTEMS = {
    "pt_slab": _pt_slab,
    "pd_cluster": _pd_cluster,
    "pt_slab_co": _pt_slab_co,
    "ptcu_slab_h2o": _ptcu_slab_h2o,
    "cu_bulk": _cu_bulk,
    "benzene": _benzene,
}


# --- is_outer: batch vs per-atom ---------------------------------------------
@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_check_atoms_is_inner_matches_per_atom(name: str) -> None:
    atoms = SYSTEMS[name]()
    m = bond_list(atoms)
    sym = sp.csr_matrix(m + m.T)
    cell = Cell.new(atoms.cell.array) if atoms.cell.rank else None
    expected = np.array(
        [
            check_atom_is_inner(
                index=i,
                numbers=atoms.numbers,
                geometry=atoms.positions,
                adjacency_array=sym[[i]],
                cell=cell,
            )
            for i in range(len(atoms))
        ]
    )
    got = check_atoms_is_inner(atoms.numbers, atoms.positions, sym, cell)
    assert got.dtype == bool and got.shape == (len(atoms),)
    np.testing.assert_array_equal(got, expected)


def test_check_atoms_is_inner_does_not_modify_input() -> None:
    atoms = _pt_slab_co()
    m = bond_list(atoms)
    sym = sp.csr_matrix(m + m.T)
    before = (sym.indptr.copy(), sym.indices.copy(), sym.data.copy())
    check_atoms_is_inner(atoms.numbers, atoms.positions, sym, atoms.cell)
    for a, b in zip(before, (sym.indptr, sym.indices, sym.data), strict=True):
        np.testing.assert_array_equal(a, b)


def test_check_atoms_is_inner_rejects_bad_shapes() -> None:
    atoms = _benzene()
    m = bond_list(atoms)
    with pytest.raises(ValueError, match="adjacency_csr_symmetric"):
        check_atoms_is_inner(atoms.numbers, atoms.positions, m[:3])
    with pytest.raises(ValueError, match="geometry"):
        check_atoms_is_inner(atoms.numbers, atoms.positions[:3], m)


def test_check_atoms_is_inner_isolated_atoms_are_outer() -> None:
    atoms = Atoms("Pt2", positions=[[0, 0, 0], [10, 0, 0]])
    m = sp.csr_matrix((2, 2), dtype=int)
    np.testing.assert_array_equal(
        check_atoms_is_inner(atoms.numbers, atoms.positions, m),
        [False, False],
    )


# --- bond_list cutoff --------------------------------------------------------
def _brute_force_pairs(
    atoms: Atoms, multiply_factor: float, plus_factor: float
) -> set[tuple[int, int]]:
    """All bonded pairs (i < j) with an explicit, generous search radius."""
    from ase.neighborlist import neighbor_list

    rmax = 2 * COV_R[atoms.numbers].max() * multiply_factor + plus_factor
    i, j, d = neighbor_list("ijd", atoms, float(rmax) + 3.0)
    deq = COV_R[atoms.numbers[i]] + COV_R[atoms.numbers[j]]
    ok = (d > 1e-3) & (d < deq * multiply_factor + plus_factor)
    return {
        (int(a), int(b)) for a, b in zip(i[ok], j[ok], strict=True) if a < b
    }


@pytest.mark.parametrize(
    ("multiply_factor", "plus_factor"),
    [(1.0, 0.3), (2.5, 0.3), (3.0, 0.0), (1.2, 4.0)],
)
def test_bond_list_cutoff_does_not_miss_bonds(
    multiply_factor: float, plus_factor: float
) -> None:
    atoms = molecule("CH3CH2OH")
    atoms.center(vacuum=5.0)
    cfg = {"multiply_factor": multiply_factor, "plus_factor": plus_factor}
    m = sp.coo_matrix(bond_list(atoms, cfg=cfg))  # type: ignore[arg-type]
    got = {(int(a), int(b)) for a, b in zip(m.row, m.col, strict=True)}
    expected = _brute_force_pairs(atoms, multiply_factor, plus_factor)
    assert got == expected


@pytest.mark.parametrize("multiply_factor", [2.5, 3.0])
def test_bond_list_large_multiply_factor_keeps_long_bonds(
    multiply_factor: float,
) -> None:
    # Cs: r = 2.44 A, so deq = 2 * 2.44 * f + 0.3 is 12.5 A at f = 2.5. The
    # former fixed search radius `2 * r + 5 = 9.88 A` silently dropped every
    # pair between 9.88 A and deq.
    r = float(COV_R[55])
    deq = 2 * r * multiply_factor + 0.3
    old_cutoff = 2 * r + 5
    assert deq > old_cutoff + 1.0
    cfg = {"multiply_factor": multiply_factor}
    for dist, bonded in [
        ((old_cutoff + deq) / 2, True),
        (deq - 1e-3, True),
        (deq + 1e-3, False),
    ]:
        atoms = Atoms("Cs2", positions=[[0, 0, 0], [dist, 0, 0]])
        m = bond_list(atoms, cfg=cfg)  # type: ignore[arg-type]
        assert (m.nnz == 1) is bonded, dist
    # A crowded box: compare with a brute-force neighbour search.
    rng = np.random.default_rng(0)
    atoms = Atoms("Cs10", positions=rng.uniform(0, 14, size=(10, 3)))
    m = sp.coo_matrix(bond_list(atoms, cfg=cfg))  # type: ignore[arg-type]
    got = {(int(a), int(b)) for a, b in zip(m.row, m.col, strict=True)}
    assert got == _brute_force_pairs(atoms, multiply_factor, 0.3)


# --- canonical_key: sparse bitmap vs dense reference -------------------------
def _canonical_key_dense(g, colors) -> str:
    """Former implementation with the dense n(n-1)/2 bitmap."""
    perm = np.asarray(g.canonical_permutation(color=colors))
    gc = g.permute_vertices(perm.tolist())
    n = gc.vcount()
    nbits = n * (n - 1) // 2
    bits = np.zeros(nbits, dtype=np.uint8)
    edges = np.asarray(gc.get_edgelist(), dtype=np.int64)
    if edges.size:
        i = edges[:, 0]
        j = edges[:, 1]
        lo = np.minimum(i, j)
        hi = np.maximum(i, j)
        idx = lo * n - lo * (lo + 1) // 2 + (hi - lo - 1)
        bits[idx] = 1
    packed = np.packbits(bits, bitorder="little").tobytes()
    cnew = np.asarray(colors[perm], dtype=int)
    payload = packed + cnew.tobytes()
    return hashlib.blake2b(
        payload, digest_size=16, person=b"GraphAtoms"
    ).hexdigest()


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_canonical_key_matches_dense_reference(name: str) -> None:
    s = System.from_ase(SYSTEMS[name]())
    g = s.get_igraph()
    colors = s.get_igcolor(return_str=False)
    assert canonical_key(g.copy(), colors) == _canonical_key_dense(
        g.copy(), colors
    )


@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 9, 64, 2049])
def test_canonical_key_edge_sizes(n: int) -> None:
    from igraph import Graph as IGraph

    # A path graph plus a long chord so set bits fall in the first, middle
    # and last bytes; sizes straddle the byte and block boundaries.
    edges = [(k, k + 1) for k in range(n - 1)]
    if n > 3:
        edges.append((0, n - 1))
    g = IGraph(n=n, edges=edges)
    colors = np.arange(n) % 3
    assert canonical_key(g.copy(), colors) == _canonical_key_dense(
        g.copy(), colors
    )
    empty = IGraph(n=n)
    assert canonical_key(empty.copy(), colors) == _canonical_key_dense(
        empty.copy(), colors
    )


# --- WL hashes: CSR neighbours vs former per-atom scan -----------------------
def _wl_step_reference(s: System, labels: np.ndarray) -> np.ndarray:
    """Former topology-only step: full edge scan per atom + np.sort."""
    igcolor = np.asarray(labels, dtype=str)
    out = []
    for i, label in enumerate(igcolor):
        idx1 = s.source[s.target == i]
        idx2 = s.target[s.source == i]
        nbr = np.unique(np.append(idx1, idx2))
        text = label + "".join(np.sort(igcolor[nbr]))
        out.append(
            hashlib.blake2b(
                text.encode("utf-8"), digest_size=16, person=b"GraphAtoms"
            ).hexdigest()
        )
    return np.asarray(out)


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_wl_hashes_match_reference(name: str) -> None:
    s = System.from_ase(SYSTEMS[name]())
    labels = np.asarray(s.get_igcolor(return_str=True))
    for _ in range(3):
        labels = _wl_step_reference(s, labels)
    assert list(s.hashes) == [str(i) for i in labels]


# --- site_core masks: fancy-index vs former np.isin --------------------------
def _site_rows_reference(s: System) -> np.ndarray:
    active = np.asarray(s.is_outer)
    arange = np.arange(len(s))
    rows = [np.isin(arange, [i]) for i in arange if active[i]]
    rows += [np.isin(arange, [i, j]) for i, j in s.P if active[i] and active[j]]
    return np.asarray(rows)


@pytest.mark.parametrize("name", ["pt_slab", "pt_slab_co", "ptcu_slab_h2o"])
def test_site_core_matches_reference(name: str) -> None:
    from graphatoms.system.system import analysis_site
    from graphatoms.utils.bytestool import hash_string

    s = System.from_ase(SYSTEMS[name](), parse_atoms_is_outer_or_not=True)
    rows = _site_rows_reference(s)
    cycles = s.get_chordless_cycles(
        batch_nbr_order=0, max_ncore=3, batch=np.asarray(s.is_outer)
    )
    rows = np.vstack([rows, cycles])
    keys = [
        hash_string(
            "-".join(sorted(s.hashes[i] for i in range(len(s)) if r[i]))
        )
        for r in rows
    ]
    _, idx = np.unique(keys, return_index=True)
    np.testing.assert_array_equal(analysis_site(s, max_ncore=3), rows[idx])
    np.testing.assert_array_equal(s.get_site_core(), rows[idx])


@pytest.mark.parametrize("name", ["pt_slab_co", "cu_bulk", "ptcu_slab_h2o"])
def test_bond_list_raw_matches_bruteforce(name: str) -> None:
    atoms = SYSTEMS[name]()
    m = sp.coo_matrix(bond_list(atoms))
    got = {(int(a), int(b)) for a, b in zip(m.row, m.col, strict=True) if a < b}
    assert got == _brute_force_pairs(atoms, 1.0, 0.3)


@pytest.mark.parametrize("name", ["pt_slab_co", "cu_bulk"])
def test_check_atoms_is_inner_parallel_matches_serial(name: str) -> None:
    atoms = SYSTEMS[name]()
    m = bond_list(atoms)
    sym = sp.csr_matrix(m + m.T)
    cell = Cell.new(atoms.cell.array) if atoms.cell.rank else None
    serial = check_atoms_is_inner(
        atoms.numbers, atoms.positions, sym, cell, pbc=atoms.pbc
    )
    parallel = check_atoms_is_inner(
        atoms.numbers, atoms.positions, sym, cell, pbc=atoms.pbc, workers=2
    )
    np.testing.assert_array_equal(parallel, serial)
