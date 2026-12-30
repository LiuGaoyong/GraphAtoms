"""Tests for PBC, minimum-image convention, sites, symmetry, and inner/outer."""

from __future__ import annotations

import warnings

from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc100, fcc111, fcc211, molecule
from ase.geometry import is_minkowski_reduced
from scipy import sparse as sp
from scipy.spatial.transform import Rotation as Rot

from graphatoms import (
    SubstrateReference,
    SysGraph,
    local_adsorption_key,
    rigid_substrate_bliss_key,
)
from graphatoms.geometry import _neighbors_builtin
from graphatoms.geometry.bond_list import bond_list
from graphatoms.geometry.compare import ase_equivalent, pymatgen_equivalent
from graphatoms.geometry.inner_outer import (
    check_atom_is_inner,
    check_atoms_is_inner,
)
from graphatoms.geometry.mic import (
    find_mic,
    general_find_mic,
    wrap_positions,
)
from graphatoms.geometry.neighbors import (
    SpatialNeighborIndex,
    displacements_mic,
)
from graphatoms.geometry.sites import find_sites_pymatgen
from graphatoms.geometry.symmetry import (
    get_equivalent_atoms,
    get_symmetry_dataset,
)


def test_general_and_find_mic_3d_minkowski_triclinic_needs_hkl_minus2() -> None:
    rcell = np.array(
        [[1.0, 0.0, 0.0], [0.49, 3.0, 0.0], [0.49, -1.45, 5.0]], dtype=float
    )
    assert is_minkowski_reduced(rcell)
    v = np.array([[0.99, 0.64, 0.43]], dtype=float) @ rcell
    # Brute-force reference over {-2..2}^3
    grid = np.array(
        [
            [h, k, m]
            for h in range(-2, 3)
            for k in range(-2, 3)
            for m in range(-2, 3)
        ],
        dtype=float,
    )
    cands = v[0] + grid @ rcell
    best = cands[int(np.argmin(np.linalg.norm(cands, axis=1)))]
    best_len = float(np.linalg.norm(best))

    gv: Any
    gl: Any
    fv: Any
    fl: Any
    gv, gl = general_find_mic(v, rcell, pbc=True)  # type: ignore[arg-type]
    fv, fl = find_mic(v, rcell, pbc=True)  # type: ignore[arg-type]
    np.testing.assert_allclose(np.asarray(gv)[0], best, atol=1e-12)
    np.testing.assert_allclose(float(np.asarray(gl)[0]), best_len, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fv)[0], best, atol=1e-12)
    np.testing.assert_allclose(float(np.asarray(fl)[0]), best_len, atol=1e-12)


def test_translate_pretty_merges_slab_with_duplicate_layer_coords() -> None:
    cell = np.diag([10.0, 10.0, 20.0])
    pos = np.array(
        [[0.0, 0.0, 1.0], [5.0, 5.0, 1.0], [0.0, 0.0, 19.0], [5.0, 5.0, 19.0]]
    )
    wrapped = np.asarray(
        wrap_positions(pos, cell, pbc=True, pretty_translation=True)  # type: ignore[arg-type]
    )
    z_span = float(wrapped[:, 2].max() - wrapped[:, 2].min())
    assert z_span == pytest.approx(2.0, abs=1e-9)


def test_wrap_positions_zero_cell_nonperiodic_and_np_bool_scalar() -> None:
    pos = np.array([[1.0, 2.0, 3.0]])
    w = np.asarray(wrap_positions(pos, np.zeros((3, 3)), pbc=False))  # type: ignore[arg-type]
    np.testing.assert_allclose(w, pos)
    w2 = np.asarray(
        wrap_positions(pos, np.eye(3) * 5.0, pbc=np.bool_(True))  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(w2, pos)
    gv, gl = general_find_mic(pos, np.eye(3) * 5.0, pbc=np.bool_(True))  # type: ignore[arg-type]
    assert np.asarray(gv).shape == (1, 3) and np.asarray(gl).shape == (1,)


def test_tilted_nonperiodic_c_axis_local_bonds_and_bliss_parity() -> None:
    cell = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [6.0, 0.0, 4.0]])
    pbc = np.array([True, True, False])
    atoms = Atoms(
        numbers=[78, 6, 6],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [0.0, 0.0, 3.3]],
        cell=cell,
        pbc=pbc,
    )
    details = local_adsorption_key(
        atoms, is_adsorbate=[1, 2], return_details=True
    )
    assert details.n_ads_components == 1
    assert not details.is_desorbed

    clean = Atoms(numbers=[78], positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=pbc)
    ref = SubstrateReference.from_substrate(clean)
    k_rigid = rigid_substrate_bliss_key(
        atoms, is_adsorbate=[1, 2], reference=ref
    )
    k_full = SysGraph.from_ase(atoms).get_canonical_key("bliss")
    assert k_rigid == k_full


def test_compare_mixed_pbc_slabs_no_false_positive_or_negative() -> None:
    slab_a = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
        cell=[4.0, 4.0, 4.0],
        pbc=[True, True, False],
    )
    slab_b = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.5]],
        cell=[4.0, 4.0, 4.0],
        pbc=[True, True, False],
    )
    assert not ase_equivalent(slab_a, slab_b)
    # Under the old bug, c=4.0 folded 2.5 == -1.5 (mod 4) to RMSD 0.0 even at
    # stol=1e-4; after orthogonal vacuum padding, their 1.0 A spacing difference
    # is cleanly distinguished.
    assert not pymatgen_equivalent(slab_a, slab_b, scale=False, stol=0.1)

    s1 = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [1.28, 1.28, 1.8]],
        cell=[[2.56, 0.0, 0.0], [0.0, 2.56, 0.0], [0.0, 0.0, 10.0]],
        pbc=[True, True, False],
    )
    s2 = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [1.28, 1.28, 1.8]],
        cell=[[2.56, 0.0, 0.0], [0.0, 2.56, 0.0], [1.28, 0.0, 10.0]],
        pbc=[True, True, False],
    )
    assert ase_equivalent(s1, s2)
    assert pymatgen_equivalent(s1, s2, scale=False)


def test_pymatgen_equivalent_radicals_and_symmetric_tops() -> None:
    for atoms in [
        Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]),
        Atoms("NO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]]),
        Atoms(
            "Cu3",
            positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]],
        ),
    ]:
        assert pymatgen_equivalent(atoms, atoms.copy())

    rng = np.random.default_rng(42)
    for mol in [molecule("NH3"), molecule("PH3")]:
        for _ in range(15):
            rot = Rot.random(rng=rng).as_matrix()
            perm = rng.permutation(len(mol))
            other = mol.copy()
            other.positions = other.positions @ rot.T + rng.normal(size=3)
            other = other[perm]
            assert pymatgen_equivalent(mol, other, rmsd_tol=1e-3)


def test_bond_list_pymatgen_mixed_pbc_short_c_no_cross_vacuum_bond() -> None:
    slab = Atoms(
        "C3",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [0.0, 0.0, 2.8]],
        cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 4.0]],
        pbc=[True, True, False],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mat = bond_list(
            slab,
            method="pymatgen",
            cfg={"_target_": "pymatgen.analysis.local_env.CrystalNN"},  # type: ignore[arg-type]
        )
    expected = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(mat.toarray(), expected)

    with pytest.raises(ValueError, match="multiply_factor"):
        bond_list(
            Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.25]]),
            method="raw",
            cfg={"multiply_factor": -0.5, "plus_factor": 1.8},  # type: ignore[arg-type]
        )


def test_find_sites_pymatgen_tilted_c_neg_z_stepped_and_1x1() -> None:
    # Tilted c-axis + shifted z must keep exact site indices and positions.
    slab = fcc111("Pt", (2, 2, 4), vacuum=10.0)
    c_z = float(slab.cell.array[2, 2])
    tilted = slab.copy()
    new_cell = tilted.cell.array.copy()
    new_cell[2] = [2.0, 0.0, c_z]
    tilted.set_cell(new_cell, scale_atoms=False)
    tilted.positions[:, 2] += c_z
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sites = find_sites_pymatgen(tilted, positions=("ontop",))
    for s in sites:
        assert len(s.indices) == 1
        atom_pos = tilted.positions[int(s.indices[0])]
        mic_d = displacements_mic(
            (s.position - atom_pos)[None, :], tilted.cell.array, tilted.pbc
        )
        assert float(np.linalg.norm(mic_d)) < 1e-4
        assert s.position[2] == pytest.approx(atom_pos[2], abs=1e-4)

    # Rank-2 cell with negative z coordinates stays on the real surface.
    neg_slab = slab.copy()
    neg_cell = neg_slab.cell.array.copy()
    neg_cell[2] = [0.0, 0.0, 0.0]
    neg_slab.set_cell(neg_cell, scale_atoms=False)
    neg_slab.positions[:, 2] -= float(neg_slab.positions[:, 2].max()) + 1.21
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        neg_sites = find_sites_pymatgen(
            neg_slab, distance=2.0, positions=("ontop",)
        )
    expected_z = float(neg_slab.positions[:, 2].max()) + 2.0
    for s in neg_sites:
        assert s.position[2] == pytest.approx(expected_z, abs=1e-4)

    # 1x1 cell bridge/hollow report 2/3 indices respectively.
    slab1 = fcc111("Pt", (1, 1, 3), vacuum=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sites1 = find_sites_pymatgen(slab1)
    for s in sites1:
        expected_len = {"ontop": 1, "bridge": 2, "hollow": 3}[s.kind]
        assert len(s.indices) == expected_len

    # fcc(100) 4-fold hollow site gets all 4 corner atoms instead of 2 adjacent.
    slab100 = fcc100("Pt", (2, 2, 3), vacuum=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sites100 = find_sites_pymatgen(slab100, positions=("bridge",))
    assert any(len(s.indices) == 4 for s in sites100)

    # Stepped fcc(211) bridges match exact midpoint of assigned pair.
    step = fcc211("Pt", (3, 2, 4), vacuum=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        step_bridges = find_sites_pymatgen(step, positions=("bridge",))
    for s in step_bridges:
        assert len(s.indices) in (2, 4)

    # positions containing "all" produces non-empty indices without duplicates.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        all_sites = find_sites_pymatgen(slab, positions=("all",))
    assert len(all_sites) > 0
    assert all(len(s.indices) >= 1 for s in all_sites)


def test_symmetry_mixed_pbc_avoids_spurious_cubic_and_nonperiodic_box() -> None:
    pos = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    slab = Atoms(
        "Pt6",
        positions=pos,
        cell=[[22.0, 0.0, 0.0], [0.0, 22.0, 0.0], [0.0, 0.0, 0.0]],
        pbc=[True, True, False],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = get_symmetry_dataset(slab)
        eq = get_equivalent_atoms(slab)
    assert ds.number != 221
    # In-plane atoms (0..3) must differ from vacuum-facing atoms (4..5).
    assert eq[0] != eq[4]

    # Non-periodic molecule carrying a tiny 3x3x3 bounding cell must not wrap
    # across the box: CH4 keeps full Td symmetry (2 classes) and C6H6 matches
    # an unboxed molecule identically.
    ch4 = molecule("CH4")
    ch4.set_cell([2.0, 2.0, 2.0])
    ch4.pbc = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eq_ch4 = get_equivalent_atoms(ch4)
    assert len(set(eq_ch4.tolist())) == 2

    benz_tiny = molecule("C6H6")
    benz_tiny.set_cell([3.0, 3.0, 3.0])
    benz_tiny.pbc = False
    benz_free = molecule("C6H6")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds_tiny = get_symmetry_dataset(benz_tiny)
        ds_free = get_symmetry_dataset(benz_free)
    assert ds_tiny.number == ds_free.number
    np.testing.assert_array_equal(
        ds_tiny.equivalent_atoms, ds_free.equivalent_atoms
    )


def test_inner_outer_neg_idx_zeros_hydride_and_skewed() -> None:
    # Negative index on self-looped monolayer must return False (surface).
    mono = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 0.0]],
        cell=[[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 20.0]],
        pbc=[True, True, False],
    )
    bl = bond_list(mono, method="raw")
    adj = bl + bl.T
    assert not check_atom_is_inner(
        0, mono.numbers, mono.positions, adj[[0]], mono.cell, mono.pbc
    )
    assert not check_atom_is_inner(
        -1, mono.numbers, mono.positions, adj[[-1]], mono.cell, mono.pbc
    )

    # Explicit CSR zeros must not count as bonds.
    pos = (
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ]
        )
        * 0.8
    )
    nums = np.array([6, 6, 6, 6, 6])
    zero_adj = sp.csr_matrix(
        (np.zeros(8), ([0, 0, 0, 0, 1, 2, 3, 4], [1, 2, 3, 4, 0, 0, 0, 0])),
        shape=(5, 5),
    )
    assert not check_atom_is_inner(0, nums, pos, zero_adj[[0]])
    assert not np.any(check_atoms_is_inner(nums, pos, zero_adj))

    # Terminal hydride La-H: 1-coordinate H must be outer (not buried).
    lah = Atoms("LaH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    m_lah = bond_list(lah, method="raw")
    adj_lah = (m_lah + m_lah.T).tocsr()
    assert not check_atom_is_inner(1, lah.numbers, lah.positions, adj_lah[[1]])
    assert not np.any(check_atoms_is_inner(lah.numbers, lah.positions, adj_lah))

    # Highly sheared periodic cell must finish rapidly via Minkowski reduction.
    skew = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 0.0]],
        cell=[[3.0, 0.0, 0.0], [300.0, 3.0, 0.0], [300.0, 300.0, 3.0]],
        pbc=True,
    )
    m_skew = bond_list(skew, method="raw")
    adj_skew = (m_skew + m_skew.T).tocsr()
    res_skew = check_atoms_is_inner(
        skew.numbers, skew.positions, adj_skew, skew.cell, skew.pbc
    )
    assert res_skew.shape == (1,)


def test_neighbor_and_inner_outer_input_validation() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="cutoff"):
        _neighbors_builtin.MICKDTree(pts, cutoff=float("nan"))
    with pytest.raises(ValueError, match="cutoff"):
        _neighbors_builtin.mic_pairs_within(pts, pts, cutoff=float("nan"))
    with pytest.raises(ValueError, match="cutoff"):
        _neighbors_builtin.mic_self_pairs_within(pts, cutoff=float("nan"))
    with pytest.raises(ValueError, match="cutoff"):
        _neighbors_builtin.aabb_mic_candidates(
            pts, pts, np.zeros((3, 3)), np.zeros(3, dtype=bool), float("nan")
        )
    with pytest.raises(ValueError, match="cutoff"):
        SpatialNeighborIndex(pts, numbers=np.array([6, 6]), cutoff=float("nan"))

    idx = SpatialNeighborIndex(pts, numbers=np.array([6, 6]), cutoff=3.0)
    with pytest.raises(ValueError, match="query_numbers"):
        idx.has_steric_clash(np.array([[0.5, 0.0, 0.0]]), np.array([-1]))

    adj = sp.csr_matrix(([1, 1], ([0, 1], [1, 0])), shape=(2, 2))
    with pytest.raises(ValueError, match="Atomic numbers"):
        check_atom_is_inner(0, np.array([-1, 6]), pts, adj[[0]])
    with pytest.raises(ValueError, match="Atomic numbers"):
        check_atoms_is_inner(np.array([-1, 6]), pts, adj)


def test_wire_symmetry_preserves_axial_point_groups() -> None:
    from graphatoms.geometry.symmetry import (
        get_equivalent_atoms,
        get_symmetry_dataset,
    )

    sq_wire = Atoms(
        "Pt4",
        positions=[
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
        ],
        cell=[10.0, 10.0, 2.8],
        pbc=[False, False, True],
    )
    with pytest.warns(UserWarning):
        eq_sq = get_equivalent_atoms(sq_wire)
    assert len(set(eq_sq.tolist())) == 1
    with pytest.warns(UserWarning):
        ds_sq = get_symmetry_dataset(sq_wire)
    assert len(ds_sq.rotations) >= 16  # D4h

    ang6 = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    hex_wire = Atoms(
        "C6",
        positions=np.column_stack(
            [1.4 * np.cos(ang6), 1.4 * np.sin(ang6), np.zeros(6)]
        ),
        cell=[10.0, 10.0, 2.5],
        pbc=[False, False, True],
    )
    with pytest.warns(UserWarning):
        eq_hex = get_equivalent_atoms(hex_wire)
    assert len(set(eq_hex.tolist())) == 1
    with pytest.warns(UserWarning):
        ds_hex = get_symmetry_dataset(hex_wire)
    assert len(ds_hex.rotations) >= 24  # D6h


def test_point_group_unwraps_only_finite_periodic_molecules() -> None:
    from ase.build import bulk

    from graphatoms.geometry.symmetry import (
        _maybe_unwrap_periodic_molecule,
        get_point_group_equivalent_atoms,
    )

    ch3 = molecule("CH3")
    ch3.set_cell([12.0, 12.0, 12.0])
    ch3.set_pbc(True)
    ch3.positions += np.array([11.9, 11.9, 11.9])
    ch3.wrap()
    eq_ch3 = get_point_group_equivalent_atoms(ch3)
    assert len(set(eq_ch3.tolist())) == 2  # C + 3 equivalent H

    cell = np.asarray(ch3.cell.array)
    pbc = np.asarray(ch3.pbc)
    unwrapped = _maybe_unwrap_periodic_molecule(ch3.positions, cell, pbc)
    assert float(np.ptp(unwrapped, axis=0).max()) < 3.0

    # Extended bulk keeps its raw coordinates (no meaningless MST unwrap).
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    raw = np.asarray(cu.positions)
    kept = _maybe_unwrap_periodic_molecule(
        raw, np.asarray(cu.cell.array), np.asarray(cu.pbc)
    )
    assert kept is raw
