"""Tests for site cores, symmetry orbits, subgraph edge cases, and matching."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase.build import fcc111

from graphatoms.system import Cluster, System
from graphatoms.system.bonds import count_distinct_sites, count_match_sites
from graphatoms.utils.subgraph import maybe_num_nodes, subgraph


def test_heteronuclear_wl_site_core_no_false_splitting() -> None:
    """GA-F1: equivalent (Pt, Cu) vs (Cu, Pt) bridges must not split in WL."""
    # Build a symmetric checkerboard PtCu(111) 4x4x3 slab where every surface
    # row alternates Pt and Cu.
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0)
    nums = slab.numbers.copy()
    for layer in range(3):
        layer_idx = np.arange(layer * 16, (layer + 1) * 16)
        # Checkerboard in 4x4 grid: (r + c) % 2 == 1 -> Cu.
        for k, atom_i in enumerate(layer_idx):
            r, c = divmod(k, 4)
            if (r + c) % 2 == 1:
                nums[atom_i] = 29
    slab.numbers = nums

    s1 = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    # Permute atom order randomly; WL unique site count must be identical!
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(slab))
    slab_perm = slab[perm]
    s2 = System.from_ase(
        slab_perm,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )

    c1 = s1.get_site_core(max_ncore=2, reduce_method="wl")
    c2 = s2.get_site_core(max_ncore=2, reduce_method="wl")
    assert c1.shape[0] == c2.shape[0]
    # Equivalent bridges must stay permutation-invariant and match exact BLISS
    # symmetry classes (4 distinct bridge classes on checkerboard PtCu(111):
    # Pt-Pt, Cu-Cu, and two symmetry-inequivalent Pt-Cu subsurface bridges).
    b1_wl = s1.get_site_cores(max_ncore=2, reduce_method="wl")[2]
    b2_wl = s2.get_site_cores(max_ncore=2, reduce_method="wl")[2]
    b1_bliss = s1.get_site_cores(max_ncore=2, reduce_method="bliss")[2]
    assert len(b1_wl) == len(b2_wl) == len(b1_bliss) == 4


def test_site_core_active_mask_and_return_orbits() -> None:
    """GA-F2 & GA-09: `active`, `return_orbits=True`, and `get_site_cores`."""
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    sys_obj = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    z_mid = float(np.mean(slab.positions[:, 2]))
    top_only = slab.positions[:, 2] > z_mid

    for method in ("wl", "bliss"):
        masks, counts, groups = sys_obj.get_site_core(
            max_ncore=3,
            active=top_only,
            reduce_method=method,
            return_orbits=True,
        )
        assert masks.ndim == 2
        assert len(masks) == len(counts) == len(groups)
        assert all(
            len(g) == int(c) for g, c in zip(groups, counts, strict=True)
        )
        # Every site in `top_only` must lie strictly on the top half.
        for grp in groups:
            for site in grp:
                assert all(bool(top_only[a]) for a in site)
        # 4x4 Pt(111) top surface: 16 ontop + 48 bridge + 32 hollow = 96 sites.
        assert int(counts.sum()) == 96

    cores_dict, counts_dict, groups_dict = sys_obj.get_site_cores(
        max_ncore=3,
        active=top_only,
        reduce_method="wl",
        return_orbits=True,
    )
    assert cores_dict[1].dtype == np.int32
    assert cores_dict[2].shape[1] == 2
    assert cores_dict[3].shape[1] == 3
    assert int(counts_dict[1].sum()) == 16
    assert int(counts_dict[2].sum()) == 48
    assert int(counts_dict[3].sum()) == 32
    assert len(groups_dict[1]) == len(cores_dict[1])

    # surface_only=False allows bulk atoms too.
    all_cores = sys_obj.get_site_cores(max_ncore=1, surface_only=False)
    assert len(all_cores[1]) >= len(cores_dict[1])


def test_subgraph_empty_edges_safe() -> None:
    """GA-03: empty `(2, 0)` and `(0, 2)` edge arrays must not crash."""
    empty_2xe: Any = np.empty((2, 0), dtype=np.int64)
    empty_ex2: Any = np.empty((0, 2), dtype=np.int64)
    empty_attr: Any = np.empty((0,), dtype=float)
    assert maybe_num_nodes(empty_2xe) == 0
    assert maybe_num_nodes(empty_ex2) == 0

    e1, attr1, mask1 = subgraph(
        [0, 2],
        empty_2xe,
        edge_attr=empty_attr,
        relabel_nodes=True,
        return_edge_mask=True,
    )
    assert e1.shape == (2, 0)
    assert attr1 is not None and attr1.shape == (0,)
    assert mask1 is not None and mask1.shape == (0,)

    e2, _, _ = subgraph([0, 1], empty_ex2, relabel_nodes=True)
    assert e2.shape == (0, 2)


def test_compact_int32_count_distinct_sites_and_local_matching() -> None:
    """GA-04/08/13: int32 rows, active_cols, candidate_targets, intersect."""
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    sys_obj = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    top_atom = int(np.argmax(slab.positions[:, 2]))
    pattern = Cluster.from_select(
        sys_obj,
        core=np.array([top_atom]),
        method="hop",
        max_moved_threshold=1,
        env_threshold=1,
    )

    full_rows = sys_obj.get_match_mode(pattern)
    assert isinstance(full_rows, np.ndarray)
    assert full_rows.dtype == np.int32

    # active_cols deduplication on core column.
    assert pattern.is_core is not None
    core_cols = np.flatnonzero(pattern.is_core)
    n_distinct_core = count_distinct_sites(full_rows, active_cols=core_cols)
    assert n_distinct_core == count_match_sites(
        full_rows, active_cols=core_cols
    )
    assert n_distinct_core > 0

    # must_intersect must equal exact subset of full_rows touching anchor!
    anchor = np.array([top_atom])
    local_rows = sys_obj.get_match_mode(pattern, must_intersect=anchor)
    assert isinstance(local_rows, np.ndarray)
    expected_rows = full_rows[np.any(full_rows == top_atom, axis=1)]
    np.testing.assert_array_equal(local_rows, expected_rows)

    # candidate_targets + must_intersect + only_count
    indptr, indices = sys_obj.get_neighbor_csr()
    from graphatoms.geometry import k_hop_neighbors

    cand, _ = k_hop_neighbors(anchor, 3, indptr, indices)
    cnt_local = sys_obj.get_match_mode(
        pattern,
        candidate_targets=cand,
        must_intersect=anchor,
        only_count=True,
    )
    assert cnt_local == count_match_sites(expected_rows)
