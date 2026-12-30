"""Tests for site cores, symmetry orbits, subgraph edge cases, and matching."""

from __future__ import annotations

from typing import Any, Literal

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


def test_small_cell_fourfold_hollow_is_detected() -> None:
    from ase.build import fcc100

    from graphatoms.system._sites import analysis_site

    # 2x2 fcc(100): the 4-fold hollow has two edges on half-cell faces.
    slab100 = System.from_ase(
        fcc100("Pt", size=(2, 2, 3), vacuum=10.0),
        parse_atoms_is_outer_or_not=True,
    )
    sites = analysis_site(slab100, max_ncore=4)
    assert int(np.sum(sites.sum(axis=1) == 4)) >= 1


def test_wl_respect_tags_separates_tagged_atoms() -> None:
    from ase.build import fcc100

    from graphatoms.system._sites import analysis_site

    slab100 = System.from_ase(
        fcc100("Pt", size=(2, 2, 3), vacuum=10.0),
        parse_atoms_is_outer_or_not=True,
    )
    ads_tag = np.zeros(len(slab100), dtype=bool)
    ads_tag[int(np.argmax(slab100.positions[:, 2]))] = True
    tagged = slab100.model_copy(update={"is_adsorbate": ads_tag})
    s_notag = analysis_site(
        tagged, max_ncore=1, reduce_method="wl", respect_tags=False
    )
    s_tag = analysis_site(
        tagged, max_ncore=1, reduce_method="wl", respect_tags=True
    )
    assert len(s_tag) > len(s_notag)


def _site_orbit_table(
    s: System, reduce_method: Literal["wl", "bliss"]
) -> dict[str, Any]:
    cores, counts, _ = s.get_site_cores(
        max_ncore=3, reduce_method=reduce_method, return_orbits=True
    )
    return {
        str(k): [np.asarray(v).tolist(), np.asarray(counts[k]).tolist()]
        for k, v in sorted(cores.items())
    }


def test_site_orbits_and_order_match_legacy_output() -> None:
    from ase.build import add_adsorbate, molecule
    from ase.cluster import Octahedron

    pt_co = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    add_adsorbate(pt_co, molecule("CO"), 1.9, "fcc")
    s_co = System.from_ase(pt_co, parse_atoms_is_outer_or_not=True)
    assert _site_orbit_table(s_co, "bliss") == {
        "1": [[[27], [22], [1], [0], [8], [20], [4]], [1, 3, 6, 1, 1, 3, 1]],
        "2": [
            [
                [0, 1],
                [1, 7],
                [1, 8],
                [1, 4],
                [20, 24],
                [22, 23],
                [20, 22],
                [1, 3],
                [1, 2],
            ],
            [6, 3, 6, 6, 3, 3, 6, 3, 3],
        ],
        "3": [
            [
                [1, 7, 8],
                [20, 24, 26],
                [1, 3, 4],
                [0, 1, 3],
                [0, 1, 7],
                [1, 2, 4],
                [20, 22, 23],
                [1, 2, 8],
                [22, 23, 25],
            ],
            [3, 1, 3, 3, 3, 3, 3, 3, 1],
        ],
    }
    assert _site_orbit_table(s_co, "wl") == {
        "1": [[[27], [4], [0], [8], [22], [1], [20]], [1, 1, 1, 1, 3, 6, 3]],
        "2": [
            [
                [22, 23],
                [1, 4],
                [1, 2],
                [1, 7],
                [0, 1],
                [1, 8],
                [20, 22],
                [20, 24],
                [1, 3],
            ],
            [3, 6, 3, 3, 6, 6, 6, 3, 3],
        ],
        "3": [
            [
                [22, 23, 25],
                [1, 2, 4],
                [1, 7, 8],
                [1, 3, 4],
                [1, 2, 8],
                [20, 24, 26],
                [0, 1, 3],
                [20, 22, 23],
                [0, 1, 7],
            ],
            [1, 3, 3, 3, 3, 1, 3, 3, 3],
        ],
    }

    s_oct = System.from_ase(
        Octahedron("Pt", 4, 1), parse_atoms_is_outer_or_not=True
    )
    assert _site_orbit_table(s_oct, "bliss") == {
        "1": [[[9], [0]], [8, 24]],
        "2": [[[0, 9], [0, 1], [0, 4]], [48, 24, 12]],
        "3": [[[0, 1, 9], [0, 4, 9]], [24, 24]],
    }
