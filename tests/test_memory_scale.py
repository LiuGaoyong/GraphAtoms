"""Regression tests for Phase 5-7 audit fixes, large-scale matching & memory."""

from __future__ import annotations

import gc
import pickle
import tracemalloc
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc111, molecule
from scipy import sparse as sp

from graphatoms import Cluster, SysGraph, System
from graphatoms.geometry.bond_list import bond_list
from graphatoms.geometry.inner_outer import check_atoms_is_inner
from graphatoms.geometry.itlee import ITLEEReference, itlee_check_rows
from graphatoms.geometry.neighbors import MICKDTree, mic_pairs_within
from graphatoms.parallel import match_many, select_clusters_many
from graphatoms.system.bonds import (
    count_match_sites,
    deduplicate_match_sites,
    match_rows_to_sparse,
)
from graphatoms.system.subiso import (
    SubgraphMatcher,
    available_backends,
    subgraph_isomorphisms,
)


# --- Phase 5 audit fixes ----------------------------------------------------


def test_pickle_preserves_pydantic_v2_slots() -> None:
    """Unpickled models must support model_copy() and exclude_unset=True."""
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0)
    sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    cold = pickle.dumps(sys_)
    _ = sys_.hash, sys_.hashes, sys_.get_igraph(), sys_.CN_MATRIX
    warm = pickle.dumps(sys_)
    assert len(warm) <= len(cold) * 1.02

    loaded = pickle.loads(warm)
    assert loaded.model_fields_set == sys_.model_fields_set
    assert loaded.to_dict(exclude_unset=True).keys() == (
        sys_.to_dict(exclude_unset=True).keys()
    )
    copied = loaded.model_copy()
    assert copied == sys_
    deep_copied = loaded.model_copy(deep=True)
    assert deep_copied == sys_


def test_exclude_bond_attributes_spelling_and_legacy_alias() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0)
    sys_ = SysGraph.from_ase(slab)
    d_new = sys_.to_dict(exclude_bond_attributes=True)
    d_old = sys_.to_dict(exclude_bond_attibutes=True)
    assert "pair" not in d_new
    assert d_new.keys() == d_old.keys()

    a_new = sys_.to_ase(exclude_bond_attributes=True)
    a_old = sys_.to_ase(exclude_bond_attibutes=True)
    assert "pair" not in a_new.info
    assert a_new.info.keys() == a_old.info.keys()


def test_bond_list_rank_deficient_periodic_cell_raises_value_error() -> None:
    atoms = Atoms(
        "Pt2",
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        cell=[[5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=[True, True, False],
    )
    with pytest.raises(ValueError, match="linearly dependent"):
        bond_list(atoms, method="raw")


def test_write_yaml_custom_indent(tmp_path: Path) -> None:
    mol = SysGraph.from_ase(molecule("H2O"))
    p = tmp_path / "mol.yaml"
    mol.write_yaml(p, indent=4)
    loaded = SysGraph.read_yaml(p)
    assert loaded == mol


# --- Phase 6.6: large-scale get_match_mode, sparse, unique_sites, pruning ---


def test_match_rows_to_sparse_and_unique_sites() -> None:
    slab = fcc111("Pd", size=(4, 4, 4), vacuum=10.0)
    sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    pat = Cluster.select(
        sys_, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    compact = sys_.get_match_mode(pat)
    assert isinstance(compact, np.ndarray)
    assert not np.any(compact < 0)

    # Sparse target layout stores pattern_idx + 1 without any -1 entries.
    sparse = sys_.get_match_mode(pat, return_match_target="sparse")
    assert isinstance(sparse, sp.csr_array)
    assert sparse.shape == (len(compact), sys_.natoms)
    assert sparse.nnz == len(compact) * pat.natoms
    assert int(sparse.data.min()) == 1
    assert int(sparse.data.max()) == pat.natoms
    # Reconstruct dense target layout from sparse and verify exact match.
    with pytest.warns(DeprecationWarning):
        dense = sys_.get_match_mode(pat, return_match_target=True)
    assert isinstance(dense, np.ndarray)
    reconstructed = sparse.toarray() - 1
    np.testing.assert_array_equal(reconstructed, dense)

    # unique_sites deduplicates symmetric permutations.
    uniq = sys_.get_match_mode(pat, unique_sites=True)
    assert isinstance(uniq, np.ndarray)
    assert len(uniq) == count_match_sites(compact)
    assert len(uniq) < len(compact)
    np.testing.assert_array_equal(uniq, deduplicate_match_sites(compact))

    # Sparse + unique_sites + target_subset + use_itlee all compose cleanly.
    subset = np.arange(16)
    sub_sparse = sys_.get_match_mode(
        pat,
        target_subset=subset,
        unique_sites=True,
        return_match_target="sparse",
        use_itlee=True,
        tolerance=0.2,
    )
    sub_compact = sys_.get_match_mode(
        pat,
        target_subset=subset,
        unique_sites=True,
        use_itlee=True,
        tolerance=0.2,
    )
    assert isinstance(sub_sparse, sp.csr_array)
    assert isinstance(sub_compact, np.ndarray)
    np.testing.assert_array_equal(
        sub_sparse.toarray(),
        match_rows_to_sparse(sub_compact, sys_.natoms).toarray(),
    )


def test_subgraph_pruning_matches_unpruned_on_slab_with_adsorbate() -> None:
    """Colour+degree and rarest-colour BFS pruning must be 100% exact."""
    slab = fcc111("Pt", size=(6, 6, 4), vacuum=10.0)
    add_adsorbate(slab, molecule("CO"), 1.9, "ontop")
    sys_ = System.from_ase(slab, parse_bonds={"method": "raw"})
    c_idx = int(np.flatnonzero(sys_.numbers == 6)[0])
    sub = sys_._get_neighbor_igraph([c_idx], hop=2)
    pat = Cluster.select(
        sys_, sub_idxs=sub, movefixtag=np.zeros(len(sub), dtype=int)
    )
    ref = sys_.get_match_mode(pat, backend="igraph", algorithm="lad")
    vf2 = sys_.get_match_mode(pat, backend="igraph", algorithm="vf2")
    rdk = sys_.get_match_mode(pat, backend="rdkit", algorithm="vf2")
    assert isinstance(ref, np.ndarray) and len(ref) == 6
    np.testing.assert_array_equal(vf2, ref)
    np.testing.assert_array_equal(rdk, ref)


@pytest.mark.parametrize("backend", available_backends())
def test_subgraph_matcher_matches_subgraph_isomorphisms(backend: str) -> None:
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=8.0)
    sys_ = System.from_ase(slab, parse_bonds={"method": "raw"})
    pat = Cluster.select(
        sys_, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    for induced in (True, False):
        ref = subgraph_isomorphisms(
            sys_.P,
            sys_.node_colors,
            pat.P,
            pat.node_colors,
            backend=backend,  # type: ignore[arg-type]
            induced=induced,
        )
        matcher = SubgraphMatcher(
            sys_.P,
            sys_.node_colors,
            backend=backend,  # type: ignore[arg-type]
            induced=induced,
        )
        got = matcher.match(pat.P, pat.node_colors)
        np.testing.assert_array_equal(got, ref)


# --- Phase 7.1 & 7.2: MICKDTree reuse & broadcast workers -------------------


def test_mic_kdtree_matches_mic_pairs_within_and_cluster_select() -> None:
    slab = fcc111("Pt", size=(6, 6, 4), vacuum=8.0)
    sys_ = System.from_ase(slab, parse_bonds={"method": "raw"})
    tree = MICKDTree(
        sys_.positions, sys_.ase_cell.array, sys_.ase_pbc, cutoff=8.0
    )
    q = sys_.positions[[0, 5, 17]]
    i1, j1, d1 = mic_pairs_within(
        q, sys_.positions, sys_.ase_cell.array, sys_.ase_pbc, cutoff=6.0
    )
    i2, j2, d2 = tree.query_points(q, cutoff=6.0)
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_array_equal(j1, j2)
    np.testing.assert_allclose(d1, d2, atol=1e-12)

    with pytest.raises(ValueError, match="exceeds"):
        tree.query_points(q, cutoff=9.0)

    c_direct = Cluster.from_select(
        sys_,
        np.array([0, 1]),
        method="distance",
        max_moved_threshold=4.0,
        env_threshold=6.0,
    )
    c_tree = Cluster.from_select(
        sys_,
        np.array([0, 1]),
        method="distance",
        max_moved_threshold=4.0,
        env_threshold=6.0,
        spatial_index=tree,
    )
    assert c_tree == c_direct


def test_select_clusters_many_process_broadcast_and_match_many_rdkit() -> None:
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=8.0)
    sys_ = System.from_ase(slab, parse_bonds={"method": "raw"})
    cores = [np.array([0]), np.array([3]), np.array([7])]
    serial = select_clusters_many(
        sys_,
        cores,
        method="distance",
        max_moved_threshold=3.0,
        env_threshold=5.0,
        workers=1,
    )
    proc = select_clusters_many(
        sys_,
        cores,
        method="distance",
        max_moved_threshold=3.0,
        env_threshold=5.0,
        workers=2,
        backend="process",
    )
    assert proc == serial

    pat = Cluster.select(
        sys_, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    counts = match_many(
        sys_, [pat, pat], workers=2, backend="rdkit", only_count=True
    )
    assert counts == [sys_.get_match_mode(pat, only_count=True)] * 2
    sparse_list = match_many(
        sys_,
        [pat, pat],
        workers=2,
        backend="rdkit",
        return_match_target="sparse",
        unique_sites=True,
    )
    assert all(isinstance(s, sp.csr_array) for s in sparse_list)


# --- Phase 6 memory ceiling regression gates --------------------------------


def test_memory_ceilings_on_10k_slab_and_itlee_rows() -> None:
    """Enforce bounded peak memory for large systems and ITLEE row checks."""
    slab10k = fcc111("Pt", size=(25, 25, 16), vacuum=10.0)
    sys10k = System.from_ase(slab10k, parse_bonds={"method": "raw"})

    # 1. check_atoms_is_inner must stay O(1) in N (was ~115 MB at 10k).
    p_arr = sys10k.P
    rows_s = np.concatenate([p_arr[:, 0], p_arr[:, 1]])
    cols_s = np.concatenate([p_arr[:, 1], p_arr[:, 0]])
    sym = sp.csr_array(
        (np.ones(len(rows_s), dtype=bool), (rows_s, cols_s)),
        shape=(sys10k.natoms, sys10k.natoms),
    )
    sym.sum_duplicates()
    sym.sort_indices()
    gc.collect()
    tracemalloc.start()
    _ = check_atoms_is_inner(
        sys10k.numbers, sys10k.positions, sym, sys10k.ase_cell, sys10k.ase_pbc
    )
    _, peak_inner = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_inner < 20 * 1024 * 1024, (
        f"check_atoms_is_inner(10k) peaked at {peak_inner / 1048576:.1f} MB"
    )

    # 2. __IGRAPH chunked streaming (was 8.8 MB at 10k / 44.6 MB at 50k).
    _ = sys10k.get_igraph()  # ensure igraph is already imported
    sys_ig = sys10k.model_copy()
    gc.collect()
    tracemalloc.start()
    _ = sys_ig.get_igraph()
    _, peak_ig = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_ig < 3 * 1024 * 1024, (
        f"__IGRAPH(10k) peaked at {peak_ig / 1048576:.1f} MB"
    )

    # 3. __NEIGHBOR_CSR compact int32 resident size (was 4.75 MB at 10k).
    sys_csr = sys10k.model_copy()
    gc.collect()
    tracemalloc.start()
    _ = cast(Any, sys_csr)._BondGraph__NEIGHBOR_CSR
    cur_csr, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert cur_csr < 1.5 * 1024 * 1024, (
        f"__NEIGHBOR_CSR(10k) resident={cur_csr / 1048576:.2f} MB"
    )

    # 4. get_distance_signature integer-ranked path (was 23.9 MB at 10k).
    dists = sys10k.get_bond_distance_from_positions()
    sys_d = sys10k.model_copy(update={"distance": dists})
    gc.collect()
    tracemalloc.start()
    _ = sys_d.get_distance_signature(2)
    _, peak_ds = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_ds < 10 * 1024 * 1024, (
        f"get_distance_signature(10k) peaked at {peak_ds / 1048576:.1f} MB"
    )

    # 5. itlee_check_rows on large k (was 703 MB at m=512, k=150).
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(120, 3)) * 5.0
    cur = ref[None] + rng.normal(scale=0.01, size=(256, 120, 3))
    gc.collect()
    tracemalloc.start()
    valid, _ = itlee_check_rows(ref, cur, 0.5)
    _, peak_itlee = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert bool(np.all(valid))
    assert peak_itlee < 25 * 1024 * 1024, (
        f"itlee_check_rows(256, 120) peaked at {peak_itlee / 1048576:.1f} MB"
    )

    # 6. ITLEEReference does not allocate dense (n, n) until `.d` is requested.
    pts1k = rng.normal(size=(1000, 3)) * 10.0
    gc.collect()
    tracemalloc.start()
    ref1k = ITLEEReference(pts1k, np.ones(1000, dtype=int))
    _, peak_ref = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert ref1k._d_cache is None
    assert peak_ref < 25 * 1024 * 1024, (
        f"ITLEEReference(1000) peaked at {peak_ref / 1048576:.1f} MB"
    )
    assert ref1k.d.shape == (1000, 1000)


def test_site_core_idx_28k_alloy_memory_ceiling() -> None:
    """28,800-atom 10% alloy get_site_core_idx stays well below dense 1.2 GB."""
    slab = fcc111("Pt", size=(60, 60, 8), vacuum=10.0)
    rng = np.random.default_rng(42)
    slab.numbers[
        rng.choice(len(slab), size=int(len(slab) * 0.1), replace=False)
    ] = 29
    sys_ = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    _ = sys_.get_igraph()  # warm igraph import outside measurement
    gc.collect()
    tracemalloc.start()
    idx = sys_.get_site_core_idx(max_ncore=3)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert idx.dtype == np.int32
    assert idx.shape[1] == 3
    assert len(idx) > 10_000
    assert peak < 60 * 1024 * 1024, (
        f"get_site_core_idx(28.8k alloy) peaked at {peak / 1048576:.1f} MB"
    )
