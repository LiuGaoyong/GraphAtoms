"""Regression tests for P0/P1/P2 correctness, quality and performance fixes."""

from __future__ import annotations

import gc
import hashlib
import pickle
from typing import Any

import numpy as np
import pytest
from ase.build import add_adsorbate, bulk, fcc111, molecule
from ase.cluster import Octahedron
from ase.geometry import find_mic
from igraph import Graph as IGraph
from scipy import sparse as sp

from graphatoms.base import OurBaseModel
from graphatoms.geometry.itlee import (
    ITLEEReference,
    itlee_check_rows,
    itlee_equiv,
)
from graphatoms.system import Cluster, SysGraph, System, marked_core_key
from graphatoms.system.bonds import (
    canonical_key,
    canonical_key_sparse,
    chordless_cycles,
    count_match_sites,
    matchmode2nmatch,
)
from graphatoms.utils import bytestool, rdutils
from graphatoms.utils.subgraph import map_index


class _MockModel(OurBaseModel):
    val: Any = None

    def _string(self) -> str:
        return "mock"


# --- code quality / helpers -------------------------------------------------


def test_model_eq_numeric_tolerance_and_arrays() -> None:
    # v4.2: __eq__ is exact (preserving a == b => hash(a) == hash(b)),
    # while is_close() provides symmetric approximate equality.
    assert _MockModel(val=1.0) != _MockModel(val=1.0 + 1e-12)
    assert _MockModel(val=1.0).is_close(_MockModel(val=1.0 + 1e-12))
    assert not _MockModel(val=1.0).is_close(_MockModel(val=1.0 + 1e-3))
    assert _MockModel(val=True) != _MockModel(val=1)
    assert _MockModel(val=float("nan")) != _MockModel(val=float("nan"))
    arr = np.array([1.0, 2.0])
    assert _MockModel(val=arr) == _MockModel(val=arr.copy())
    assert _MockModel(val=arr).is_close(_MockModel(val=arr + 1e-12))
    assert not _MockModel(val=arr).is_close(_MockModel(val=arr + 1e-3))
    names = np.array(["a", "b"])
    assert _MockModel(val=names) == _MockModel(val=names.copy())
    assert _MockModel(val=names) != _MockModel(val=np.array(["a", "c"]))


def test_model_to_dict_empty_and_non_string_list() -> None:
    assert _MockModel(val=[]).to_dict()["val"] == []
    assert _MockModel(val=[1, 2]).to_dict()["val"] == [1, 2]


def test_read_npz_closes_file_handle(tmp_path, monkeypatch) -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0)
    obj = SysGraph.from_ase(slab)
    p = tmp_path / "store.npz"
    obj.write(p)
    opened: list[Any] = []
    real_load = np.load

    def tracking_load(*args, **kwargs):
        loaded = real_load(*args, **kwargs)
        opened.append(loaded)
        return loaded

    monkeypatch.setattr(np, "load", tracking_load)
    out = SysGraph.read(p)
    assert isinstance(out, SysGraph)
    assert opened
    assert opened[0].zip is None
    gc.collect()


def test_hash_string_algorithm() -> None:
    text = "hello"
    assert len(bytestool.hash_string(text)) == 32
    assert bytestool.hash_string(text) == bytestool.hash_string(b"hello")
    assert (
        bytestool.hash_string(text, algo="sha256")
        == hashlib.sha256(b"hello").hexdigest()
    )
    assert (
        bytestool.hash_string(b"hello", algo="sha256")
        == hashlib.sha256(b"hello").hexdigest()
    )
    with pytest.raises(ValueError, match="Invalid algorithm"):
        bytestool.hash_string(text, algo="not-a-hash")


def test_smiles2rdmol_rejects_invalid_smiles() -> None:
    with pytest.raises(ValueError, match="Invalid SMILES"):
        rdutils.smiles2rdmol("not_a_valid_smiles")


def test_map_index_empty_inputs() -> None:
    empty = np.array([], dtype=np.int64)
    out, mask = map_index(empty, empty)  # type: ignore[arg-type]
    assert out.shape == (0,)
    assert mask is not None and mask.shape == (0,)


# --- P0-1: Cluster distance selection ---------------------------------------


def test_select_by_distance_honours_pbc_and_ground_truth() -> None:
    atoms = fcc111("Pd", size=(4, 4, 4), vacuum=10.0)
    sys_ = System.from_ase(atoms)
    core = np.array([0])
    cluster = Cluster.from_select(
        sys_,
        core,
        method="distance",
        max_moved_threshold=5.0,
        env_threshold=10.0,
    )
    delta = sys_.positions - sys_.positions[core]
    mic_vec, _ = find_mic(
        delta,
        sys_.ase_cell,
        pbc=sys_.ase_pbc,  # type: ignore[arg-type]
    )
    dists = np.linalg.norm(mic_vec, axis=1)
    expected_count = int(np.sum(dists <= 10.0))
    assert cluster.natoms == expected_count
    assert cluster.positions[:, 2].min() >= sys_.positions[:, 2].min() - 1e-6
    assert cluster.positions[:, 2].max() <= sys_.positions[:, 2].max() + 1e-6


def test_select_by_distance_does_not_wrap_across_vacuum() -> None:
    # Slab thickness ~11 A with only 5 A vacuum: core at the bottom and the
    # top-layer atom at the same xy are 11 A apart directly, but only 5 A
    # across the periodic z image.  pbc=[True, True, False] must exclude it.
    atoms = fcc111("Pt", size=(6, 6, 6), vacuum=5.0)
    sys_ = System.from_ase(atoms)
    core = np.array([int(np.argmin(atoms.positions[:, 2]))])
    cluster = Cluster.from_select(
        sys_,
        core,
        method="distance",
        max_moved_threshold=5.0,
        env_threshold=10.0,
    )
    delta = sys_.positions - sys_.positions[core]
    mic_vec, _ = find_mic(
        delta,
        sys_.ase_cell,
        pbc=sys_.ase_pbc,  # type: ignore[arg-type]
    )
    expected_count = int(np.sum(np.linalg.norm(mic_vec, axis=1) <= 10.0))
    assert cluster.natoms == expected_count
    # No atom from the opposite face (direct z distance > 10 A).
    z_span = cluster.positions[:, 2] - sys_.positions[core, 2]
    assert np.all(z_span < 10.0)


def test_select_by_distance_cu_bulk_does_not_drop_mirror_images() -> None:
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3))
    sys_ = System.from_ase(atoms)
    core = np.array([0])
    cluster = Cluster.from_select(
        sys_,
        core,
        method="distance",
        max_moved_threshold=8.0,
        env_threshold=15.0,
    )
    assert cluster.natoms == len(atoms)
    delta = sys_.positions - sys_.positions[core]
    mic_vec, _ = find_mic(
        delta,
        sys_.ase_cell,
        pbc=sys_.ase_pbc,  # type: ignore[arg-type]
    )
    dists = np.linalg.norm(mic_vec, axis=1)
    # Non-fixed atoms are exactly those within max_moved_threshold (incl. core).
    expected_moved = int(np.sum(dists <= 8.0))
    assert cluster.is_fix is not None
    assert int(np.sum(~cluster.is_fix)) == expected_moved
    assert expected_moved > 50


def test_select_by_distance_does_not_round_non_core_to_core() -> None:
    sys_ = System.from_dict(
        {"numbers": [29, 29], "positions": [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]]}
    )
    cluster = Cluster.from_select(
        sys_,
        np.array([0]),
        method="distance",
        max_moved_threshold=0.0,
        env_threshold=3.0,
    )
    assert cluster.natoms == 2
    assert cluster.ncore == 1
    assert cluster.is_core is not None
    assert cluster.is_fix is not None
    assert cluster.is_core.tolist() == [True, False]
    assert cluster.is_fix.tolist() == [False, True]


# --- P0-2: compact match layout, count_match_sites, warnings ----------------


def test_matchmode2nmatch_and_count_match_sites() -> None:
    overlap = np.array([[0, 1], [0, 2], [1, 2]])
    assert count_match_sites(overlap) == 3
    assert count_match_sites(np.array([[0, 1], [0, 2], [1, 2], [0, 1]])) == 3
    dense = -np.ones((2, 5), dtype=int)
    dense[0, [1, 3]] = [0, 1]
    dense[1, [0, 4]] = [0, 1]
    with pytest.raises(ValueError, match="dense"):
        matchmode2nmatch(dense)


def test_match_default_compact_and_only_count() -> None:
    slab = fcc111("Pd", size=(4, 4, 4), vacuum=10.0)
    sys_ = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    pattern = Cluster.select(
        sys_, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    compact = sys_.get_match_mode(pattern)
    assert isinstance(compact, np.ndarray)
    assert compact.shape[1] == pattern.natoms
    count = sys_.get_match_mode(pattern, only_count=True)
    assert count == count_match_sites(compact)
    with pytest.warns(DeprecationWarning):
        dense = sys_.get_match_mode(pattern, return_match_target=True)
    assert isinstance(dense, np.ndarray)
    assert dense.shape == (len(compact), sys_.natoms)
    with pytest.raises(ValueError, match="dense"):
        matchmode2nmatch(dense)


def test_itlee_tolerance_none_or_zero_warns() -> None:
    slab = fcc111("Pd", size=(4, 4, 4), vacuum=10.0)
    sys_ = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    pattern = Cluster.select(
        sys_, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    with pytest.warns(UserWarning, match="tolerance=None"):
        sys_.get_match_mode(pattern, use_itlee=True)
    with pytest.warns(UserWarning, match="tolerance=0"):
        sys_.get_match_mode(pattern, use_itlee=True, tolerance=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        sys_.get_match_mode(pattern, use_itlee=True, tolerance=-0.1)


def test_match_local_subset_matches_global() -> None:
    slab = fcc111("Pd", size=(4, 4, 4), vacuum=10.0)
    sys_ = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    pattern = Cluster.select(
        sys_, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    # All atoms allowed as a subset reproduces the global compact result.
    full_idx = np.arange(sys_.natoms)
    np.testing.assert_array_equal(
        sys_.get_match_mode(pattern, target_subset=full_idx),
        sys_.get_match_mode(pattern),
    )
    subset = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    sub_res = sys_.get_match_mode(pattern, target_subset=subset)
    full_res = sys_.get_match_mode(pattern)
    assert isinstance(sub_res, np.ndarray) and isinstance(full_res, np.ndarray)
    assert len(sub_res) > 0
    assert np.all(np.isin(sub_res, subset))
    expected = full_res[np.all(np.isin(full_res, subset), axis=1)]
    np.testing.assert_array_equal(sub_res, expected)

    # changed_atoms + nbr_hops expands to the local neighbourhood subset.
    chg = np.array([0])
    local = sys_.get_match_mode(pattern, changed_atoms=chg, nbr_hops=2)
    assert isinstance(local, np.ndarray)
    assert len(local) > 0
    # Changing an atom with no matching pattern returns None cleanly.
    isolated = sys_.get_match_mode(
        pattern, changed_atoms=np.array([0]), nbr_hops=0
    )
    assert isolated is None


# --- P0-3: periodic Cluster ITLEE unwrapping --------------------------------


def test_periodic_cluster_itlee_equivalence() -> None:
    slab = fcc111("Pt", size=(8, 8, 6), vacuum=8.0)
    sys_ = System.from_ase(slab)
    top_idx = np.flatnonzero(
        slab.positions[:, 2] > slab.positions[:, 2].max() - 0.1
    )
    cluster = Cluster.from_select(
        sys_,
        np.array([int(top_idx[0])]),
        method="distance",
        max_moved_threshold=3.0,
        env_threshold=5.0,
    )
    assert cluster.is_periodic
    # Rotation + translation of the unwrapped periodic cluster must match.
    from scipy.spatial.transform import Rotation as Rot

    from graphatoms.system.graph import _unwrap_periodic_cluster_positions

    rot = Rot.random(rng=np.random.default_rng(7)).as_matrix()
    dct = cluster.to_dict()
    dct["positions"] = _unwrap_periodic_cluster_positions(
        cluster
    ) @ rot.T + np.array([1.0, 2.0, 3.0])
    other = Cluster.model_validate(dct)
    assert cluster.is_equivalent(
        other, method="itlee", tolerance=0.01, use_hash_bucket=False
    )
    # Two symmetry-equivalent sites on the slab should match as well.
    if len(top_idx) >= 3:
        c2 = Cluster.from_select(
            sys_,
            np.array([int(top_idx[2])]),
            method="distance",
            max_moved_threshold=3.0,
            env_threshold=5.0,
        )
        assert cluster.is_equivalent(c2, method="itlee", tolerance=0.15)


# --- P1-4: pickle slimming ---------------------------------------------------


def test_pickle_drops_cached_properties() -> None:
    slab = fcc111("Pt", size=(2, 2, 2), vacuum=8.0)
    sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    cold = pickle.dumps(sys_)
    _ = sys_.hash
    _ = sys_.hashes
    _ = sys_.get_igraph()
    _ = sys_.CN_MATRIX
    _ = sys_.get_canonical_key("bliss")
    warm = pickle.dumps(sys_)
    assert len(warm) <= len(cold) * 1.02
    loaded = pickle.loads(warm)
    assert loaded == sys_
    assert loaded.hash == sys_.hash
    assert loaded.hashes == sys_.hashes
    assert loaded.get_igraph().vcount() == sys_.natoms
    np.testing.assert_array_equal(loaded.CN_MATRIX, sys_.CN_MATRIX)
    assert loaded.get_canonical_key("bliss") == sys_.get_canonical_key("bliss")


# --- P1-5: site cores, chordless cycles -------------------------------------


def test_site_core_idx_matches_dense_site_core() -> None:
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    dense = sys_.get_site_core()
    idx = sys_.get_site_core_idx()
    assert idx.dtype == np.int32
    assert idx.shape == (len(dense), 3)
    reconstructed = np.zeros_like(dense)
    for r, row in enumerate(idx):
        valid = row[row >= 0]
        assert np.all(valid[:-1] < valid[1:])
        reconstructed[r, valid] = True
    np.testing.assert_array_equal(reconstructed, dense)

    # Adsorbate exclusion applied after construction matches logical_and.
    ads = Atoms_with_adsorbate(slab)
    sys_ads = System.from_ase(
        ads,
        parse_atoms_is_outer_or_not=True,
        is_adsorbate=np.arange(len(ads)) >= len(slab),
    )
    dense_ex = sys_ads.get_site_core(exclude_adsorbate_atoms=True)
    idx_ex = sys_ads.get_site_core_idx(exclude_adsorbate_atoms=True)
    rec = np.zeros_like(dense_ex)
    for r, row in enumerate(idx_ex):
        valid = row[row >= 0]
        rec[r, valid] = True
    np.testing.assert_array_equal(rec, dense_ex)


def Atoms_with_adsorbate(slab):
    s = slab.copy()
    add_adsorbate(s, molecule("CO"), 1.9, "ontop")
    return s


def test_chordless_cycles_scalar_batch_and_sizes() -> None:
    for n in (3, 4, 5, 6):
        g = IGraph(n=n, edges=[(i, (i + 1) % n) for i in range(n)])
        rows = chordless_cycles(g, max_ncore=n, batch=0, batch_nbr_order=n)
        tuples = {tuple(np.flatnonzero(r).tolist()) for r in rows}
        assert tuple(range(n)) in tuples
    # A chorded 4-cycle has no induced C4, only two triangles.
    g = IGraph(n=4, edges=[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    rows = chordless_cycles(g, max_ncore=4, batch=0, batch_nbr_order=3)
    tuples = {tuple(np.flatnonzero(r).tolist()) for r in rows}
    assert tuples == {(0, 1, 2), (0, 2, 3)}


def test_analysis_site_bliss_orbits() -> None:
    cu = Octahedron("Cu", length=7)
    sys_cu = System.from_ase(cu, parse_atoms_is_outer_or_not=True)
    cores = sys_cu.get_site_core(max_ncore=3, reduce_method="bliss")
    assert len(cores) == 28
    keys = {marked_core_key(cu, np.flatnonzero(c)) for c in cores}
    assert len(keys) == 28


# --- P1-6: canonical keys ----------------------------------------------------


def test_canonical_key_sparse_invariance() -> None:
    g1 = IGraph(n=4, edges=[(0, 1), (1, 2), (2, 3)])
    c1 = np.array([1, 6, 7, 8])
    perm = [2, 0, 3, 1]
    inv = np.argsort(perm)
    g2 = IGraph(
        n=4, edges=[(int(perm[u]), int(perm[v])) for u, v in g1.get_edgelist()]
    )
    c2 = c1[inv]
    assert canonical_key_sparse(g1, c1) == canonical_key_sparse(g2, c2)
    assert canonical_key_sparse(g1, c1) != canonical_key_sparse(
        IGraph(n=4, edges=[(0, 1), (1, 2)]), c1
    )
    # Distinct digest domains from legacy bliss.
    assert canonical_key(g1, c1) != canonical_key_sparse(g1, c1)
    # `BondGraph` exposes it via get_canonical_key and edges kwarg matches.
    sys_ = System.from_ase(fcc111("Pt", (2, 2, 2), vacuum=8.0))
    assert sys_.get_canonical_key("bliss_sparse") == canonical_key_sparse(
        sys_.get_igraph(), sys_.get_igcolor(return_str=False), edges=sys_.P
    )


# --- P1-7: ITLEE reference and parallel rows ---------------------------------


def test_itlee_reference_matches_itlee_equiv() -> None:
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(12, 3))
    colors = np.array([0] * 6 + [1] * 6)
    perm = rng.permutation(len(ref))
    cur = ref[perm] + rng.normal(scale=0.005, size=ref.shape)
    result = itlee_equiv(
        ref, cur, 0.05, ref_colors=colors, cur_colors=colors[perm]
    )
    assert result is not None
    reference = ITLEEReference(ref, colors)
    cached = reference.equiv(cur, 0.05, cur_colors=colors[perm])
    assert cached is not None
    assert cached.l2 == pytest.approx(result.l2, abs=1e-12)
    np.testing.assert_allclose(cached.rotation, result.rotation, atol=1e-12)
    np.testing.assert_array_equal(cached.distances, result.distances)


def test_itlee_check_rows_workers_equal_serial() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(10, 3)) * 2
    cur = np.stack(
        [
            ref + rng.normal(scale=0.01 * (i + 1), size=ref.shape)
            for i in range(12)
        ]
    )
    v1, r1 = itlee_check_rows(ref, cur, 0.1, workers=1)
    v2, r2 = itlee_check_rows(ref, cur, 0.1, workers=2)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_allclose(r1, r2, atol=1e-12)


# --- P2-8: select2dct fast path ---------------------------------------------


def test_select2dct_fast_matches_legacy_path() -> None:
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=8.0)
    base = SysGraph.from_ase(slab, parse_atoms_is_outer_or_not=True)
    dist = base.get_bond_distance_from_positions()
    sys_ = SysGraph.from_dict(
        {
            **base.to_dict(),
            "distance": dist,
            "energy": -1.5,
            "fmax": 0.02,
            "frequencies": np.array([100.0, 200.0]),
        }
    )
    idxs = np.array([0, 1, 2, 3, 4])
    tags = np.array([0, 1, 2, -1, -2])
    fast = Cluster.select2dct(sys_, idxs, tags, exclude_energetics=False)
    # Legacy reference: to_dict + vectorized induced subgraph filtering.
    ref_dct = sys_.to_dict(
        exclude_energetics=False,
        exclude_none=True,
        exclude=set(("sticking", "coordination")),
    ) | {"coordination": sys_.CN}
    dct_eng = {
        k: ref_dct.pop(k, None) for k in ("energy", "fmax", "frequencies")
    }
    if ref_dct.get("pair") is not None:
        pair = np.asarray(ref_dct["pair"])
        sub_map = np.full(sys_.natoms, -1, dtype=int)
        sub_map[idxs] = np.arange(len(idxs))
        u, v = sub_map[pair[:, 0]], sub_map[pair[:, 1]]
        keep = (u >= 0) & (v >= 0)
        ref_dct["pair"] = np.column_stack([u[keep], v[keep]])
        if ref_dct.get("distance") is not None:
            ref_dct["distance"] = np.asarray(ref_dct["distance"])[keep]
    for k in Cluster._PER_ATOM_FIELDS & ref_dct.keys():
        if ref_dct[k] is not None:
            ref_dct[k] = np.asarray(ref_dct[k])[idxs]
    ref_dct = ref_dct | dct_eng
    if "is_fix" in ref_dct:
        ref_dct["is_fix"] = np.logical_or(tags < 0, ref_dct["is_fix"])
    else:
        ref_dct["is_fix"] = tags < 0
    ref_dct["is_core"] = tags == 0

    assert set(fast.keys()) == set(ref_dct.keys())
    for k in fast:
        if fast[k] is None:
            assert ref_dct[k] is None
        else:
            np.testing.assert_array_equal(
                np.asarray(fast[k]), np.asarray(ref_dct[k]), err_msg=k
            )
    # neighbor_ids fast path gives identical result.
    n = sys_.natoms
    pair = sys_.P
    rows = np.concatenate([pair[:, 0], pair[:, 1]])
    cols = np.concatenate([pair[:, 1], pair[:, 0]])
    sym = sp.csr_array(
        (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n)
    )
    sym.sum_duplicates()
    sym.sort_indices()
    fast2 = Cluster.select2dct_fast(
        sys_,
        idxs,
        tags,
        exclude_energetics=False,
        neighbor_ids=(sym.indptr, sym.indices),
    )
    for k in fast:
        np.testing.assert_array_equal(
            np.asarray(fast2[k]), np.asarray(fast[k]), err_msg=k
        )
