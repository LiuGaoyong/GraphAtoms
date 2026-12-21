"""Tests for GraphAtoms public APIs and ArrayFF parallel/neighbor delegation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc111, molecule

from arrayff.neighbors import MICKDTree as ArrayFFMICKDTree
from graphatoms.geometry.neighbors import MICKDTree
from graphatoms.parallel import parallel_map
from graphatoms.system import Cluster, Gas, System
from graphatoms.system.database import get_db
from graphatoms.system.subiso import MatchSignature, select_subgraph_algorithm


def _double(x: int) -> int:
    return x * 2


def test_mickdtree_is_reexported_from_arrayff():
    assert MICKDTree is ArrayFFMICKDTree


def test_parallel_map_supports_backends():
    items = list(range(8))
    expected = [x * 2 for x in items]
    for backend in ("serial", "thread", "process", "multiprocessing"):
        assert (
            parallel_map(_double, items, workers=2, backend=backend) == expected
        )


def test_get_neighbors_multi_hop():
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    sys = System.from_ase(slab)
    h0 = sys.get_neighbors(0, hop=0)
    assert h0.tolist() == [0]
    h1 = sys.get_neighbors(0, hop=1)
    h1_excl = sys.get_neighbors(0, exclude_i=True, hop=1)
    assert 0 in h1 and 0 not in h1_excl
    h2 = sys.get_neighbors([0], hop=2)
    assert set(h1.tolist()).issubset(set(h2.tolist()))
    with pytest.raises(ValueError):
        sys.get_neighbors(0, hop=-1)


def test_database_put_and_put_many(tmp_path: Path):
    co = Gas.from_ase(molecule("CO"), sticking=0.8)
    h2o = Gas.from_ase(molecule("H2O"), sticking=0.5)
    for fmt, target in (
        ("dict", None),
        ("folder", tmp_path / "dir_db"),
        ("sqlite", tmp_path / "test.db"),
    ):
        db = get_db(path=target, format=fmt)
        k1 = db.key_of(co)
        k2 = db.key_of(h2o)
        assert db.put(k1, co) is True
        assert db.put(k1, co) is False
        assert db.put_many([(k1, co), (k2, h2o)]) == 1
        assert k1 in db and k2 in db


def test_array_bundle_roundtrip_preserves_all_fields():
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    sys = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    is_core = np.zeros(sys.natoms, dtype=bool)
    is_core[0] = True
    sys_core = sys.model_copy(update={"is_core": is_core})
    arrays, meta = sys_core.to_array_bundle()
    assert "is_core" in arrays
    rebuilt = System.from_array_bundle(arrays, meta)
    assert rebuilt == sys_core
    np.testing.assert_array_equal(rebuilt.is_core, is_core)

    gas = Gas.from_ase(molecule("CO"), sticking=0.75)
    g_arr, g_meta = gas.to_array_bundle()
    assert g_meta["sticking"] == pytest.approx(0.75)
    assert Gas.from_array_bundle(g_arr, g_meta) == gas


def test_get_key_for_metadata_methods():
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    sys = System.from_ase(slab)
    k_bliss = sys.get_key_for_metadata(False)
    assert k_bliss == sys.get_key_for_metadata(False, method="bliss")
    k_wl = sys.get_key_for_metadata(False, method="wl")
    assert "-wl-" in k_wl
    assert (
        sys.get_key_for_metadata(False, method="auto", wl_threshold=100)
        == k_bliss
    )
    assert (
        sys.get_key_for_metadata(False, method="auto", wl_threshold=1) == k_wl
    )


def test_subiso_auto_algorithm_and_match_signature():
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    sys = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    cl = Cluster.from_select(
        sys, [0], method="hop", max_moved_threshold=1, env_threshold=1
    )
    sig_t = MatchSignature.from_graph(sys)
    sig_p = MatchSignature.from_graph(cl)
    assert sig_t.can_match(sig_p) is True

    gas = Gas.from_ase(molecule("H2O"))
    assert sig_t.can_match(MatchSignature.from_graph(gas)) is False

    rows_lad = sys.get_match_mode(cl, algorithm="lad")
    rows_auto = sys.get_match_mode(cl, algorithm="auto")
    assert rows_lad is not None and rows_auto is not None
    np.testing.assert_array_equal(rows_lad, rows_auto)

    assert (
        select_subgraph_algorithm(
            np.zeros(300, dtype=np.int64),
            np.zeros(3, dtype=np.int64),
            high_multiplicity_threshold=256,
        )
        == "vf2"
    )
    assert (
        select_subgraph_algorithm(
            np.zeros(300, dtype=np.int64),
            np.zeros(3, dtype=np.int64),
            high_multiplicity_threshold=256,
            has_anchor_constraint=True,
        )
        == "lad"
    )
