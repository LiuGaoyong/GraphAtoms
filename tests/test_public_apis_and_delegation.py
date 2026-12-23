"""Tests for GraphAtoms public APIs and optional ArrayFF dispatch."""

from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc111, molecule

from graphatoms.utils._arrayff import (
    ENV_VAR,
    _reset_arrayff_cache,
    active_neighbors_backend,
    active_parallel_backend,
    has_arrayff_neighbors,
)
from graphatoms.geometry import _neighbors_builtin
from graphatoms.geometry import neighbors as ga_neighbors
from graphatoms.parallel import (
    local_adsorption_keys,
    parallel_map,
    select_clusters_many,
)
from graphatoms.system import Cluster, Gas, System
from graphatoms.system.database import get_db
from graphatoms.system.subiso import MatchSignature, select_subgraph_algorithm


def _double(x: int) -> int:
    return x * 2


def test_prefers_arrayff_when_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arrayff_nbr = pytest.importorskip("arrayff.neighbors")
    if not hasattr(arrayff_nbr, "MICKDTree"):
        pytest.skip("arrayff>=0.4.0 not installed")
    monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()
    assert active_neighbors_backend() == "arrayff"
    assert active_parallel_backend() == "arrayff"
    assert ga_neighbors.MICKDTree is arrayff_nbr.MICKDTree


def test_falls_back_to_builtin_when_env_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_VAR, "0")
    _reset_arrayff_cache()
    assert active_neighbors_backend() == "builtin"
    assert active_parallel_backend() == "builtin"
    assert ga_neighbors.MICKDTree is _neighbors_builtin.MICKDTree
    monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()


def test_falls_back_to_builtin_for_incompatible_old_arrayff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_root = types.ModuleType("arrayff")
    fake_nbr = types.ModuleType("arrayff.neighbors")
    fake_par = types.ModuleType("arrayff.parallel")
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.setitem(sys.modules, "arrayff", fake_root)
    monkeypatch.setitem(sys.modules, "arrayff.neighbors", fake_nbr)
    monkeypatch.setitem(sys.modules, "arrayff.parallel", fake_par)
    _reset_arrayff_cache()
    assert active_neighbors_backend() == "builtin"
    assert active_parallel_backend() == "builtin"
    assert ga_neighbors.MICKDTree is _neighbors_builtin.MICKDTree
    _reset_arrayff_cache()


@pytest.mark.parametrize("force_builtin", [False, True])
def test_parallel_map_supports_local_backends(
    force_builtin: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if force_builtin:
        monkeypatch.setenv(ENV_VAR, "0")
    else:
        monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()
    items = list(range(8))
    expected = [x * 2 for x in items]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        for backend in (
            "serial",
            "thread",
            "process",
            "multiprocessing",
            "joblib",
        ):
            assert (
                parallel_map(_double, items, workers=2, backend=backend)
                == expected
            )
    dep_warns = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and "graphatoms.parallel" in str(w.message)
    ]
    assert not dep_warns
    monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()


@pytest.mark.parametrize("force_builtin", [False, True])
def test_first_class_parallel_apis_work_in_both_modes(
    force_builtin: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if force_builtin:
        monkeypatch.setenv(ENV_VAR, "0")
    else:
        monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()

    clean = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    sys_ = System.from_ase(clean, parse_atoms_is_outer_or_not=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        keys = local_adsorption_keys(
            [clean, clean.copy()],
            reference=clean,
            is_adsorbate=len(clean),
            workers=2,
            backend="joblib",
        )
        clusters = Cluster.batch_from_select(
            sys_, [[0], [1]], method="distance", env_threshold=4.0, workers=2
        )
        db = get_db(
            path=tmp_path / f"dir_db_{int(force_builtin)}", format="folder"
        )
        db.add_many([sys_], workers=2)
    dep_warns = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and "graphatoms.parallel" in str(w.message)
    ]
    assert not dep_warns
    assert len(keys) == 2 and len(clusters) == 2
    assert has_arrayff_neighbors() is (
        not force_builtin and _arrayff_compatible_present()
    )
    monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()


def _arrayff_compatible_present() -> bool:
    try:
        import arrayff.neighbors as mod
    except ImportError:
        return False
    return hasattr(mod, "MICKDTree")


def test_select_clusters_many_recommends_batch_from_select() -> None:
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    sys_ = System.from_ase(slab)
    with pytest.warns(DeprecationWarning, match="Cluster.batch_from_select"):
        res = select_clusters_many(
            sys_, [[0], [1]], method="distance", env_threshold=4.0, workers=1
        )
    assert len(res) == 2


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
