"""Tests for database backends, AtomTag round-trip, sharding, and sessions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc111, molecule

from graphatoms.system import Cluster, Gas, SysGraph, System
from graphatoms.system.database import (
    AseH5DB,
    AseSqliteDB,
    DictDB,
    DirDB,
    get_db,
)


def _sample_records() -> tuple[System, Cluster, Gas]:
    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0)
    sys_obj = System.from_ase(
        slab,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
        parse_bond_distance=True,
    )
    sys_obj = sys_obj.model_copy(
        update={
            "is_adsorbate": np.zeros(len(sys_obj), dtype=bool),
            "energy": -42.5,
            "fmax": 0.015,
            "frequencies": np.array([120.0, 240.0]),
        }
    )
    cluster = Cluster.from_select(
        sys_obj,
        core=np.array([0]),
        method="hop",
        max_moved_threshold=1,
        env_threshold=1,
    )
    gas = Gas.from_molecule("H2O", sticking=0.75)
    return sys_obj, cluster, gas


@pytest.mark.parametrize("fmt", ["dict", "folder", "hdf5", "sqlite"])
def test_all_backends_lossless_graph_and_atomtag_roundtrip(
    tmp_path: Path, fmt: str
) -> None:
    """GA-06 & GA-19: all 4 backends preserve AtomTag/coordination/sticking."""
    if fmt == "hdf5":
        pytest.importorskip("h5py")
    sys_obj, cluster, gas = _sample_records()
    path = None if fmt == "dict" else tmp_path / f"store_{fmt}"
    if fmt == "hdf5" and path is not None:
        path = path.with_suffix(".h5")
    elif fmt == "sqlite" and path is not None:
        path = path.with_suffix(".db")

    db = get_db(format=fmt, path=path)
    assert db.add(sys_obj) is True
    assert db.add(cluster) is True
    assert db.add(gas) is True
    assert len(db) == 3

    k_sys = db.key_of(sys_obj)
    k_clu = db.key_of(cluster)
    k_gas = db.key_of(gas)

    got_sys = db.get_graph(k_sys, cls=System)
    assert got_sys.is_outer is not None
    np.testing.assert_array_equal(got_sys.is_outer, sys_obj.is_outer)
    np.testing.assert_array_equal(got_sys.is_adsorbate, sys_obj.is_adsorbate)
    np.testing.assert_array_equal(got_sys.P, sys_obj.P)
    assert got_sys.distance is not None and sys_obj.distance is not None
    np.testing.assert_allclose(got_sys.distance, sys_obj.distance, atol=1e-5)
    assert got_sys.energy == pytest.approx(-42.5)
    assert got_sys.fmax == pytest.approx(0.015)

    got_clu = db.get_graph(k_clu, cls=Cluster)
    np.testing.assert_array_equal(got_clu.is_core, cluster.is_core)
    np.testing.assert_array_equal(got_clu.is_fix, cluster.is_fix)
    np.testing.assert_array_equal(got_clu.coordination, cluster.coordination)

    got_gas = db.get_graph(k_gas, cls=Gas)
    assert got_gas.sticking == pytest.approx(0.75)

    many = db.get_many_graphs([k_sys, k_clu, k_gas], cls=SysGraph)
    assert set(many.keys()) == {k_sys, k_clu, k_gas}
    assert many[k_gas].sticking == pytest.approx(0.75)


def test_dirdb_sharding_and_flat_dir_compat(tmp_path: Path) -> None:
    """GA-20: DirDB shards writes by default and reads legacy flat files."""
    g1 = SysGraph.from_ase(molecule("H2O"), parse_bonds={"method": "raw"})
    g2 = SysGraph.from_ase(molecule("CH4"), parse_bonds={"method": "raw"})

    # Write g1 using legacy flat layout (shard_depth=0).
    flat_dir = tmp_path / "legacy"
    db_flat = DirDB(flat_dir, shard_depth=0)
    db_flat.add(g1)
    k1 = db_flat.key_of(g1)
    assert (flat_dir / f"{k1}.npz").exists()

    # Re-open same directory with default sharding (shard_depth=1) and add g2.
    db_sharded = DirDB(flat_dir, shard_depth=1)
    assert k1 in db_sharded
    assert db_sharded.get_graph(k1).formula == "H2O"
    db_sharded.add(g2)
    k2 = db_sharded.key_of(g2)
    assert k2 in db_sharded
    assert not (flat_dir / f"{k2}.npz").exists()  # stored inside shard bucket
    assert len(db_sharded) == 2

    # Re-open cleanly to confirm rglob indexing finds both flat and sharded.
    db_reopen = DirDB(flat_dir, shard_depth=1)
    assert len(db_reopen) == 2
    assert k1 in db_reopen and k2 in db_reopen


def test_h5_and_sqlite_sessions_and_bliss_sparse_keys(tmp_path: Path) -> None:
    """GA-20: persistent `session()` handles and `key_method='bliss_sparse'`."""
    mols = [
        SysGraph.from_ase(molecule(name), parse_bonds={"method": "raw"})
        for name in ("H2O", "CH4", "NH3", "CO")
    ]
    # SQLite session
    sql_db = AseSqliteDB(tmp_path / "sess.db", key_method="bliss_sparse")
    with sql_db.session():
        assert sql_db.add_many(mols) == len(mols)
        keys = [sql_db.key_of(m) for m in mols]
        fetched = sql_db.get_many_graphs(keys)
        assert len(fetched) == len(mols)
        assert all(k in sql_db for k in keys)

    # HDF5 session
    pytest.importorskip("h5py")
    h5_db = AseH5DB(tmp_path / "sess.h5", key_method="bliss_sparse")
    with h5_db.session("a"):
        assert h5_db.add_many(mols) == len(mols)
    with h5_db.session("r"):
        keys_h5 = [h5_db.key_of(m) for m in mols]
        fetched_h5 = h5_db.get_many_graphs(keys_h5)
        assert len(fetched_h5) == len(mols)
        with pytest.raises(ValueError, match="read-only"):
            h5_db.add(
                SysGraph.from_ase(
                    molecule("CO2"), parse_bonds={"method": "raw"}
                )
            )


def test_dictdb_zero_copy_get_graph() -> None:
    """GA-19: DictDB stores SysGraph directly without to_ase round-trip."""
    db = DictDB()
    g = Gas.from_molecule("CO2", sticking=0.9)
    db.add(g)
    key = db.key_of(g)
    assert db.get_graph(key, cls=Gas) is g


def test_packed_h5_sees_external_deletes_and_guards_compact_across_threads(
    tmp_path: Path,
) -> None:
    import threading

    from ase.build import molecule

    from graphatoms.system import SysGraph
    from graphatoms.system.database import get_db

    pytest.importorskip("h5py")
    p = tmp_path / "packed.h5"
    db1 = get_db("packed_h5", p, single_writer=False, compression=None)
    g1 = SysGraph.from_ase(molecule("H2O"))
    g2 = SysGraph.from_ase(molecule("CO"))
    k1, k2 = db1.key_of(g1), db1.key_of(g2)
    db1.add(g1)
    db1.add(g2)

    db2 = get_db("packed_h5", p, single_writer=False)
    assert len(db2) == 2
    assert db2.delete(k1) == 1
    assert k1 not in db1
    assert len(db1) == 1
    assert k2 in db1

    entered = threading.Event()
    release = threading.Event()

    def _reader() -> None:
        with db1.session("r"):
            entered.set()
            release.wait(timeout=5.0)

    t = threading.Thread(target=_reader)
    t.start()
    try:
        assert entered.wait(timeout=5.0)
        with pytest.raises(RuntimeError, match="session"):
            db1.compact()
    finally:
        release.set()
        t.join(timeout=5.0)
    db1.compact()
    assert k2 in db1
    db1.close()
    db2.close()


def test_packed_h5_failed_write_rolls_back_all_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ase.build import molecule

    from graphatoms.system import SysGraph
    from graphatoms.system.database import get_db
    from graphatoms.system.database import packed_h5 as ph5_mod

    pytest.importorskip("h5py")
    g_h2o = SysGraph.from_ase(molecule("H2O"))
    g_co = SysGraph.from_ase(molecule("CO"))
    p = tmp_path / "rollback.h5"
    db_rb = get_db("packed_h5", p)
    db_rb.put("ok0", g_h2o)
    orig_append = ph5_mod._append_1d
    calls = {"n": 0}

    def _failing_append(ds: object, vals: np.ndarray) -> tuple[int, int]:
        calls["n"] += 1
        if calls["n"] == 12:
            raise OSError("simulated disk full")
        return orig_append(ds, vals)

    monkeypatch.setattr(ph5_mod, "_append_1d", _failing_append)
    with pytest.raises(OSError, match="simulated disk full"):
        db_rb.put("broken", g_co)
    monkeypatch.setattr(ph5_mod, "_append_1d", orig_append)
    db_rb.close()

    db_reopen = get_db("packed_h5", p)
    assert list(db_reopen) == ["ok0"]
    assert db_reopen.get_graph("ok0").formula == g_h2o.formula
    db_reopen.close()
