"""Tests for v4.1.0 databases, AtomTag round-trip, sharding, and sessions."""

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


def test_dirdb_sharding_and_legacy_flat_compat(tmp_path: Path) -> None:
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
