"""Regression tests for v4.2 Batch 5: Base contracts, serde, and databases."""

from __future__ import annotations

import os
import stat
import threading
import uuid
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow as pa
import pytest
from pydantic import BaseModel, Field, ValidationError

from graphatoms import SysGraph
from graphatoms.base import NDArray, OurFrozenModel
from graphatoms.base.arrow_schema import get_pyarrow_schema
from graphatoms.system.atoms import Matter, Structure
from graphatoms.system.database import (
    AseH5DB,
    AseSqliteDB,
    DirDB,
    migrate_keys,
)


def test_model_eq_hash_contract_symmetry_neg_zero_and_is_close() -> None:
    # 1) Signed zero (-0.0 vs +0.0) compares equal AND hashes identically.
    s_neg0 = Structure(
        numbers=np.array([1, 1]),
        positions=np.array([[-0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        energy=-0.0,
    )
    s_pos0 = Structure(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        energy=0.0,
    )
    assert s_neg0 == s_pos0
    assert hash(s_neg0) == hash(s_pos0)
    seen: set[object] = set()
    seen.add(s_neg0)
    assert s_pos0 in seen

    # 2) Tiny perturbations do NOT violate a == b => hash(a) == hash(b).
    s1 = Structure(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        energy=-1.0,
    )
    s2 = Structure(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [1.0 + 1e-9, 0.0, 0.0]]),
        energy=-1.0,
    )
    assert s1 != s2
    assert s1.is_close(s2) and s2.is_close(s1)

    # 3) Symmetry at large coordinates (where np.allclose is asymmetric).
    a = Structure(
        numbers=np.array([1]), positions=np.array([[1000.0, 0.0, 0.0]])
    )
    b = Structure(
        numbers=np.array([1]),
        positions=np.array([[1000.0 + 0.01000005, 0.0, 0.0]]),
    )
    assert (a == b) is (b == a) is False
    assert a.is_close(b) == b.is_close(a)

    # 4) UUID and list[int] fields work in __eq__ without NotImplementedError.
    class WithMeta(OurFrozenModel):
        uid: uuid.UUID
        items: list[int]

        def _string(self) -> str:
            return str(self.uid)

    u = uuid.uuid4()
    m1, m2 = WithMeta(uid=u, items=[1, 2, 3]), WithMeta(uid=u, items=[1, 2, 3])
    assert m1 == m2
    assert m1.to_dict()["items"] == [1, 2, 3]


def test_bare_ndarray_freeze_serde_npz_pyarrow_and_from_str_parse_bonds(
    tmp_path: Path,
) -> None:
    # 1) Bare NDArray freezes input array and round-trips through JSON cleanly.
    class BareModel(OurFrozenModel):
        name: str
        arr: NDArray

        def _string(self) -> str:
            return self.name

    src = np.array([1.0, 2.0])
    bm = BareModel(name="abc", arr=src)
    src[0] = 99.0
    assert bm.arr[0] == 1.0
    assert not bm.arr.flags.writeable
    bm_rt = BareModel.from_str(bm.to_str())
    assert bm_rt.arr.dtype == np.float64 and bm_rt.arr.shape == (2,)
    np.testing.assert_array_equal(bm_rt.arr, [1.0, 2.0])

    # 2) NPZ round-trip unpacks 0-d scalar string arrays.
    npz_path = tmp_path / "bare.npz"
    bm.write_npz(npz_path)
    bm_npz = BareModel.read_npz(npz_path)
    assert bm_npz.name == "abc"
    np.testing.assert_array_equal(bm_npz.arr, [1.0, 2.0])

    # 3) Plain string rejected in Python mode; int32 update round-trips safely.
    with pytest.raises(ValidationError):
        Matter(numbers="abcdefgh")  # type: ignore[arg-type]
    m_i32 = Matter(numbers=np.array([6, 8])).model_copy(
        update={"numbers": np.array([6, 8], dtype=np.int32)}
    )
    assert Matter.from_str(m_i32.to_str()).numbers.tolist() == [6, 8]

    # 4) pyarrow_compatible=True preserves float NaN with get_pyarrow_schema().
    g_nan = SysGraph(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
        energy=float("nan"),
    )
    tbl = pa.Table.from_pylist(
        [g_nan.to_dict(pyarrow_compatible=True)],
        schema=g_nan.get_pyarrow_schema(),
    )
    assert tbl.num_rows == 1

    # 5) SysGraph.from_str with parse_bonds works without crashing on wire str.
    g_rt = SysGraph.from_str(g_nan.to_str(), parse_bonds={"method": "raw"})
    assert g_rt.nbonds == 1

    # 6) arrow_schema preserves outer Field metadata and Optional dict values.
    class OptMeta(BaseModel):
        x: Annotated[int, "tag"] | None = Field(default=None, ge=0)
        d: dict[str, int | None]

    schema = get_pyarrow_schema(OptMeta)
    assert str(schema.field("x").type) == "uint64"
    assert str(schema.field("d").type).startswith("map<string, int64")


def test_sqlite_atomic_overwrite_threads_nan_and_cross_process_probe(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.db"
    g1 = SysGraph(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
        pair=np.array([[0, 1]]),
        energy=-1.5,
    )
    g2 = SysGraph(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.80, 0.0, 0.0]]),
        pair=np.array([[0, 1]]),
        energy=float("nan"),
    )
    db = AseSqliteDB(db_path)
    db.put("k1", g1)

    # Atomic overwrite rollback: failing on item 2 must preserve original k1!
    class _Boom:
        def to_ase(self, **_kw: object) -> object:
            raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        db.put_many(
            [("k1", g2), ("k2", _Boom())],  # type: ignore[list-item]
            overwrite=True,
        )
    assert db.get_graph("k1").energy == pytest.approx(-1.5)

    # NaN energy round-trips faithfully without becoming None.
    db.put("k_nan", g2)
    e_rt = db.get_graph("k_nan").energy
    assert e_rt is not None and np.isnan(e_rt)

    # Multithreaded session() does not raise SQLite check_same_thread error.
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            assert db["k1"].info["energy"] == pytest.approx(-1.5)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with db.session():
        t = threading.Thread(target=_reader)
        t.start()
        t.join()
    assert not errors

    # Second handle sees keys written by first handle (no stale overwrite).
    db2 = AseSqliteDB(db_path)
    db.put("k_ext", g1)
    assert "k_ext" in db2
    assert db2.put("k_ext", g2, overwrite=False) is False
    db.close()
    db2.close()


def test_hdf5_atomic_overwrite_dot_key_and_dirdb_tmp_key_and_migrate(
    tmp_path: Path,
) -> None:
    g1 = SysGraph(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
        pair=np.array([[0, 1]]),
        energy=-2.0,
    )
    g2 = SysGraph(
        numbers=np.array([1, 1]),
        positions=np.array([[0.0, 0.0, 0.0], [0.80, 0.0, 0.0]]),
        pair=np.array([[0, 1]]),
        energy=-3.0,
    )

    # HDF5 rejects "." and preserves old record when overwrite fails.
    h5_path = tmp_path / "test.h5"
    h5 = AseH5DB(h5_path)
    with pytest.raises(ValueError, match="Invalid HDF5 record key"):
        h5.put(".", g1)
    h5.put("k1", g1)

    class _BadH5:
        def to_dict(self) -> dict[str, object]:
            return {"bad": object()}

    with pytest.raises(TypeError):
        h5.put("k1", _BadH5(), overwrite=True)  # type: ignore[arg-type]
    assert h5.get_graph("k1").energy == pytest.approx(-2.0)
    h5.close()

    # DirDB preserves valid keys containing ".tmp." across reopen.
    d_path = tmp_path / "dir_db"
    d1 = DirDB(d_path)
    d1.put("foo.tmp.bar", g1)
    d2 = DirDB(d_path)
    assert "foo.tmp.bar" in d2
    assert d2.get_graph("foo.tmp.bar").energy == pytest.approx(-2.0)

    # Cross-shard-depth probe sees keys written with shard_depth=2.
    d_deep = DirDB(d_path, shard_depth=2)
    d_deep.put("deepkey-1234", g2)
    assert "deepkey-1234" in d2

    # migrate_keys reads SQLite src strictly read-only & cleans WAL/SHM on fail.
    ro_dir = tmp_path / "ro_src"
    ro_dir.mkdir()
    src_db_path = ro_dir / "src.db"
    src_db = AseSqliteDB(src_db_path)
    src_db.put("old1", g1)
    src_db.put("old2", g2)
    src_db.close()
    # Remove any WAL/SHM created at setup, then chmod directory read-only.
    for suf in ("-wal", "-shm"):
        p_sc = Path(f"{src_db_path}{suf}")
        if p_sc.exists():
            p_sc.unlink()
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
    try:
        dst_ok = tmp_path / "migrated.db"
        mapping = migrate_keys(src_db_path, dst_ok, format="sqlite")
        assert len(mapping) == 2
        assert not Path(f"{src_db_path}-wal").exists()

        # Failing migration (position conflict) cleans dst and WAL/SHM files.
        dst_fail = tmp_path / "mig_fail.db"
        with pytest.raises(ValueError, match="positions differ"):
            migrate_keys(
                src_db_path, dst_fail, format="sqlite", check_positions=True
            )
        assert not dst_fail.exists()
        assert not Path(f"{dst_fail}-wal").exists()
        assert not Path(f"{dst_fail}-shm").exists()
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)
