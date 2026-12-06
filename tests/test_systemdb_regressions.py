"""Regression tests for the storage backends and key migration."""

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc111, molecule

from graphatoms.system import SysGraph
from graphatoms.system.database import get_db, migrate_keys

ON_DISK = [("h5", "db.h5"), ("sqlite", "db.db"), ("dir", "db")]
ALL = [("dict", None), *ON_DISK]


def _open(tmp_path: Path, fmt: str, name: str | None, **kw):
    return get_db(
        format=fmt, path=None if name is None else tmp_path / name, **kw
    )


def _sample() -> list[SysGraph]:
    return [
        SysGraph.from_ase(molecule(n), parse_bonds={"method": "raw"})
        for n in ("H2O", "CH4", "C6H6")
    ]


@pytest.mark.parametrize("fmt, name", ALL)
def test_add_is_idempotent_and_keys_match(tmp_path, fmt, name) -> None:
    db = _open(tmp_path, fmt, name)
    values = _sample()
    assert [db.add(v) for v in values] == [True, True, True]
    assert [db.add(v) for v in values] == [False, False, False]
    assert len(db) == 3
    for v in values:
        key = db.key_of(v)
        assert key in db and v in db
        got = SysGraph.from_ase(db[key])
        np.testing.assert_allclose(got.positions, v.positions)
    assert sorted(db) == sorted(db.key_of(v) for v in values)


@pytest.mark.parametrize("fmt, name", ALL)
def test_add_many(tmp_path, fmt, name) -> None:
    db = _open(tmp_path, fmt, name)
    values = _sample()
    assert db.add_many(values + values[:1]) == 3
    assert db.add_many(values) == 0
    assert len(db) == 3


@pytest.mark.parametrize("fmt, name", ON_DISK)
def test_reopen_keeps_records(tmp_path, fmt, name) -> None:
    db = _open(tmp_path, fmt, name)
    db.add_many(_sample())
    again = _open(tmp_path, fmt, name)  # default append=True
    assert len(again) == 3
    assert sorted(again) == sorted(db)


@pytest.mark.parametrize("fmt, name", ON_DISK)
def test_append_false_refuses_existing_data(tmp_path, fmt, name) -> None:
    _open(tmp_path, fmt, name).add_many(_sample())
    with pytest.raises(FileExistsError):
        _open(tmp_path, fmt, name, append=False)
    assert len(_open(tmp_path, fmt, name)) == 3  # nothing was truncated


def test_sqlite_closes_every_connection(tmp_path) -> None:
    # Python 3.13 reports a never-closed sqlite3.Connection as a
    # ResourceWarning when it is collected; the backend must close them all.
    import gc
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        db = _open(tmp_path, "sqlite", "db.db")
        values = _sample()
        db.add_many(values)
        db.add(values[0])
        _ = db[db.key_of(values[0])]
        assert len(db.allthing) == 3
        _ = _open(tmp_path, "sqlite", "db.db")  # reopen
        del db
        gc.collect()
    leaked = [
        w
        for w in caught
        if issubclass(w.category, ResourceWarning)
        and "sqlite3.Connection" in str(w.message)
    ]
    assert leaked == []


def test_unknown_format_raises(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unknown database format"):
        get_db(format="hdf", path=tmp_path / "x.h5")


@pytest.mark.parametrize("fmt, name", ALL)
def test_records_without_energetics(tmp_path, fmt, name) -> None:
    db = _open(tmp_path, fmt, name)
    v = SysGraph.from_ase(molecule("H2O"), parse_bonds={"method": "raw"})
    assert v.energy is None and v.fmax is None and v.frequencies is None
    assert db.add(v)
    back = SysGraph.from_ase(db[db.key_of(v)], parse_bonds=None)
    assert back.nbonds == v.nbonds  # the bond list survives the round trip
    assert back.energy is None


@pytest.mark.parametrize("fmt, name", ALL)
def test_slab_pbc_survives_storage(tmp_path, fmt, name) -> None:
    db = _open(tmp_path, fmt, name)
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    v = SysGraph.from_ase(slab, parse_bonds={"method": "raw"})
    db.add(v)
    assert db[db.key_of(v)].pbc.tolist() == [True, True, False]


def test_key_distinguishes_wl_equivalent_graphs() -> None:
    # Cyclohexane and two cyclopropanes have the same formula and the same
    # 3-round WL hash; the storage key must still tell them apart.
    hexane = SysGraph.from_dict(
        {
            "numbers": [6] * 6,
            "positions": np.eye(6, 3) * np.arange(6)[:, None],
            "pair": [[i, (i + 1) % 6] for i in range(6)],
        }
    )
    two_rings = SysGraph.from_dict(
        {
            "numbers": [6] * 6,
            "positions": np.eye(6, 3) * np.arange(6)[:, None],
            "pair": [[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5]],
        }
    )
    assert hexane.hash == two_rings.hash  # the known WL blind spot
    assert hexane.get_key_for_metadata() != two_rings.get_key_for_metadata()


# --- migration from a database written by the previous release --------------
OLD_SRC = Path("/tmp/ga-orig/src")


@pytest.mark.skipif(
    not (OLD_SRC / "graphatoms").exists(),
    reason="old source tree for the migration test is not available",
)
@pytest.mark.parametrize("fmt, name", ON_DISK)
def test_migrate_from_previous_release(tmp_path, fmt, name) -> None:
    old_path = tmp_path / name
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(OLD_SRC)!r})
        from pathlib import Path
        from ase.build import molecule
        from graphatoms.system import SysGraph
        from graphatoms.system.database import get_db
        db = get_db(format={fmt!r}, path=Path({str(old_path)!r}))
        for n in ("H2O", "CH4", "C6H6"):
            v = SysGraph.from_ase(
                molecule(n), parse_bonds={{"method": "raw"}},
                energy=1.0, fmax=0.01, frequencies=[100.0, 200.0],
            )
            db.add(v)
        print(len(db))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "3"

    new_path = tmp_path / ("new_" + name)
    mapping = migrate_keys(
        old_path, new_path, fmt, parse_bonds={"method": "raw"}
    )
    assert len(mapping) == 3
    new_db = get_db(format=fmt, path=new_path)
    for v in _sample():
        assert v in new_db
        got = SysGraph.from_ase(new_db[new_db.key_of(v)])
        np.testing.assert_allclose(got.positions, v.positions)
        assert got.energy == pytest.approx(1.0)
    assert old_path.exists()  # the source is left untouched
