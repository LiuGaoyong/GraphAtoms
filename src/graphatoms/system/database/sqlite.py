"""The database class based on ASE's SQLite backend."""

import contextlib
import math
import os
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, TypeVar, override
from urllib.parse import quote

import numpy as np
from ase import Atoms
from ase.db.core import now
from ase.db.row import AtomsRow
from ase.db.sqlite import SQLite3Database, all_tables

from graphatoms.system import SysGraph

from .abc import DatabaseABC

T_Graph = TypeVar("T_Graph", bound=SysGraph)

__all__ = ["AseSqliteDB"]

_DATA_ARRAY_FIELDS = (
    "frequencies",
    "pair",
    "distance",
    "coordination",
    "is_outer",
    "is_core",
    "is_adsorbate",
    "is_fix",
)

_SPECIAL_ENERGY_MAP: dict[str, float] = {
    "special_nan": float("nan"),
    "special_inf": float("inf"),
    "special_ninf": float("-inf"),
}


class _ReadOnlySQLite3Database(SQLite3Database):
    """ASE SQLite3Database wrapper that opens existing files read-only."""

    def _connect(self) -> sqlite3.Connection:
        fname = str(self.filename)
        quoted = quote(fname, safe="/:")
        wal_path = Path(f"{fname}-wal")
        if wal_path.exists():
            uri = f"file:{quoted}?mode=ro"
        else:
            uri = f"file:{quoted}?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=20)

    def _initialize(self, con: sqlite3.Connection) -> None:
        if self.initialized:
            return
        cur = con.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name='systems'"
        )
        if cur.fetchone()[0] == 0:
            raise sqlite3.OperationalError(
                f"Read-only DB {self.filename!r} is missing 'systems' table."
            )
        super()._initialize(con)


class AseSqliteDB(DatabaseABC):
    """The database class based on ASE's SQLite backend.

    The record key is stored as the row's ``unique_id``. Energetics, bond
    attributes, atom tags (``is_outer``, ``is_core``, ``is_adsorbate``,
    ``is_fix``), ``coordination``, ``sticking``, ``symmetry_number``, and
    ``spin`` are stored in ``key_value_pairs`` / ``data`` for lossless round
    trips across all backends.
    """

    @override
    def __init__(
        self,
        path: Path,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
        key_method: Literal["bliss", "bliss_sparse"] = "bliss",
        read_only: bool = False,
    ) -> None:
        """Open or create the database."""
        super().__init__(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
        path = Path(path)
        if not path.name.endswith(".db"):
            raise ValueError(f"The filename must end with .db, got {path}.")
        self.__read_only = bool(read_only)
        if self.__read_only:
            if not path.exists():
                raise FileNotFoundError(path)
        else:
            if not append and path.exists():
                raise FileExistsError(
                    f"{path} already exists; pass append=True to add to it."
                )
            path.parent.mkdir(parents=True, exist_ok=True)
        self.__path = path
        self.__lock = threading.RLock()
        self.__local = threading.local()
        self.__active_sessions: list[SQLite3Database] = []
        with self.__session() as db, db.managed_connection() as con:
            if not self.__read_only and db.connection is not None:
                db.connection.execute("PRAGMA journal_mode=WAL")
            cur = con.execute("SELECT unique_id FROM systems")
            self.__keys: set[str] = {str(r[0]) for r in cur.fetchall()}

    def __connect(self) -> SQLite3Database:
        if self.__read_only:
            return _ReadOnlySQLite3Database(self.__path.as_posix())
        return SQLite3Database(self.__path.as_posix())

    @override
    def close(self) -> None:
        """Close any active persistent SQLite session for this thread."""
        with self.__lock:
            db_local: SQLite3Database | None = getattr(
                self.__local, "session_db", None
            )
            if db_local is not None:
                self.__local.session_db = None
                self.__local.session_depth = 0
                if db_local in self.__active_sessions:
                    self.__active_sessions.remove(db_local)
                db_local.__exit__(None, None, None)

    @contextlib.contextmanager
    def session(self) -> Iterator["AseSqliteDB"]:
        """Keep one per-thread SQLite connection open across operations."""
        depth = int(getattr(self.__local, "session_depth", 0))
        if depth == 0:
            db = self.__connect()
            db.__enter__()
            try:
                if db.connection is not None:
                    db.connection.execute("PRAGMA busy_timeout=30000")
            except BaseException:
                with contextlib.suppress(Exception):
                    db.__exit__(None, None, None)
                raise
            self.__local.session_db = db
            with self.__lock:
                self.__active_sessions.append(db)
        self.__local.session_depth = depth + 1
        try:
            yield self
        finally:
            new_depth = max(
                0, int(getattr(self.__local, "session_depth", 1)) - 1
            )
            self.__local.session_depth = new_depth
            if new_depth == 0:
                db_close: SQLite3Database | None = getattr(
                    self.__local, "session_db", None
                )
                self.__local.session_db = None
                if db_close is not None:
                    with self.__lock:
                        if db_close in self.__active_sessions:
                            self.__active_sessions.remove(db_close)
                    db_close.__exit__(None, None, None)

    @contextlib.contextmanager
    def __session(self) -> Iterator[SQLite3Database]:
        db_local: SQLite3Database | None = getattr(
            self.__local, "session_db", None
        )
        if db_local is not None:
            yield db_local
            return
        with self.__connect() as db:
            if db.connection is not None:
                db.connection.execute("PRAGMA busy_timeout=30000")
            yield db

    @staticmethod
    def __row2atoms(row: AtomsRow) -> Atoms:
        atoms: Atoms = row.toatoms(False)
        atoms.calc = None
        kv = row.key_value_pairs
        data = row.data
        atoms.info["hash"] = row.get("unique_id")
        special_e = kv.get("_energy_special")
        if isinstance(special_e, str) and special_e in _SPECIAL_ENERGY_MAP:
            atoms.info["energy"] = _SPECIAL_ENERGY_MAP[special_e]
        else:
            energy = row.get("energy")
            if energy is not None:
                atoms.info["energy"] = float(energy)
        fmax = kv.get("fmax0")
        if fmax is not None:
            atoms.info["fmax"] = float(fmax)
        sticking = kv.get("sticking")
        if sticking is not None:
            atoms.info["sticking"] = float(sticking)
        symmetry_number = kv.get("symmetry_number")
        if symmetry_number is not None:
            atoms.info["symmetry_number"] = int(symmetry_number)
        spin = kv.get("spin")
        if spin is not None:
            atoms.info["spin"] = float(spin)
        for k in _DATA_ARRAY_FIELDS:
            if data.get(k) is not None:
                atoms.info[k] = np.asarray(data[k])
        return atoms

    def _probe_key_on_disk(self, key: str) -> bool:
        """Check SQLite directly in case another process added ``key``."""
        with self.__session() as db:
            assert db.connection is not None  # noqa: S101
            cur = db.connection.execute(
                "SELECT 1 FROM systems WHERE unique_id = ? LIMIT 1", (key,)
            )
            found = cur.fetchone() is not None
        if found:
            with self.__lock:
                self.__keys.add(key)
        return found

    @override
    def __len__(self) -> int:
        with self.__lock:
            return len(self.__keys)

    @override
    def _contains(self, key: str) -> bool:
        with self.__lock:
            if key in self.__keys:
                return True
        return self._probe_key_on_disk(key)

    @override
    def __iter__(self) -> Iterator[str]:
        with self.__lock:
            keys = sorted(self.__keys)
        return iter(keys)

    @override
    def __getitem__(self, key: str) -> Atoms:
        if not self._contains(key):
            raise KeyError(key)
        with self.__session() as db:
            return self.__row2atoms(db.get(unique_id=key))

    @override
    def get_graph(
        self,
        key: str,
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
    ) -> T_Graph:
        atoms = self[key]
        return cls.from_ase(atoms, parse_bonds=None)

    @override
    def get_many_graphs(
        self,
        keys: Iterable[str],
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
        workers: int = 1,
    ) -> dict[str, T_Graph]:
        key_list = list(keys)
        if not key_list:
            return {}
        with self.__session() as db:
            out: dict[str, T_Graph] = {}
            for key in key_list:
                if not self._contains(key):
                    raise KeyError(key)
                atoms = self.__row2atoms(db.get(unique_id=key))
                out[key] = cls.from_ase(atoms, parse_bonds=None)
            return out

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        with self.__session() as db:
            return {
                str(row.get("unique_id")): self.__row2atoms(row)
                for row in db.select()
            }

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        self._save_many([(key, value)])

    @override
    def _save_many(
        self, items: list[tuple[str, SysGraph]], *, workers: int = 1
    ) -> None:
        if self.__read_only:
            raise PermissionError("Cannot write to a read-only AseSqliteDB.")
        user = os.getenv("USER")
        with self.__lock, self.__session() as db:
            assert db.connection is not None  # noqa: S101 - type narrowing
            table_names = db._get_external_table_names() + all_tables[::-1]
            try:
                for key, value in items:
                    # Keep ASE's managed_connection from auto-committing
                    # mid-batch every 5000 writes.
                    db.change_count = 0
                    cur = db.connection.execute(
                        "SELECT id FROM systems WHERE unique_id = ?", (key,)
                    )
                    existing_ids = [int(r[0]) for r in cur.fetchall()]
                    if existing_ids:
                        # Delete inside the active transaction without calling
                        # db.delete() (which commits immediately + VACUUMs).
                        db._delete(
                            db.connection.cursor(),
                            existing_ids,
                            tables=table_names,
                        )
                    row = AtomsRow(value.to_ase(exclude_bond_attributes=True))
                    row["user"] = user
                    row["unique_id"] = key
                    row["ctime"] = now()
                    kv: dict[str, Any] = {}
                    if value.energy is not None:
                        e_val = float(value.energy)
                        if math.isnan(e_val):
                            kv["_energy_special"] = "special_nan"
                        elif math.isinf(e_val):
                            kv["_energy_special"] = (
                                "special_inf" if e_val > 0 else "special_ninf"
                            )
                        else:
                            row["energy"] = e_val
                    if value.fmax is not None:
                        kv["fmax0"] = float(value.fmax)
                    if value.sticking is not None:
                        kv["sticking"] = float(value.sticking)
                    sym_num = getattr(value, "symmetry_number", None)
                    if sym_num is not None:
                        kv["symmetry_number"] = int(sym_num)
                    spin_val = getattr(value, "spin", None)
                    if spin_val is not None:
                        kv["spin"] = float(spin_val)
                    data = {
                        k: getattr(value, k)
                        for k in _DATA_ARRAY_FIELDS
                        if getattr(value, k) is not None
                    }
                    db.write(row, data=data, key_value_pairs=kv)
                db.connection.commit()
            except BaseException:
                with contextlib.suppress(Exception):
                    db.connection.rollback()
                raise
            self.__keys.update(key for key, _ in items)
