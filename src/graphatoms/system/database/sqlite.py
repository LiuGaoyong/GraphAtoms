"""The database class based on ASE's SQLite backend."""

import contextlib
import os
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Literal, TypeVar, override

import numpy as np
from ase import Atoms
from ase.db.core import now
from ase.db.row import AtomsRow
from ase.db.sqlite import SQLite3Database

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
        if not append and path.exists():
            raise FileExistsError(
                f"{path} already exists; pass append=True to add to it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        self.__path = path
        self.__lock = threading.RLock()
        self.__session_db: SQLite3Database | None = None
        self.__session_depth = 0
        with self.__session() as db, db.managed_connection() as con:
            if db.connection is not None:
                db.connection.execute("PRAGMA journal_mode=WAL")
            cur = con.execute("SELECT unique_id FROM systems")
            self.__keys: set[str] = {str(r[0]) for r in cur.fetchall()}

    def __connect(self) -> SQLite3Database:
        return SQLite3Database(self.__path.as_posix())

    @override
    def close(self) -> None:
        """Close any active persistent SQLite session connection."""
        with self.__lock:
            if self.__session_db is not None:
                db_close = self.__session_db
                self.__session_db = None
                self.__session_depth = 0
                db_close.__exit__(None, None, None)

    @contextlib.contextmanager
    def session(self) -> Iterator["AseSqliteDB"]:
        """Keep one SQLite connection open across multiple operations."""
        with self.__lock:
            if self.__session_depth == 0:
                db = self.__connect()
                db.__enter__()
                if db.connection is not None:
                    db.connection.execute("PRAGMA busy_timeout=30000")
                self.__session_db = db
            self.__session_depth += 1
        try:
            yield self
        finally:
            with self.__lock:
                self.__session_depth = max(0, self.__session_depth - 1)
                if self.__session_depth == 0 and self.__session_db is not None:
                    db_close = self.__session_db
                    self.__session_db = None
                    db_close.__exit__(None, None, None)

    @contextlib.contextmanager
    def __session(self):
        if self.__session_db is not None:
            yield self.__session_db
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

    @override
    def __len__(self) -> int:
        with self.__lock:
            return len(self.__keys)

    @override
    def _contains(self, key: str) -> bool:
        with self.__lock:
            return key in self.__keys

    @override
    def __iter__(self) -> Iterator[str]:
        with self.__lock:
            keys = sorted(self.__keys)
        return iter(keys)

    @override
    def __getitem__(self, key: str) -> Atoms:
        with self.__lock:
            if key not in self.__keys:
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
        with self.__lock, self.__session() as db:
            out: dict[str, T_Graph] = {}
            for key in key_list:
                if key not in self.__keys:
                    raise KeyError(key)
                atoms = self.__row2atoms(db.get(unique_id=key))
                out[key] = cls.from_ase(atoms, parse_bonds=None)
            return out

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        with self.__lock, self.__session() as db:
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
        user = os.getenv("USER")
        with self.__lock, self.__session() as db:
            assert db.connection is not None  # noqa: S101 - type narrowing
            try:
                for key, value in items:
                    cur = db.connection.execute(
                        "SELECT id FROM systems WHERE unique_id = ?", (key,)
                    )
                    existing_ids = [int(r[0]) for r in cur.fetchall()]
                    if existing_ids:
                        db.delete(existing_ids)
                    row = AtomsRow(value.to_ase(exclude_bond_attributes=True))
                    row["user"] = user
                    row["unique_id"] = key
                    row["ctime"] = now()
                    if value.energy is not None:
                        row["energy"] = value.energy
                    kv: dict[str, float | int] = {}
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
