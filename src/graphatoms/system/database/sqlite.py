"""The database class based on ASE's SQLite backend."""

import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import override

import numpy as np
from ase import Atoms
from ase.db.core import now
from ase.db.row import AtomsRow
from ase.db.sqlite import SQLite3Database

from graphatoms.system import SysGraph

from .abc import DatabaseABC


class AseSqliteDB(DatabaseABC):
    """The database class based on ASE's SQLite backend.

    The record key is stored as the row's ``unique_id``. Energetics and the
    bond list are stored in ``key_value_pairs`` / ``data`` so a round trip
    keeps them; missing (None) values are simply not written.
    """

    @override
    def __init__(
        self,
        path: Path,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
    ) -> None:
        """Open or create the database.

        Args:
            path: The ``.db`` file.
            append: If True, open an existing file (created when missing). If
                False, create a new empty file and fail if one already exists.
            use_positions_uuid: Include positions in the record key.
        """
        super().__init__(append=append, use_positions_uuid=use_positions_uuid)
        path = Path(path)
        if not path.name.endswith(".db"):
            raise ValueError(f"The filename must end with .db, got {path}.")
        if not append and path.exists():
            raise FileExistsError(
                f"{path} already exists; pass append=True to add to it."
            )
        self.__path = path
        # `managed_connection` creates the schema on first use. Only the ids
        # are needed here, so query them directly instead of unpacking rows.
        # Enter the database first: on its own, `managed_connection` opens a
        # bare `sqlite3.Connection` whose context manager never closes it.
        with self.__connect() as db, db.managed_connection() as con:
            cur = con.execute("SELECT unique_id FROM systems")
            self.__keys: set[str] = {str(r[0]) for r in cur.fetchall()}

    def __connect(self) -> SQLite3Database:
        return SQLite3Database(self.__path.as_posix())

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
        for k in ("frequencies", "pair"):
            if data.get(k) is not None:
                atoms.info[k] = np.asarray(data[k])
        return atoms

    @override
    def __len__(self) -> int:
        return len(self.__keys)

    @override
    def _contains(self, key: str) -> bool:
        return key in self.__keys

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self.__keys))

    @override
    def __getitem__(self, key: str) -> Atoms:
        if key not in self.__keys:
            raise KeyError(key)
        with self.__connect() as db:
            return self.__row2atoms(db.get(unique_id=key))

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        with self.__connect() as db:
            return {
                str(row.get("unique_id")): self.__row2atoms(row)
                for row in db.select()
            }

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        self._save_many([(key, value)])

    @override
    def _save_many(self, items: list[tuple[str, SysGraph]]) -> None:
        user = os.getenv("USER")
        with self.__connect() as db:
            for key, value in items:
                row = AtomsRow(value.to_ase(exclude_bond_attibutes=True))
                row["user"] = user
                row["unique_id"] = key
                row["ctime"] = now()
                if value.energy is not None:
                    row["energy"] = value.energy
                kv = {} if value.fmax is None else {"fmax0": float(value.fmax)}
                data = {
                    k: v
                    for k, v in (
                        ("frequencies", value.frequencies),
                        ("pair", value.pair),
                    )
                    if v is not None
                }
                db.write(row, data=data, key_value_pairs=kv)
            assert db.connection is not None  # noqa: S101 - type narrowing
            db.connection.commit()
        self.__keys.update(key for key, _ in items)
