import contextlib
import threading
from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Literal, Self, TypeVar, override

import numpy as np
from ase import Atoms

from graphatoms.system import SysGraph

T_Graph = TypeVar("T_Graph", bound=SysGraph)

__all__ = ["DatabaseABC"]


def _format_positions_uuid(positions: np.ndarray) -> str:
    """Hash rounded positions with canonicalized ``+0.0`` (never ``-0.00``)."""
    from graphatoms.utils.bytestool import hash_string

    geometry = np.asarray(positions, dtype=float)
    # Values rounding to 0.00 with negative sign must hash identically to +0.00.
    clean = np.where(np.abs(geometry) < 5e-3, 0.0, geometry)
    pos_str = "".join(
        f"{x:20.2f}{y:20.2f}{z:20.2f} \n" for x, y, z in clean.tolist()
    )
    return hash_string(pos_str)


def _key_for_record(args: tuple[SysGraph, bool, str]) -> str:
    """Top-level picklable worker: metadata key of one record."""
    value, use_positions_uuid, key_method = args
    if key_method == "bliss":
        return value.get_key_for_metadata(use_positions_uuid)
    from graphatoms.system.gas import Gas

    base = f"{value.formula}-{value.get_canonical_key(key_method)}"
    if not use_positions_uuid or isinstance(value, Gas):
        return base
    return f"{base}-{_format_positions_uuid(value.positions)}"


def _key_for_topology(
    args: tuple[np.ndarray, np.ndarray | None, np.ndarray | None, str],
) -> str:
    """Compute ``<formula>-<canonical>`` without pickling positions/tags."""
    from ase.symbols import Symbols

    from graphatoms.system.bonds import BondGraph

    numbers, pair, coordination, key_method = args
    bg = BondGraph(numbers=numbers, pair=pair, coordination=coordination)
    fml = Symbols(numbers).get_chemical_formula("metal")
    return f"{fml}-{bg.get_canonical_key(key_method)}"


class DatabaseABC(Mapping[str, Atoms]):
    """Read-mostly mapping from record key to ``ase.Atoms`` / ``SysGraph``.

    Keys come from ``SysGraph.get_key_for_metadata`` (or ``bliss_sparse`` when
    ``key_method="bliss_sparse"``), so the same structure always maps to the
    same key in every backend. Records are added with :meth:`add` /
    :meth:`add_many` (non-overwriting) or stored directly under an explicit key
    via :meth:`put` / :meth:`put_many` (with optional ``overwrite=True``).
    """

    @abstractmethod
    @override
    def __init__(
        self,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
        key_method: Literal["bliss", "bliss_sparse"] = "bliss",
    ) -> None:
        """Initialize the database."""
        if key_method not in ("bliss", "bliss_sparse"):
            raise ValueError(
                "key_method must be 'bliss' or 'bliss_sparse', "
                f"got {key_method!r}."
            )
        self.use_positions_uuid = bool(use_positions_uuid)
        self.key_method: Literal["bliss", "bliss_sparse"] = key_method
        self._op_lock = threading.RLock()

    def close(self) -> None:
        """Close any open session handle (no-op for stateless backends)."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def session(self, *args: Any, **kwargs: Any) -> Iterator[Self]:
        """Optional batch session context manager (no-op by default)."""
        del args, kwargs
        yield self

    def key_of(self, value: SysGraph) -> str:
        """Return the key under which ``value`` is (or would be) stored."""
        if self.key_method == "bliss":
            return value.get_key_for_metadata(self.use_positions_uuid)
        return _key_for_record(
            (value, self.use_positions_uuid, self.key_method)
        )

    @override
    def __contains__(self, key: object) -> bool:
        if isinstance(key, SysGraph):
            key = self.key_of(key)
        if not isinstance(key, str):
            return False
        return self._contains(key)

    @abstractmethod
    def _contains(self, key: str) -> bool: ...
    @property
    @abstractmethod
    def allthing(self) -> Mapping[str, Atoms]: ...
    @abstractmethod
    def _save(self, key: str, value: SysGraph) -> None:
        """Store ``value`` under ``key``, replacing any existing record."""

    def _save_many(
        self, items: list[tuple[str, SysGraph]], *, workers: int = 1
    ) -> None:
        """Store several records, replacing existing keys when present."""
        for key, value in items:
            self._save(key, value)

    def put(
        self,
        key: str,
        value: SysGraph,
        *,
        overwrite: bool = False,
    ) -> bool:
        """Store ``value`` directly under a precomputed ``key``.

        Useful when copying or merging records whose canonical keys were
        already computed in a compatible database.

        Args:
            key: Record key string.
            value: The :class:`SysGraph` to store.
            overwrite: When False (default), skip writing if ``key`` already
                exists and return False. When True, replace any existing
                record atomically.

        Returns:
            bool: True if written, False if already present and skipped.
        """
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string.")
        with self._op_lock:
            if not overwrite and self._contains(key):
                return False
            self._save(key, value)
            return True

    def put_many(
        self,
        items: Iterable[tuple[str, SysGraph]],
        *,
        overwrite: bool = False,
        workers: int = 1,
    ) -> int:
        """Store multiple ``(key, value)`` pairs under precomputed keys.

        Args:
            items: Iterable of ``(key, value)`` pairs.
            overwrite: When False (default), skip keys already present. When
                True, replace existing records for those keys.
            workers: Worker threads forwarded to ``_save_many``.

        Returns:
            int: Number of records written.
        """
        item_list = list(items)
        with self._op_lock:
            to_write: dict[str, SysGraph] = {}
            for key, value in item_list:
                if not isinstance(key, str) or not key:
                    raise ValueError("key must be a non-empty string.")
                if not overwrite and (key in to_write or self._contains(key)):
                    continue
                to_write[key] = value
            if not to_write:
                return 0
            self._save_many(list(to_write.items()), workers=workers)
            return len(to_write)

    def get_graph(
        self,
        key: str,
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
    ) -> T_Graph:
        """Read ``key`` directly as a :class:`SysGraph` (or subclass)."""
        atoms = self[key]
        return cls.from_ase(atoms, parse_bonds=None)

    def get_many_graphs(
        self,
        keys: Iterable[str],
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
        workers: int = 1,
    ) -> dict[str, T_Graph]:
        """Read multiple records as ``SysGraph`` instances keyed by key."""
        return {k: self.get_graph(k, cls=cls) for k in keys}

    def _check_same(
        self, key: str, value: SysGraph, check_threshold: float
    ) -> None:
        old_value = self[key]
        vdiff = value.positions - old_value.positions
        if not np.all(np.abs(vdiff) < check_threshold):
            raise ValueError(
                f"A record with key {key!r} already exists but its "
                "positions differ from the new value by up to "
                f"{np.max(np.abs(vdiff)):.4f} Angstrom (threshold "
                f"{check_threshold} Angstrom)."
            )

    def add(
        self,
        value: SysGraph,
        check_positions: bool = True,
        check_threshold: float = 0.05,  # Angstrom
    ) -> bool:
        """Add a value; return True if stored, False if already present.

        Args:
            value: The structure to store.
            check_positions: When the key already exists, check that the
                stored positions match ``value`` and raise ``ValueError``
                otherwise.
            check_threshold: Per-coordinate tolerance in Angstrom.
        """
        key = self.key_of(value)
        with self._op_lock:
            if self._contains(key):
                if check_positions:
                    self._check_same(key, value, check_threshold)
                return False
            self._save(key, value)
            return True

    def add_many(
        self,
        values: Iterable[SysGraph],
        check_positions: bool = True,
        check_threshold: float = 0.05,  # Angstrom
        *,
        workers: int = 1,
    ) -> int:
        """Add several values in one batch; return how many were stored."""
        vals = list(values)
        if workers == 1 or len(vals) <= 1:
            keys = [self.key_of(value) for value in vals]
        else:
            from graphatoms.parallel._exec import (
                _dispatch_parallel_map as _parallel_map,
            )

            if not self.use_positions_uuid:
                keys = _parallel_map(
                    _key_for_topology,
                    [
                        (
                            value.numbers,
                            value.pair,
                            value.coordination,
                            self.key_method,
                        )
                        for value in vals
                    ],
                    workers=workers,
                    backend="process",
                    worker_threads=1,
                    mp_context="spawn",
                )
            else:
                keys = _parallel_map(
                    _key_for_record,
                    [(value, True, self.key_method) for value in vals],
                    workers=workers,
                    backend="process",
                    worker_threads=1,
                    mp_context="spawn",
                )
        with self._op_lock:
            new: dict[str, SysGraph] = {}
            for key, value in zip(keys, vals, strict=True):
                if key in new:
                    if check_positions:
                        vdiff = value.positions - new[key].positions
                        if not np.all(np.abs(vdiff) < check_threshold):
                            raise ValueError(
                                f"Two values share key {key!r} but their "
                                "positions differ."
                            )
                elif self._contains(key):
                    if check_positions:
                        self._check_same(key, value, check_threshold)
                else:
                    new[key] = value
            if new:
                self._save_many(list(new.items()), workers=workers)
            return len(new)
