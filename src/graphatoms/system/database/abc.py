from abc import abstractmethod
from collections.abc import Iterable, Mapping
from typing import override

import numpy as np
from ase import Atoms

from graphatoms.system import SysGraph


class DatabaseABC(Mapping[str, Atoms]):
    """Read-mostly mapping from record key to ``ase.Atoms``.

    Keys come from ``SysGraph.get_key_for_metadata``, so the same structure
    always maps to the same key in every backend. Records are added with
    :meth:`add` / :meth:`add_many` and are never overwritten or removed.
    """

    @abstractmethod
    @override
    def __init__(
        self,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
    ) -> None:
        """Initialize the database."""
        self.use_positions_uuid = bool(use_positions_uuid)

    def key_of(self, value: SysGraph) -> str:
        """Return the key under which ``value`` is (or would be) stored."""
        return value.get_key_for_metadata(self.use_positions_uuid)

    @override
    def __contains__(self, key: object) -> bool:
        if isinstance(key, SysGraph):
            key = self.key_of(key)
        if not isinstance(key, str):
            raise TypeError(
                f"The key must be a string or a SysGraph, got {type(key)}."
            )
        return self._contains(key)

    @abstractmethod
    def _contains(self, key: str) -> bool: ...
    @property
    @abstractmethod
    def allthing(self) -> Mapping[str, Atoms]: ...
    @abstractmethod
    def _save(self, key: str, value: SysGraph) -> None:
        """Store ``value`` under ``key``; ``key`` is new."""

    def _save_many(self, items: list[tuple[str, SysGraph]]) -> None:
        """Store several new records; backends may batch this."""
        for key, value in items:
            self._save(key, value)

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
    ) -> int:
        """Add several values in one batch; return how many were stored.

        Duplicates (in the database or within ``values``) are skipped and
        checked as in :meth:`add`.
        """
        new: dict[str, SysGraph] = {}
        for value in values:
            key = self.key_of(value)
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
            self._save_many(list(new.items()))
        return len(new)
