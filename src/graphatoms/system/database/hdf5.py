"""The database class based on HDF5 file."""

import contextlib
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, override

import numpy as np
from ase import Atoms

from graphatoms.system import SysGraph

from .abc import DatabaseABC

if TYPE_CHECKING:
    import h5py

T_Graph = TypeVar("T_Graph", bound=SysGraph)

__all__ = ["AseH5DB"]


def _h5py():
    try:
        import h5py
    except ImportError as err:
        raise ImportError(
            "The HDF5 database needs h5py: pip install graphatoms[hdf5]"
        ) from err
    return h5py


def _validate_h5_key(key: str) -> None:
    if not isinstance(key, str) or not key or "/" in key or "\x00" in key:
        raise ValueError(
            f"Invalid HDF5 record key {key!r}: must be a non-empty string "
            "without '/' or NUL characters."
        )


class AseH5DB(DatabaseABC):
    """The database class based on HDF5 file.

    Each record is an HDF5 group named by its key; every field of
    ``SysGraph.to_dict()`` is one dataset inside that group.  Maintains an
    in-memory key set for O(1) membership / length queries and supports
    ``with db.session(mode="r" | "a"):`` to reuse a persistent HDF5 file handle
    across batch reads or writes.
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
        h5py = _h5py()
        super().__init__(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
        path = Path(path)
        if not path.name.endswith(".h5"):
            raise ValueError(f"The filename must end with .h5, got {path}.")
        if not append and path.exists():
            raise FileExistsError(
                f"{path} already exists; pass append=True to add to it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with h5py.File(path, "w", libver="latest"):
                pass
        self.__path = path
        self.__lock = threading.RLock()
        self.__session_file: Any = None
        self.__session_mode: str | None = None
        self.__session_depth = 0
        with self.__open("r") as f:
            self.__keys: set[str] = {str(k) for k in f.keys()}  # noqa: SIM118

    def __open(self, mode: str = "r") -> "h5py.File":
        h5py = _h5py()
        return h5py.File(self.__path, mode, libver="latest")

    @override
    def close(self) -> None:
        """Close any active persistent session handle."""
        with self.__lock:
            if self.__session_file is not None:
                if self.__session_mode == "a":
                    with contextlib.suppress(Exception):
                        self.__session_file.flush()
                self.__session_file.close()
                self.__session_file = None
                self.__session_mode = None
                self.__session_depth = 0

    @contextlib.contextmanager
    def session(self, mode: Literal["r", "a"] = "r") -> Iterator["AseH5DB"]:
        """Keep the HDF5 file open across multiple operations."""
        if mode not in ("r", "a"):
            raise ValueError(f"mode must be 'r' or 'a', got {mode!r}.")
        with self.__lock:
            if self.__session_depth == 0:
                self.__session_file = self.__open(mode)
                self.__session_mode = mode
            elif mode == "a" and self.__session_mode == "r":
                raise ValueError(
                    "Cannot open a write session inside a read-only session."
                )
            self.__session_depth += 1
        try:
            yield self
        finally:
            with self.__lock:
                self.__session_depth = max(0, self.__session_depth - 1)
                if (
                    self.__session_depth == 0
                    and self.__session_file is not None
                ):
                    if self.__session_mode == "a":
                        self.__session_file.flush()
                    self.__session_file.close()
                    self.__session_file = None
                    self.__session_mode = None

    @contextlib.contextmanager
    def _file_handle(self, mode: Literal["r", "a"]) -> Iterator[Any]:
        if self.__session_file is not None:
            if mode == "a" and self.__session_mode == "r":
                raise ValueError(
                    "Cannot write inside a read-only session; use "
                    "session(mode='a')."
                )
            yield self.__session_file
            return
        with self.__open(mode) as f:
            yield f

    @staticmethod
    def __read_group_graph(group: Any, cls: type[T_Graph]) -> T_Graph:
        if not isinstance(group, _h5py().Group):
            raise TypeError(f"Expected an HDF5 group, got {type(group)}.")
        dct = {k: group[k][()] for k in group.keys()}  # type: ignore[index]  # noqa: SIM118
        return cls.from_dict(dct, parse_bonds=None)

    @staticmethod
    def __read_group_atoms(group: Any) -> Atoms:
        if not isinstance(group, _h5py().Group):
            raise TypeError(f"Expected an HDF5 group, got {type(group)}.")
        dct: dict[str, Any] = {
            k: group[k][()]  # type: ignore[index]
            for k in group.keys()  # noqa: SIM118
        }
        atoms = SysGraph.from_dict(dct, parse_bonds=None).to_ase()
        if "symmetry_number" in dct:
            atoms.info["symmetry_number"] = int(dct["symmetry_number"])
        if "spin" in dct:
            atoms.info["spin"] = float(dct["spin"])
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
            data = sorted(self.__keys)
        return iter(data)

    @override
    def get_graph(
        self,
        key: str,
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
    ) -> T_Graph:
        with self.__lock:
            if key not in self.__keys:
                raise KeyError(key)
            with self._file_handle("r") as f:
                if key not in f:
                    raise KeyError(key)
                return self.__read_group_graph(f[key], cls)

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
        with self.__lock, self._file_handle("r") as f:
            out: dict[str, T_Graph] = {}
            for key in key_list:
                if key not in self.__keys or key not in f:
                    raise KeyError(key)
                out[key] = self.__read_group_graph(f[key], cls)
            return out

    @override
    def __getitem__(self, key: str) -> Atoms:
        with self.__lock:
            if key not in self.__keys:
                raise KeyError(key)
            with self._file_handle("r") as f:
                if key not in f:
                    raise KeyError(key)
                return self.__read_group_atoms(f[key])

    @override
    def _check_same(
        self, key: str, value: SysGraph, check_threshold: float
    ) -> None:
        old_pos = self.get_graph(key).positions
        vdiff = value.positions - old_pos
        if not np.all(np.abs(vdiff) < check_threshold):
            raise ValueError(
                f"A record with key {key!r} already exists but its "
                "positions differ from the new value by up to "
                f"{np.max(np.abs(vdiff)):.4f} Angstrom (threshold "
                f"{check_threshold} Angstrom)."
            )

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        with self.__lock, self._file_handle("r") as f:
            return {
                key: self.__read_group_atoms(f[key])
                for key in f.keys()  # noqa: SIM118 - typed as str
            }

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        self._save_many([(key, value)])

    @override
    def _save_many(
        self, items: list[tuple[str, SysGraph]], *, workers: int = 1
    ) -> None:
        for key, _ in items:
            _validate_h5_key(key)
        with self.__lock, self._file_handle("a") as f:
            for key, value in items:
                payload = value.to_dict()
                if key in f:
                    del f[key]
                    self.__keys.discard(key)
                group = f.create_group(key)
                try:
                    for k, v in payload.items():
                        group.create_dataset(k, data=v)
                except BaseException:
                    with contextlib.suppress(Exception):
                        del f[key]
                    raise
                self.__keys.add(key)
            f.flush()
