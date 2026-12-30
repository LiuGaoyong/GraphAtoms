"""The database class based on HDF5 file."""

import contextlib
import os
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, override

import numpy as np
from ase import Atoms

from graphatoms.system import SysGraph

from .abc import DatabaseABC, _max_coord_diff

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
    if (
        not isinstance(key, str)
        or not key
        or key in (".", "..")
        or "/" in key
        or "\x00" in key
    ):
        raise ValueError(
            f"Invalid HDF5 record key {key!r}: must be a non-empty string "
            "other than '.'/'..' without '/' or NUL characters."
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
        single_writer: bool = False,
        compression: str | None = None,
        compression_opts: int | None = None,
        read_only: bool = False,
    ) -> None:
        """Open or create the database.

        With ``read_only=True`` the file must already exist, is never created
        or modified, and every write operation raises ``PermissionError``.
        """
        h5py = _h5py()
        super().__init__(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
            single_writer=single_writer,
        )
        path = Path(path)
        if not path.name.endswith(".h5"):
            raise ValueError(f"The filename must end with .h5, got {path}.")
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
            if not path.exists():
                with h5py.File(
                    path,
                    "w",
                    libver="latest",
                    fs_strategy="fsm",
                    fs_persist=True,
                ):
                    pass
        self.__path = path
        self.__compression = compression
        self.__compression_opts = compression_opts
        self.__lock = threading.RLock()
        self.__local = threading.local()
        self.__active_sessions = 0
        self.__file_sig: tuple[int, int, int, int] | None = None
        self.__keys: set[str] = set()
        self._load_keys()

    def _stat_sig(self) -> tuple[int, int, int, int] | None:
        try:
            st = os.stat(self.__path)
        except OSError:
            return None
        return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)

    def _load_keys(self) -> None:
        with self.__open("r") as f:
            self.__keys = {str(k) for k in f.keys()}  # noqa: SIM118
        self.__file_sig = self._stat_sig()

    def _ensure_fresh_keys(self) -> None:
        """Reload keys if the file changed externally (one ``os.stat`` call).

        Skipped for ``single_writer=True``, which trusts the in-memory cache.
        """
        if self.single_writer:
            return
        if getattr(self.__local, "session_file", None) is not None:
            return
        sig = self._stat_sig()
        if sig != self.__file_sig:
            self._load_keys()

    def __open(self, mode: str = "r") -> "h5py.File":
        h5py = _h5py()
        return h5py.File(self.__path, mode, libver="latest")

    @override
    def close(self) -> None:
        """Close any active persistent session handle for this thread."""
        with self.__lock:
            fh = getattr(self.__local, "session_file", None)
            mode = getattr(self.__local, "session_mode", None)
            if fh is not None:
                if mode == "a":
                    with contextlib.suppress(Exception):
                        fh.flush()
                fh.close()
                self.__local.session_file = None
                self.__local.session_mode = None
                self.__local.session_depth = 0
                self.__active_sessions = max(0, self.__active_sessions - 1)
                if mode == "a":
                    self.__file_sig = self._stat_sig()

    @contextlib.contextmanager
    def session(self, mode: Literal["r", "a"] = "r") -> Iterator["AseH5DB"]:
        """Keep the HDF5 file open across multiple operations (per-thread)."""
        if mode not in ("r", "a"):
            raise ValueError(f"mode must be 'r' or 'a', got {mode!r}.")
        if mode == "a" and self.__read_only:
            raise PermissionError("Cannot open write session on read-only DB.")
        depth = int(getattr(self.__local, "session_depth", 0))
        cur_mode = getattr(self.__local, "session_mode", None)
        if depth == 0:
            with self.__lock:
                self._ensure_fresh_keys()
                self.__local.session_file = self.__open(mode)
                self.__local.session_mode = mode
                self.__active_sessions += 1
        elif mode == "a" and cur_mode == "r":
            raise ValueError(
                "Cannot open a write session inside a read-only session."
            )
        self.__local.session_depth = depth + 1
        try:
            yield self
        finally:
            new_depth = max(
                0, int(getattr(self.__local, "session_depth", 1)) - 1
            )
            self.__local.session_depth = new_depth
            if new_depth == 0:
                with self.__lock:
                    fh = getattr(self.__local, "session_file", None)
                    m_prev = getattr(self.__local, "session_mode", None)
                    if fh is not None:
                        if m_prev == "a":
                            fh.flush()
                        fh.close()
                        self.__local.session_file = None
                        self.__local.session_mode = None
                        self.__active_sessions = max(
                            0, self.__active_sessions - 1
                        )
                        if m_prev == "a":
                            self.__file_sig = self._stat_sig()

    @contextlib.contextmanager
    def _batch_session(self, *, write: bool = False) -> Iterator["AseH5DB"]:
        with self.session(mode="a" if write else "r"):
            yield self

    @contextlib.contextmanager
    def _file_handle(self, mode: Literal["r", "a"]) -> Iterator[Any]:
        if mode == "a" and self.__read_only:
            raise PermissionError("Cannot write to a read-only AseH5DB.")
        fh = getattr(self.__local, "session_file", None)
        cur_mode = getattr(self.__local, "session_mode", None)
        if fh is not None:
            if mode == "a" and cur_mode == "r":
                raise ValueError(
                    "Cannot write inside a read-only session; use "
                    "session(mode='a')."
                )
            yield fh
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
            self._ensure_fresh_keys()
            return len(self.__keys)

    @override
    def _contains(self, key: str) -> bool:
        with self.__lock:
            self._ensure_fresh_keys()
            if key in self.__keys:
                return True
            if self.single_writer:
                return False
            if key in (".", "..") or "/" in key or "\x00" in key or not key:
                return False
            with self._file_handle("r") as f:
                if key in f:
                    self.__keys.add(key)
                    return True
            return False

    @override
    def _contains_many(self, keys: Iterable[str]) -> set[str]:
        key_list = list(dict.fromkeys(keys))
        if not key_list:
            return set()
        with self.__lock:
            self._ensure_fresh_keys()
            found = {k for k in key_list if k in self.__keys}
            if self.single_writer or len(found) == len(key_list):
                return found
            missing = [
                k
                for k in key_list
                if k not in found
                and k
                and k not in (".", "..")
                and "/" not in k
                and "\x00" not in k
            ]
            if not missing:
                return found
            with self._file_handle("r") as f:
                for k in missing:
                    if k in f:
                        self.__keys.add(k)
                        found.add(k)
            return found

    @override
    def _delete_many(self, keys: list[str]) -> int:
        deleted = 0
        with self.__lock:
            self._ensure_fresh_keys()
            with self._file_handle("a") as f:
                for k in keys:
                    self.__keys.discard(k)
                    if (
                        k
                        and k not in (".", "..")
                        and "/" not in k
                        and "\x00" not in k
                        and k in f
                    ):
                        del f[k]
                        deleted += 1
                if deleted:
                    f.flush()
            if deleted:
                self.__file_sig = self._stat_sig()
        return deleted

    @override
    def compact(self) -> None:
        if self.__read_only:
            raise PermissionError("Cannot compact a read-only AseH5DB.")
        h5py = _h5py()
        with self.__lock:
            if (
                self.__active_sessions > 0
                or getattr(self.__local, "session_file", None) is not None
            ):
                raise RuntimeError(
                    "Close active AseH5DB.session() before calling compact()."
                )
            tmp_path = self.__path.with_name(
                f".{self.__path.name}.compact.{uuid.uuid4().hex}.h5"
            )
            try:
                with (
                    self.__open("r") as src,
                    h5py.File(
                        tmp_path,
                        "w",
                        libver="latest",
                        fs_strategy="fsm",
                        fs_persist=True,
                    ) as dst,
                ):
                    for key in src.keys():  # noqa: SIM118
                        src.copy(key, dst)
                os.replace(tmp_path, self.__path)
                self._load_keys()
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise

    @override
    def __iter__(self) -> Iterator[str]:
        with self.__lock:
            self._ensure_fresh_keys()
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
            if not self._contains(key):
                raise KeyError(key)
            with self._file_handle("r") as f:
                if key not in f:
                    self.__keys.discard(key)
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
        with self.__lock:
            self._ensure_fresh_keys()
            with self._file_handle("r") as f:
                out: dict[str, T_Graph] = {}
                for key in key_list:
                    if key not in f:
                        self.__keys.discard(key)
                        raise KeyError(key)
                    self.__keys.add(key)
                    out[key] = self.__read_group_graph(f[key], cls)
                return out

    @override
    def __getitem__(self, key: str) -> Atoms:
        with self.__lock:
            if not self._contains(key):
                raise KeyError(key)
            with self._file_handle("r") as f:
                if key not in f:
                    self.__keys.discard(key)
                    raise KeyError(key)
                return self.__read_group_atoms(f[key])

    @override
    def _check_same(
        self, key: str, value: SysGraph, check_threshold: float
    ) -> None:
        old_pos = self.get_graph(key).positions
        max_diff = _max_coord_diff(value, old_pos)
        if not (max_diff < check_threshold):
            raise ValueError(
                f"A record with key {key!r} already exists but its "
                "positions differ from the new value by up to "
                f"{max_diff:.4f} Angstrom (threshold "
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
        # Stage every record in temporary groups first so a failure on item i
        # never destroys an existing record or leaves partial writes committed.
        with self.__lock, self._file_handle("a") as f:
            staged: list[tuple[str, str]] = []
            try:
                for key, value in items:
                    payload = value.to_dict()
                    tmp_name = f"__ga_tmp_{uuid.uuid4().hex}"
                    group = f.create_group(tmp_name)
                    staged.append((key, tmp_name))
                    for k, v in payload.items():
                        arr_v = np.asarray(v)
                        if (
                            self.__compression is not None
                            and arr_v.ndim > 0
                            and arr_v.size > 0
                        ):
                            ds_kw: dict[str, Any] = {
                                "compression": self.__compression
                            }
                            if self.__compression_opts is not None:
                                ds_kw["compression_opts"] = (
                                    self.__compression_opts
                                )
                            group.create_dataset(k, data=v, **ds_kw)
                        else:
                            group.create_dataset(k, data=v)
            except BaseException:
                for _, tmp_name in staged:
                    with contextlib.suppress(Exception):
                        if tmp_name in f:
                            del f[tmp_name]
                raise
            # All payloads are written cleanly; swap staged groups into place.
            for key, tmp_name in staged:
                if key in f:
                    del f[key]
                f.move(tmp_name, key)
                self.__keys.add(key)
            f.flush()
            self.__file_sig = self._stat_sig()
