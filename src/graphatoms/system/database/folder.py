"""The database class based on a folder of ``.npz`` files."""

import contextlib
import os
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, TypeVar, override

import numpy as np
from ase import Atoms

from graphatoms.system import SysGraph
from graphatoms.system.database.abc import DatabaseABC

T_Graph = TypeVar("T_Graph", bound=SysGraph)

__all__ = ["DirDB"]


def _shard_bucket(token: str) -> str:
    """Return a filesystem-safe 2-character bucket name."""
    cleaned = "".join(ch for ch in token if ch.isalnum())
    if len(cleaned) >= 2:
        return cleaned[:2]
    return (cleaned + "__")[:2]


def _is_safe_key(key: object) -> bool:
    """Return True when ``key`` is a single safe filename stem."""
    if not isinstance(key, str) or not key:
        return False
    return not (
        "/" in key
        or "\\" in key
        or "\x00" in key
        or key.startswith(".")
        or ".." in key
        or len(key.encode("utf-8")) > 240
    )


class DirDB(DatabaseABC):
    """Folder-backed database storing one ``.npz`` per record.

    Supports optional prefix sharding (``shard_depth=1`` default writes
    ``<key[:2]>/<key>.npz`` to avoid single-directory metadata contention on
    HPC filesystems) while transparently reading legacy flat ``<key>.npz``
    directories.  Maintains an in-memory key-to-path index so ``key in db``
    and ``len(db)`` run in O(1) time.
    """

    @override
    def __init__(
        self,
        path: Path,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
        shard_depth: int = 1,
        key_method: Literal["bliss", "bliss_sparse"] = "bliss",
    ) -> None:
        """Open or create the folder.

        Args:
            path: The folder.
            append: If False, the folder must not exist or must be empty.
            use_positions_uuid: Include positions in the record key.
            shard_depth: Subdirectory sharding depth: ``0`` (flat), ``1``
                (256-bucket ``<b0>/<key>.npz``, default), or ``2``
                (``<b0>/<b1>/<key>.npz``).
            key_method: Canonical key method (``"bliss"`` or
                ``"bliss_sparse"``).
        """
        super().__init__(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
        if shard_depth not in (0, 1, 2):
            raise ValueError(
                f"shard_depth must be 0, 1, or 2; got {shard_depth!r}."
            )
        self.__shard_depth = int(shard_depth)
        self.__path = Path(path)
        self.__lock = threading.RLock()
        if self.__path.exists():
            if self.__path.is_file():
                raise FileExistsError(
                    f"{self.__path} already exists as a regular file."
                )
            if not append and any(self.__path.iterdir()):
                raise FileExistsError(
                    f"The directory {self.__path} already exists and is not "
                    "empty; pass append=True to add to it."
                )
        self.__path.mkdir(parents=True, exist_ok=True)
        self.__root_resolved = self.__path.resolve()
        self.__key_paths: dict[str, Path] = {}
        self._scan_existing()

    def _validate_key(self, key: str) -> None:
        if not _is_safe_key(key):
            raise ValueError(
                f"Invalid DirDB key {key!r}: keys must be non-empty single "
                "filename tokens without '/', '\\\\', '..', leading '.', or "
                "NUL characters (<= 240 UTF-8 bytes)."
            )

    def _scan_existing(self) -> None:
        """Index both legacy flat ``*.npz`` and sharded ``*/*.npz`` files."""
        with self.__lock:
            self.__key_paths.clear()
            for p in self.__path.rglob("*.npz"):
                # Skip hidden or in-flight atomic_write temp files.
                if p.name.startswith(".") or ".tmp." in p.name:
                    continue
                self.__key_paths[p.stem] = p

    def _target_path(self, key: str) -> Path:
        self._validate_key(key)
        if self.__shard_depth == 0:
            target = self.__path / f"{key}.npz"
        else:
            # Prefer the hex canonical digest part after the first '-' for even
            # distribution across 256 buckets even when formulas share prefix.
            _, _, rest = key.partition("-")
            seed = rest if len(rest) >= 4 else key
            b0 = _shard_bucket(seed[:2])
            if self.__shard_depth == 1:
                target = self.__path / b0 / f"{key}.npz"
            else:
                b1 = _shard_bucket(seed[2:4])
                target = self.__path / b0 / b1 / f"{key}.npz"
        if not target.resolve().is_relative_to(self.__root_resolved):
            raise ValueError(
                f"Key {key!r} resolves outside database directory "
                f"{self.__path}."
            )
        return target

    def _resolve_path(self, key: str) -> Path | None:
        if not _is_safe_key(key):
            return None
        with self.__lock:
            p = self.__key_paths.get(key)
        if p is not None:
            if p.exists():
                return p
            with self.__lock:
                self.__key_paths.pop(key, None)
        # Fallback probe in case another process added the record.
        for cand in (self._target_path(key), self.__path / f"{key}.npz"):
            if cand.exists():
                with self.__lock:
                    self.__key_paths[key] = cand
                return cand
        return None

    @override
    def __len__(self) -> int:
        with self.__lock:
            return len(self.__key_paths)

    @override
    def _contains(self, key: str) -> bool:
        return self._resolve_path(key) is not None

    @override
    def __iter__(self) -> Iterator[str]:
        with self.__lock:
            keys = sorted(self.__key_paths)
        return iter(keys)

    @override
    def get_graph(
        self,
        key: str,
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
    ) -> T_Graph:
        p = self._resolve_path(key)
        if p is None:
            raise KeyError(key)
        return cls.read_npz(p)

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
        if workers == 1 or len(key_list) <= 4:
            return {k: self.get_graph(k, cls=cls) for k in key_list}
        from graphatoms._exec import _dispatch_parallel_map

        n_workers = (
            min(32, (os.cpu_count() or 1) * 2)
            if int(workers) <= 0
            else int(workers)
        )
        vals = _dispatch_parallel_map(
            lambda k: self.get_graph(k, cls=cls),
            key_list,
            backend="thread",
            workers=n_workers,
            worker_threads=None,
        )
        return dict(zip(key_list, vals, strict=True))

    @override
    def __getitem__(self, key: str) -> Atoms:
        p = self._resolve_path(key)
        if p is None:
            raise KeyError(key)
        with np.load(p, allow_pickle=False) as raw:
            dct: dict[str, Any] = {
                k: raw[k].item() if raw[k].ndim == 0 else raw[k]
                for k in raw.files
            }
        atoms = SysGraph.from_dict(dct, parse_bonds=None).to_ase()
        if "symmetry_number" in dct:
            atoms.info["symmetry_number"] = int(dct["symmetry_number"])
        if "spin" in dct:
            atoms.info["spin"] = float(dct["spin"])
        return atoms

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
        with self.__lock:
            keys = sorted(self.__key_paths)
        if len(keys) <= 8:
            return {key: self[key] for key in keys}
        from graphatoms._exec import _dispatch_parallel_map

        n_workers = min(32, (os.cpu_count() or 1) * 2)
        vals = _dispatch_parallel_map(
            self.__getitem__,
            keys,
            backend="thread",
            workers=n_workers,
            worker_threads=None,
        )
        return dict(zip(keys, vals, strict=True))

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        target = self._target_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.__lock:
            old_path = self.__key_paths.get(key)
        value.write_npz(target)
        if old_path is not None and old_path != target:
            with contextlib.suppress(FileNotFoundError):
                old_path.unlink()
        with self.__lock:
            self.__key_paths[key] = target

    @override
    def _save_many(
        self, items: list[tuple[str, SysGraph]], *, workers: int = 1
    ) -> None:
        for key, _ in items:
            self._validate_key(key)
        if workers == 1 or len(items) <= 1:
            for key, value in items:
                self._save(key, value)
            return
        from graphatoms._exec import _dispatch_parallel_map

        n_workers = os.cpu_count() or 1 if int(workers) <= 0 else int(workers)
        _dispatch_parallel_map(
            lambda kv: self._save(kv[0], kv[1]),
            items,
            backend="thread",
            workers=n_workers,
            worker_threads=None,
        )
