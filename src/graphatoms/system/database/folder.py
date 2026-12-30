"""The database class based on a folder of ``.npz`` files."""

import contextlib
import os
import sqlite3
import tempfile
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, TypeVar, override

import numpy as np
from ase import Atoms

from graphatoms.system import SysGraph
from graphatoms.system.database.abc import DatabaseABC, _max_coord_diff

T_Graph = TypeVar("T_Graph", bound=SysGraph)

__all__ = ["DirDB"]


def _shard_bucket(token: str) -> str:
    """Return a filesystem-safe 2-character bucket name."""
    cleaned = "".join(ch for ch in token if ch.isalnum())
    if len(cleaned) >= 2:
        return cleaned[:2]
    return (cleaned + "__")[:2]


def _exact_disk_name(path: Path) -> str | None:
    """Return the exact on-disk entry name (case-preserving on APFS/NTFS)."""
    try:
        with os.scandir(path.parent) as it:
            target = path.name
            target_fold = target.casefold()
            matched_fold: str | None = None
            for entry in it:
                name = entry.name
                if name == target:
                    return name
                if matched_fold is None and name.casefold() == target_fold:
                    matched_fold = name
            return matched_fold
    except OSError:
        return None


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
        single_writer: bool = False,
        compress: bool = False,
        use_index: bool = False,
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
            single_writer: Trust in-memory index without fallback disk probes.
            compress: If True, write compressed ``.npz`` files via
                ``np.savez_compressed``.
            use_index: If True, persist a ``.index.sqlite`` manifest inside
                ``path`` so opening large directories skips ``rglob("*.npz")``.
        """
        super().__init__(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
            single_writer=single_writer,
        )
        if shard_depth not in (0, 1, 2):
            raise ValueError(
                f"shard_depth must be 0, 1, or 2; got {shard_depth!r}."
            )
        self.__shard_depth = int(shard_depth)
        self.__compress = bool(compress)
        self.__use_index = bool(use_index)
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
        self.__index_path = self.__path / ".index.sqlite"
        self.__key_paths: dict[str, Path] = {}
        if self.__use_index and self.__index_path.exists():
            self._load_index()
        else:
            self._scan_existing()
            if self.__use_index:
                self._rebuild_index()

    def _index_conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.__index_path.as_posix(), timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute(
            "CREATE TABLE IF NOT EXISTS records ("
            "key TEXT PRIMARY KEY, relpath TEXT NOT NULL)"
        )
        return con

    def _load_index(self) -> None:
        with self.__lock:
            self.__key_paths.clear()
            with contextlib.closing(self._index_conn()) as con:
                cur = con.execute("SELECT key, relpath FROM records")
                for key, rel in cur.fetchall():
                    if _is_safe_key(key):
                        self.__key_paths[str(key)] = self.__path / str(rel)

    def _rebuild_index(self) -> None:
        with self.__lock, contextlib.closing(self._index_conn()) as con:
            con.execute("DELETE FROM records")
            rows = [
                (k, str(p.relative_to(self.__path)))
                for k, p in self.__key_paths.items()
            ]
            if rows:
                con.executemany(
                    "INSERT OR REPLACE INTO records(key, relpath) "
                    "VALUES (?, ?)",
                    rows,
                )
            con.commit()

    def _index_upsert(self, pairs: list[tuple[str, Path]]) -> None:
        if not self.__use_index or not pairs:
            return
        rows = [(k, str(p.relative_to(self.__path))) for k, p in pairs]
        with contextlib.closing(self._index_conn()) as con:
            con.executemany(
                "INSERT OR REPLACE INTO records(key, relpath) VALUES (?, ?)",
                rows,
            )
            con.commit()

    def _index_delete(self, keys: list[str]) -> None:
        if not self.__use_index or not keys:
            return
        with contextlib.closing(self._index_conn()) as con:
            con.executemany(
                "DELETE FROM records WHERE key = ?",
                [(k,) for k in keys],
            )
            con.commit()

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
                # Skip hidden / in-flight atomic_write temp files
                # ('.name.tmp.*') and ignore legacy filenames that fail key
                # safety checks so iter(db) never yields unreadable keys.
                if p.name.startswith(".") or not _is_safe_key(p.stem):
                    continue
                prev = self.__key_paths.get(p.stem)
                if prev is None:
                    self.__key_paths[p.stem] = p
                else:
                    # Prefer the most recently modified copy if a crash left
                    # both a legacy flat file and a sharded file on disk.
                    with contextlib.suppress(OSError):
                        if p.stat().st_mtime_ns >= prev.stat().st_mtime_ns:
                            self.__key_paths[p.stem] = p

    def _path_for_depth(self, key: str, depth: int) -> Path:
        if depth == 0:
            target = self.__path / f"{key}.npz"
        else:
            # Prefer the hex canonical digest part after the first '-' for even
            # distribution across 256 buckets even when formulas share prefix.
            _, _, rest = key.partition("-")
            seed = rest if len(rest) >= 4 else key
            b0 = _shard_bucket(seed[:2])
            if depth == 1:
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

    def _target_path(self, key: str) -> Path:
        self._validate_key(key)
        return self._path_for_depth(key, self.__shard_depth)

    def _resolve_path(self, key: str) -> Path | None:
        if not _is_safe_key(key):
            return None
        with self.__lock:
            p = self.__key_paths.get(key)
        if p is not None:
            if self.single_writer or p.exists():
                return p
            with self.__lock:
                self.__key_paths.pop(key, None)
        if self.single_writer:
            return None
        # Fallback probe across all shard depths (0, 1, 2) in case another
        # process wrote the record using a different shard_depth.
        depths = (
            self.__shard_depth,
            *(d for d in (1, 0, 2) if d != self.__shard_depth),
        )
        for d in depths:
            cand = self._path_for_depth(key, d)
            if cand.exists():
                # Guard against case-insensitive filesystems (e.g. macOS APFS)
                # returning a differently-cased sibling for `cand.exists()`.
                actual_name = _exact_disk_name(cand)
                if actual_name != cand.name:
                    continue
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
    def _contains_many(self, keys: Iterable[str]) -> set[str]:
        if self.single_writer:
            with self.__lock:
                return {k for k in keys if k in self.__key_paths}
        return {k for k in keys if self._resolve_path(k) is not None}

    @override
    def _delete_many(self, keys: list[str]) -> int:
        deleted_keys: list[str] = []
        for k in keys:
            p = self._resolve_path(k)
            if p is None:
                continue
            with contextlib.suppress(FileNotFoundError):
                p.unlink()
            with self.__lock:
                self.__key_paths.pop(k, None)
            deleted_keys.append(k)
        if deleted_keys:
            self._index_delete(deleted_keys)
        return len(deleted_keys)

    @override
    def compact(self) -> None:
        self._scan_existing()
        if self.__use_index:
            self._rebuild_index()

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
        from graphatoms.parallel._exec import _dispatch_parallel_map
        from graphatoms.parallel._builtin import _detect_available_cpus

        n_workers = (
            min(32, _detect_available_cpus() * 2)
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
        with self.__lock:
            keys = sorted(self.__key_paths)
        if len(keys) <= 8:
            return {key: self[key] for key in keys}
        from graphatoms.parallel._exec import _dispatch_parallel_map
        from graphatoms.parallel._builtin import _detect_available_cpus

        n_workers = min(32, _detect_available_cpus() * 2)
        vals = _dispatch_parallel_map(
            self.__getitem__,
            keys,
            backend="thread",
            workers=n_workers,
            worker_threads=None,
        )
        return dict(zip(keys, vals, strict=True))

    def _write_npz_atomic(self, target: Path, value: SysGraph) -> None:
        payload = value.to_dict(
            exclude_none=True,
            exclude_computed_fields=True,
            numpy_convert_to_list=False,
            numpy_ndarray_compatible=True,
        )
        func = np.savez_compressed if self.__compress else np.savez
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.tmp.",
            suffix=".npz",
            dir=target.parent.as_posix(),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with tmp_path.open("wb") as fh:
                func(fh, allow_pickle=False, **payload)
            os.replace(tmp_path, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        self._save_one(key, value, update_index=True)

    def _save_one(
        self, key: str, value: SysGraph, *, update_index: bool
    ) -> Path:
        target = self._target_path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.__lock:
            old_path = self.__key_paths.get(key)
            # Detect case-insensitive filesystem collisions with a distinct key.
            if target.exists():
                actual_name = _exact_disk_name(target)
                if actual_name is not None and actual_name != target.name:
                    raise ValueError(
                        f"Key {key!r} collides case-insensitively with "
                        f"existing file {actual_name!r}."
                    )
        self._write_npz_atomic(target, value)
        # Update in-memory index BEFORE deleting any superseded legacy flat
        # path so concurrent readers never observe a FileNotFoundError window.
        with self.__lock:
            self.__key_paths[key] = target
        if old_path is not None and old_path != target:
            with contextlib.suppress(FileNotFoundError):
                old_path.unlink()
        if update_index:
            self._index_upsert([(key, target)])
        return target

    @override
    def _save_many(
        self, items: list[tuple[str, SysGraph]], *, workers: int = 1
    ) -> None:
        for key, _ in items:
            self._validate_key(key)
        if workers == 1 or len(items) <= 1:
            written = [
                (key, self._save_one(key, value, update_index=False))
                for key, value in items
            ]
            self._index_upsert(written)
            return
        from graphatoms.parallel._exec import _dispatch_parallel_map
        from graphatoms.parallel._builtin import _detect_available_cpus

        n_workers = (
            _detect_available_cpus() if int(workers) <= 0 else int(workers)
        )
        paths = _dispatch_parallel_map(
            lambda kv: self._save_one(kv[0], kv[1], update_index=False),
            items,
            backend="thread",
            workers=n_workers,
            worker_threads=None,
        )
        self._index_upsert(
            [(k, p) for (k, _), p in zip(items, paths, strict=True)]
        )
