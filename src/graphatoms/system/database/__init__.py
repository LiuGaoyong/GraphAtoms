"""Storage backends for ``SysGraph`` records."""

from pathlib import Path

from typing import Literal

from .abc import DatabaseABC
from .folder import DirDB
from .hdf5 import AseH5DB
from .memory import DictDB
from .migrate import migrate_keys
from .sqlite import AseSqliteDB

__all__ = [
    "AseH5DB",
    "AseSqliteDB",
    "DatabaseABC",
    "DictDB",
    "DirDB",
    "get_db",
    "migrate_keys",
]

FORMATS = ("dict", "folder", "dir", "directory", "hdf5", "h5", "sqlite")


def get_db(
    format: str = "dict",
    path: Path | str | None = None,
    prefix: str | None = None,
    use_positions_uuid: bool = False,
    append: bool = True,
    *,
    shard_depth: int = 1,
    key_method: Literal["bliss", "bliss_sparse"] = "bliss",
) -> DatabaseABC:
    """Open (or create) a database.

    Args:
        format: One of ``dict``, ``folder``/``dir``/``directory``,
            ``hdf5``/``h5`` or ``sqlite``.
        path: File or folder for the on-disk formats. With ``prefix`` it is
            the parent folder instead.
        prefix: Optional file/folder name inside ``path``.
        use_positions_uuid: Include positions in the record key.
        append: Defaults to True: open existing data and add to it. With
            False a new, empty database is required and an existing file or
            non-empty folder raises instead of being overwritten.
        shard_depth: Subdirectory sharding depth for ``folder``/``dir``
            backends (``0``, ``1`` default, or ``2``).
        key_method: Canonical key method (``"bliss"`` default or
            ``"bliss_sparse"``).

    Raises:
        ValueError: For an unknown ``format`` or a missing ``path``.
    """
    fmt = format.lower()
    if fmt not in FORMATS:
        raise ValueError(
            f"Unknown database format {format!r}; expected one of {FORMATS}."
        )
    if fmt == "dict":
        return DictDB(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
    if path is None:
        raise ValueError(f"A path is required for format {format!r}.")
    path = Path(path)
    if fmt == "sqlite":
        if prefix is not None:
            path = path / f"{prefix}.db"
        return AseSqliteDB(
            path,
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
    if fmt in ("hdf5", "h5"):
        if prefix is not None:
            path = path / f"{prefix}.h5"
        return AseH5DB(
            path,
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
    if prefix is not None:
        path = path / prefix
    return DirDB(
        path,
        append=append,
        use_positions_uuid=use_positions_uuid,
        shard_depth=shard_depth,
        key_method=key_method,
    )
