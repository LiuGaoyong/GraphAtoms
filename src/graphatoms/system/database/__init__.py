"""Storage backends for ``SysGraph`` records (lazily imported)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .abc import DatabaseABC
    from .folder import DirDB
    from .hdf5 import AseH5DB
    from .memory import DictDB
    from .migrate import migrate_keys
    from .sqlite import AseSqliteDB

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AseH5DB": ("graphatoms.system.database.hdf5", "AseH5DB"),
    "AseSqliteDB": ("graphatoms.system.database.sqlite", "AseSqliteDB"),
    "DatabaseABC": ("graphatoms.system.database.abc", "DatabaseABC"),
    "DictDB": ("graphatoms.system.database.memory", "DictDB"),
    "DirDB": ("graphatoms.system.database.folder", "DirDB"),
    "migrate_keys": ("graphatoms.system.database.migrate", "migrate_keys"),
}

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


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def get_db(
    format: str = "dict",
    path: Path | str | None = None,
    prefix: str | None = None,
    use_positions_uuid: bool = False,
    append: bool = True,
    *,
    shard_depth: int = 1,
    key_method: Literal["bliss", "bliss_sparse"] = "bliss",
    read_only: bool = False,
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
        read_only: If ``True`` (supported for ``sqlite`` and ``hdf5``), open
            an existing database strictly read-only without modifying it.

    Raises:
        ValueError: For an unknown ``format`` or a missing ``path``.
    """
    fmt = format.lower()
    if fmt not in FORMATS:
        raise ValueError(
            f"Unknown database format {format!r}; expected one of {FORMATS}."
        )
    if fmt == "dict":
        from .memory import DictDB

        return DictDB(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
    if path is None:
        raise ValueError(f"A path is required for format {format!r}.")
    path = Path(path)
    if fmt == "sqlite":
        from .sqlite import AseSqliteDB

        if prefix is not None:
            path = path / f"{prefix}.db"
        return AseSqliteDB(
            path,
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
            read_only=read_only,
        )
    if fmt in ("hdf5", "h5"):
        from .hdf5 import AseH5DB

        if prefix is not None:
            path = path / f"{prefix}.h5"
        return AseH5DB(
            path,
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
        )
    from .folder import DirDB

    if prefix is not None:
        path = path / prefix
    return DirDB(
        path,
        append=append,
        use_positions_uuid=use_positions_uuid,
        shard_depth=shard_depth,
        key_method=key_method,
    )
