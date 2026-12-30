"""Rewrite a database created by graphatoms < 4 to the current key format."""

import contextlib
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from graphatoms.system import SysGraph

__all__ = ["migrate_keys"]


def migrate_keys(
    src: Path | str,
    dst: Path | str,
    format: str,
    *,
    use_positions_uuid: bool = False,
    parse_bonds: Mapping[str, Any] | None = None,
    key_method: Literal["bliss", "bliss_sparse"] = "bliss",
    shard_depth: int = 1,
    check_positions: bool = False,
) -> dict[str, str]:
    """Copy every record of ``src`` into a new database ``dst``.

    Older versions stored HDF5/SQLite records under the bare WL hash and
    folder/dict records under ``"<formula>-<WL hash>"``. The current key is
    ``"<formula>-<BLISS key>"`` (see ``SysGraph.get_key_for_metadata``), so
    old databases cannot be looked up by the new keys. This streams each old
    record, rebuilds it, and stores it under its new key.

    ``src`` is only read, never modified; ``dst`` must not exist yet. If
    migration fails mid-way, the partially created ``dst`` is removed cleanly.

    Args:
        src: The old database file or folder.
        dst: The new database file or folder. Must not exist.
        format: The database format of both (see ``get_db``).
        use_positions_uuid: Key option for the new database.
        parse_bonds: Bond inference used for records that were stored
            without a bond list (older SQLite files dropped it), e.g.
            ``{"method": "raw"}``. When None, such records keep no bonds.
        key_method: Canonical key method for the destination database.
        shard_depth: Subdirectory sharding depth when ``format`` is folder.
        check_positions: Whether to raise ``ValueError`` if two legacy records
            map to the same new key with differing positions. Defaults to
            ``False`` (keeps the first record).

    Returns:
        Mapping from old key to new key, one entry per old record.
    """
    from graphatoms.system.database import get_db

    if format.lower() == "dict":
        raise ValueError("An in-memory dict database has nothing to migrate.")
    src_path, dst_path = Path(src), Path(dst)
    # Check before opening: opening a missing file would create it.
    if not src_path.exists():
        raise FileNotFoundError(src_path)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("src and dst must be different paths.")
    if dst_path.exists():
        raise FileExistsError(f"{dst_path} already exists.")
    ro_formats = ("sqlite", "hdf5", "h5", "packed_h5", "packed_hdf5")
    old = get_db(
        format=format,
        path=src_path,
        append=True,
        read_only=format.lower() in ro_formats,
    )
    new = get_db(
        format=format,
        path=dst_path,
        append=False,
        use_positions_uuid=use_positions_uuid,
        key_method=key_method,
        shard_depth=shard_depth,
    )
    mapping: dict[str, str] = {}
    try:
        from graphatoms.system.gas import Gas

        for old_key in list(old):
            atoms = old[old_key]
            has_pair = atoms.info.get("pair") is not None
            is_gas = atoms.info.get("sticking") is not None
            target_cls: type[SysGraph] = Gas if is_gas else SysGraph
            value = target_cls.from_ase(
                atoms, parse_bonds=None if has_pair else parse_bonds
            )
            new_key = new.key_of(value)
            mapping[old_key] = new_key
            new.add(value, check_positions=check_positions)
    except BaseException:
        new.close()
        with contextlib.suppress(OSError):
            if dst_path.is_dir():
                shutil.rmtree(dst_path)
            elif dst_path.exists():
                dst_path.unlink()
        # Clean up SQLite WAL/SHM sidecar files left behind on failed migration.
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{dst_path}{suffix}")
            with contextlib.suppress(OSError):
                if sidecar.exists():
                    sidecar.unlink()
        raise
    finally:
        old.close()
        new.close()
    return mapping
