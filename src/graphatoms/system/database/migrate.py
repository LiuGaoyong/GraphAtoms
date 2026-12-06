"""Rewrite a database created by graphatoms < 4 to the current key format."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from graphatoms.system import SysGraph


def migrate_keys(
    src: Path | str,
    dst: Path | str,
    format: str,
    *,
    use_positions_uuid: bool = False,
    parse_bonds: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Copy every record of ``src`` into a new database ``dst``.

    Older versions stored HDF5/SQLite records under the bare WL hash and
    folder/dict records under ``"<formula>-<WL hash>"``. The current key is
    ``"<formula>-<BLISS key>"`` (see ``SysGraph.get_key_for_metadata``), so
    old databases cannot be looked up by the new keys. This reads each old
    record, rebuilds it, and stores it under its new key.

    ``src`` is only read, never modified; ``dst`` must not exist yet.

    Args:
        src: The old database file or folder.
        dst: The new database file or folder. Must not exist.
        format: The database format of both (see ``get_db``).
        use_positions_uuid: Key option for the new database.
        parse_bonds: Bond inference used for records that were stored
            without a bond list (older SQLite files dropped it), e.g.
            ``{"method": "raw"}``. When None, such records keep no bonds.

    Returns:
        Mapping from old key to new key, one entry per old record.

    Note:
        Old WL keys could collide for different structures; when that
        happened the old ``add`` kept only the first one, and that lost
        record cannot be recovered here.
    """
    from graphatoms.system.database import get_db

    if format.lower() == "dict":
        raise ValueError("An in-memory dict database has nothing to migrate.")
    src, dst = Path(src), Path(dst)
    # Check before opening: opening a missing file would create it.
    if not src.exists():
        raise FileNotFoundError(src)
    if src.resolve() == dst.resolve():
        raise ValueError("src and dst must be different paths.")
    if dst.exists():
        raise FileExistsError(f"{dst} already exists.")
    old = get_db(format=format, path=src, append=True)
    new = get_db(
        format=format,
        path=dst,
        append=False,
        use_positions_uuid=use_positions_uuid,
    )
    mapping: dict[str, str] = {}
    values: list[SysGraph] = []
    for old_key in list(old):
        atoms = old[old_key]
        has_pair = atoms.info.get("pair") is not None
        value = SysGraph.from_ase(
            atoms, parse_bonds=None if has_pair else parse_bonds
        )
        mapping[old_key] = new.key_of(value)
        values.append(value)
    new.add_many(values)
    return mapping
