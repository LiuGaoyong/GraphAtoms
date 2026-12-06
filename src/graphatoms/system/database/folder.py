"""The database class based on a folder of ``.npz`` files."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import override

from ase import Atoms

from graphatoms.system import SysGraph
from graphatoms.system.database.abc import DatabaseABC


class DirDB(DatabaseABC):
    """The database class based on a folder: one ``<key>.npz`` per record."""

    @override
    def __init__(
        self,
        path: Path,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
    ) -> None:
        """Open or create the folder.

        Args:
            path: The folder.
            append: If False, the folder must not exist or must be empty.
            use_positions_uuid: Include positions in the record key.
        """
        super().__init__(append=append, use_positions_uuid=use_positions_uuid)
        self.__path = Path(path)
        if not append and self.__path.exists() and any(self.__path.iterdir()):
            raise FileExistsError(
                f"The directory {self.__path} already exists and is not "
                "empty; pass append=True to add to it."
            )
        self.__path.mkdir(parents=True, exist_ok=True)

    @override
    def __len__(self) -> int:
        return sum(1 for _ in self.__path.glob("*.npz"))

    @override
    def _contains(self, key: str) -> bool:
        return (self.__path / f"{key}.npz").exists()

    @override
    def __iter__(self) -> Iterator[str]:
        for p in sorted(self.__path.glob("*.npz")):
            yield p.stem

    @override
    def __getitem__(self, key: str) -> Atoms:
        p = self.__path / f"{key}.npz"
        if not p.exists():
            raise KeyError(key)
        return SysGraph.read_npz(p).to_ase()

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        return {key: self[key] for key in self.__iter__()}

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        value.write_npz(self.__path / f"{key}.npz")
