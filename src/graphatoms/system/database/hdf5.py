"""The database class based on HDF5 file."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, override

import h5py
from ase import Atoms

from graphatoms.system import SysGraph

from .abc import DatabaseABC


class AseH5DB(DatabaseABC):
    """The database class based on HDF5 file.

    Each record is an HDF5 group named by its key (see
    ``SysGraph.get_key_for_metadata``); every field of ``SysGraph.to_dict()``
    is one dataset inside that group.
    """

    @override
    def __init__(
        self,
        path: Path,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
    ) -> None:
        """Open or create the database.

        Args:
            path: The ``.h5`` file.
            append: If True, open an existing file (created when missing). If
                False, create a new empty file and fail if one already exists,
                so existing data is never truncated by accident.
            use_positions_uuid: Include positions in the record key.
        """
        super().__init__(append=append, use_positions_uuid=use_positions_uuid)
        path = Path(path)
        if not path.name.endswith(".h5"):
            raise ValueError(f"The filename must end with .h5, got {path}.")
        if not append and path.exists():
            raise FileExistsError(
                f"{path} already exists; pass append=True to add to it."
            )
        if not path.exists():
            with h5py.File(path, "w", libver="latest"):
                pass
        self.__path = path

    def __open(self, mode: str = "r") -> h5py.File:
        if mode == "r":
            return h5py.File(
                self.__path, "r", libver="latest", swmr=True, locking=False
            )
        return h5py.File(self.__path, mode, libver="latest", locking=False)

    @staticmethod
    def __read_group(group: Any) -> Atoms:
        if not isinstance(group, h5py.Group):
            raise TypeError(f"Expected an HDF5 group, got {type(group)}.")
        dct = {k: group[k][()] for k in group.keys()}  # type: ignore[index]
        return SysGraph.from_dict(dct).to_ase()

    @override
    def __len__(self) -> int:
        with self.__open() as f:
            return len(f.keys())

    @override
    def _contains(self, key: str) -> bool:
        with self.__open() as f:
            return key in f

    @override
    def __iter__(self) -> Iterator[str]:
        with self.__open() as f:
            data = [str(i) for i in f.keys()]
        return iter(data)

    @override
    def __getitem__(self, key: str) -> Atoms:
        with self.__open() as f:
            if key not in f:
                raise KeyError(key)
            return self.__read_group(f[key])

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        with self.__open() as f:
            return {key: self.__read_group(f[key]) for key in f.keys()}

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        self._save_many([(key, value)])

    @override
    def _save_many(self, items: list[tuple[str, SysGraph]]) -> None:
        with self.__open("a") as f:
            for key, value in items:
                group = f.create_group(key)
                for k, v in value.to_dict().items():
                    group.create_dataset(k, data=v)
            f.flush()
