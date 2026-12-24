"""The in-memory database class based on `dict`."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Literal, TypeVar, override

from ase import Atoms

from graphatoms.system import SysGraph
from graphatoms.system.database.abc import DatabaseABC, _max_coord_diff

T_Graph = TypeVar("T_Graph", bound=SysGraph)

__all__ = ["DictDB"]


class DictDB(DatabaseABC):
    """The in-memory database class storing ``SysGraph`` instances directly."""

    @override
    def __init__(
        self,
        *,
        append: bool = True,
        use_positions_uuid: bool = False,
        key_method: Literal["bliss", "bliss_sparse"] = "bliss",
        single_writer: bool = False,
    ) -> None:
        """Initialize the database."""
        super().__init__(
            append=append,
            use_positions_uuid=use_positions_uuid,
            key_method=key_method,
            single_writer=single_writer,
        )
        self.__data: dict[str, SysGraph] = {}

    @override
    def __len__(self) -> int:
        return len(self.__data)

    @override
    def _contains(self, key: str) -> bool:
        return key in self.__data

    @override
    def _contains_many(self, keys: Iterable[str]) -> set[str]:
        return {k for k in keys if k in self.__data}

    @override
    def _delete_many(self, keys: list[str]) -> int:
        deleted = 0
        for k in keys:
            if self.__data.pop(k, None) is not None:
                deleted += 1
        return deleted

    @override
    def __iter__(self) -> Iterator[str]:
        with self._op_lock:
            return iter(sorted(self.__data.keys()))

    @override
    def __getitem__(self, key: str) -> Atoms:
        return self.__data[key].to_ase()

    @override
    def get_graph(
        self,
        key: str,
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
    ) -> T_Graph:
        obj = self.__data[key]
        if type(obj) is cls:
            return obj  # type: ignore[return-value]
        return cls.from_dict(obj.to_dict(), parse_bonds=None)

    @override
    def get_many_graphs(
        self,
        keys: Iterable[str],
        *,
        cls: type[T_Graph] = SysGraph,  # type: ignore[assignment]
        workers: int = 1,
    ) -> dict[str, T_Graph]:
        return {k: self.get_graph(k, cls=cls) for k in keys}

    @property
    @override
    def allthing(self) -> Mapping[str, Atoms]:
        return {k: v.to_ase() for k, v in self.__data.items()}

    @override
    def _check_same(
        self, key: str, value: SysGraph, check_threshold: float
    ) -> None:
        max_diff = _max_coord_diff(value, self.__data[key].positions)
        if not (max_diff < check_threshold):
            raise ValueError(
                f"A record with key {key!r} already exists but its "
                "positions differ from the new value by up to "
                f"{max_diff:.4f} Angstrom (threshold "
                f"{check_threshold} Angstrom)."
            )

    @override
    def _save(self, key: str, value: SysGraph) -> None:
        self.__data[key] = value
