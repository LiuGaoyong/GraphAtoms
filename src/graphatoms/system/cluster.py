from typing import ClassVar, Literal, Self, override

import numpy as np
from arrayff.neighbors import distance_pairs
from pydantic import model_validator

from graphatoms.system.atoms import Energetics
from graphatoms.system.graph import AtomTag, GasMixin, SysGraph
from graphatoms.system.system import System
from graphatoms.utils.subgraph import subgraph


class Cluster(SysGraph):
    """Cluster extracted from a system with fixed/moved atom tags."""

    # Fields holding one value per atom; `select2dct` slices exactly these.
    _PER_ATOM_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"numbers", "positions", "coordination"}
        | set(AtomTag.__pydantic_fields__)
    )

    @model_validator(mode="after")
    def __some_keys_should_xxx(self) -> Self:
        if self.is_gas:
            raise ValueError("A Cluster cannot be a gas (`sticking` is set).")
        for k in ("coordination", "is_fix"):
            if getattr(self, k) is None:
                raise ValueError(f"A Cluster needs `{k}`.")
        return self

    @override
    def _string(self) -> str:
        return SysGraph._string(self)

    @classmethod
    def from_select(
        cls,
        system: System,
        core: np.ndarray,
        *args,
        method: str | Literal["hop", "distance"] = "distance",
        max_moved_threshold: float | int | None = None,
        env_threshold: float | int | None = None,
        **kwargs,
    ) -> Self:
        """Get Cluster by select method.

        The thresholds are in the unit of ``method``: Angstrom for
        "distance", number of bonds (hops) for "hop".

        Args:
            system (System): the given system.
            core (np.ndarray): the core atoms' index of site.
            *args: Ignored.
            method (str | Literal["hop", "distance"], optional):
                The select method. Defaults to "distance".
            max_moved_threshold (float | int, optional): Atoms within this
                distance/hop of the core may move. Defaults to 8.0 Angstrom
                for "distance" and 2 hops for "hop".
            env_threshold (float | int, optional): Atoms within this
                distance/hop (and beyond ``max_moved_threshold``) are kept but
                fixed. Defaults to 15.0 Angstrom for "distance" and 3 hops for
                "hop".
            **kwargs: Ignored.

        Note: (for move_fix_tag)
            if negative, then it is fixed atoms.
            if zero, then it is core atoms.
            if positive, then it is moved atoms.
            The absolute value of it is the distance or hop to the core atoms.
        """
        if method == "hop":
            moved = 2 if max_moved_threshold is None else max_moved_threshold
            env = 3 if env_threshold is None else env_threshold
            if int(moved) != moved or int(env) != env:
                raise ValueError(
                    'For method="hop" the thresholds are hop counts and '
                    f"must be integers; got {moved!r} and {env!r}."
                )
            if env < moved:
                raise ValueError(
                    "env_threshold must be >= max_moved_threshold."
                )
            return cls.__select_by_hop(
                system,
                core,
                env_hop=int(env) - int(moved),
                max_moved_hop=int(moved),
            )
        elif method == "distance":
            moved = 8.0 if max_moved_threshold is None else max_moved_threshold
            env = 15.0 if env_threshold is None else env_threshold
            return cls.__select_by_distance(
                system,
                core,
                env_distance=float(env),
                max_moved_distance=float(moved),
            )
        else:
            raise ValueError(f"Unknown method: {method}")

    @classmethod
    def __select_by_hop(
        cls,
        system: System,
        core: np.ndarray,
        env_hop: int = 1,
        max_moved_hop: int = 2,
    ) -> Self:
        """Get Cluster by hop infomation.

        Note: The `max_moved_hop` + `env_hop` atoms will be fixed.
        For `movefixtag`:

        Args:
            system (System): the given system.
            core (np.ndarray): the core atoms' index of site.
            env_hop (int, optional): The environment hop layer
                which is fixed atoms. Defaults to 1.
            max_moved_hop (int, optional): The maximum hop atoms which
                can be moved in selected Cluster for. Defaults to 2.
        """
        kidxs = cls.get_index(core, system.numbers.shape[0])
        hop: np.ndarray = system.get_hop_distance(kidxs)
        assert len(hop) == system.natoms, "hop != natoms"  # noqa: S101 - internal invariant
        assert np.all(hop[kidxs] == 0), "hop[kidxs] != 0"  # noqa: S101 - internal invariant
        idxs = np.where(hop <= int(max_moved_hop + env_hop))[0]
        hop = hop[idxs].astype(int)
        tag = np.where(hop > max_moved_hop, -hop, hop)
        return cls.select(system, sub_idxs=idxs, movefixtag=tag)

    @classmethod
    def __select_by_distance(
        cls,
        system: System,
        core: np.ndarray,
        env_distance: float = 12.0,
        max_moved_distance: float = 8.0,
    ) -> Self:
        """Get Cluster by hop infomation.

        Note: The `max_moved_distance` must less than `env_distance`.
            And all of them have to be positive float number.

        Args:
            system (System): the given system.
            core (np.ndarray): the core atoms' index of site.
            env_distance (float, optional): The environment layer by distance
                which is fixed atoms. Defaults to 12.0.
            max_moved_distance (float, optional): The maximum distance of atoms
                which can be moved in selected Cluster for. Defaults to 8.0.
        """
        kidxs = cls.get_index(core, system.numbers.shape[0])
        i, j, d = distance_pairs(
            "ijd",
            p1=system.positions[kidxs],
            p2=system.positions,
            cell=system.ase_cell,
            cutoff=float(env_distance),
        )
        d[d < 1e-5] = np.inf
        d2 = np.full([len(kidxs), len(system.positions)], np.inf)
        d2[i, j] = d
        d1 = np.min(d2, axis=0)
        d1[kidxs] = 0
        assert d1.shape == (system.natoms,), "len(d1) != natoms"  # noqa: S101 - internal invariant
        assert np.allclose(d1[kidxs], 0), "d1[kidxs] != 0"  # noqa: S101 - internal invariant
        idxs = np.unique(np.where(d1 <= float(env_distance)))
        hop = np.round(d1[idxs]).astype(int)
        tag = np.where(d1[idxs] > max_moved_distance, -hop, hop)
        return cls.select(system, sub_idxs=idxs, movefixtag=tag)

    @classmethod
    def select2dct(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
    ) -> dict:
        idxs = cls.get_index(sub_idxs, sys.natoms)
        dct: dict[str, np.ndarray] = sys.to_dict(
            exclude_energetics=False,
            exclude_none=True,
            exclude=(
                set(GasMixin.__pydantic_fields__.keys()) | {"coordination"}
            ),
        ) | {"coordination": sys.CN}

        dct_eng: dict[str, np.ndarray | float | None] = {}
        for k in set(Energetics.__pydantic_fields__.keys()):
            dct_eng[k] = dct.pop(k, None)

        if dct.get("pair") is not None:
            dct["pair"], _, pair_mask = subgraph(  # type: ignore
                subset=idxs,  # type: ignore
                edge_index=dct["pair"],  # type: ignore
                edge_attr=None,
                num_nodes=sys.natoms,
                relabel_nodes=True,
                return_edge_mask=True,
                edge_layout="Ex2",  # `pair` is (nbonds, 2)
            )
            if dct.get("distance") is not None:
                dct["distance"] = np.asarray(dct["distance"])[pair_mask]
        # Per-atom arrays are selected by name, never by length: `natoms` can
        # equal `nbonds` or 3 (the length of `cell`/`pbc`), so a length test
        # would slice bond or cell data as if it were per-atom.
        for k in cls._PER_ATOM_FIELDS & dct.keys():
            if dct[k] is not None:
                dct[k] = np.asarray(dct[k])[idxs]
        if not exclude_energetics:
            dct = dct | dct_eng  # type: ignore

        if movefixtag is not None:
            if len(movefixtag) != len(idxs):
                raise ValueError(
                    f"Invalid movefixtag: got {len(movefixtag)} values for "
                    f"{len(idxs)} selected atoms."
                )
            is_core: np.ndarray = movefixtag == 0
            is_fix: np.ndarray = movefixtag < 0
            if "is_fix" in dct:
                # the atoms fixed by the system are still fixed in the
                # cluster.  (Note: `np.logical_not(x, out)` would invert the
                # tag and even overwrite the `is_fix` of the system.)
                is_fix = np.logical_or(is_fix, dct["is_fix"])
            dct.update({"is_core": is_core, "is_fix": is_fix})
        return dct

    @classmethod
    def select2sysgraph(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
    ) -> SysGraph:
        """Select a SysGraph object from a System object.

        The `sub_idxs` is induced subgraph index of select subgraph.
        """
        dct = cls.select2dct(
            sys=sys,
            sub_idxs=sub_idxs,
            movefixtag=movefixtag,
            exclude_energetics=exclude_energetics,
        )
        return SysGraph.model_validate(dct)

    @classmethod
    def select(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
    ) -> Self:
        """Select a Cluster object from a System object.

        The `sub_idxs` is induced subgraph index of select cluster.
        """
        dct = cls.select2dct(
            sys=sys,
            sub_idxs=sub_idxs,
            movefixtag=movefixtag,
            exclude_energetics=exclude_energetics,
        )
        return cls.model_validate(dct)
