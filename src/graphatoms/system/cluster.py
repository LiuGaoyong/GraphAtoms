from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Literal, Self, override

import numpy as np
from pydantic import model_validator

from graphatoms.geometry.neighbors import (
    MICKDTree,
    SpatialNeighborIndex,
    k_hop_neighbors,
    mic_pairs_within,
)
from graphatoms.system.atoms import Energetics
from graphatoms.system.graph import (
    AtomTag,
    SysGraph,
    _unwrap_periodic_cluster_positions,
)
from graphatoms.system.system import System

__all__ = ["Cluster"]


class Cluster(SysGraph):
    """Cluster extracted from a system with fixed/moved atom tags."""

    _allow_periodic_itlee: ClassVar[bool] = True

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
        core: np.ndarray | Sequence[int],
        *args: Any,
        method: str | Literal["hop", "distance"] = "distance",
        max_moved_threshold: float | int | None = None,
        env_threshold: float | int | None = None,
        workers: int = 1,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
        spatial_index: MICKDTree | SpatialNeighborIndex | None = None,
        unwrap_to_core: bool = False,
        as_isolated_cluster: bool = False,
        **kwargs: Any,
    ) -> Self:
        """Get Cluster by select method.

        The thresholds are in the unit of ``method``: Angstrom for
        "distance", number of bonds (hops) for "hop".

        Args:
            system (System): the given system.
            core (np.ndarray | Sequence[int]): core atom indices of the site.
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
            workers (int, optional): Threads for the distance MIC search.
            neighbor_ids (tuple, optional): Prebuilt symmetric CSR adjacency
                ``(indptr, indices)`` reused for local edge slicing in
                :meth:`select2dct` and local k-hop BFS.
            spatial_index (MICKDTree | SpatialNeighborIndex, optional):
                Prebuilt spatial index for ``system`` with
                ``cutoff >= env_threshold``, reused across many cores.
            unwrap_to_core (bool, optional): If True and ``system`` is
                periodic, MIC-unwrap selected coordinates around the core so
                clusters crossing cell boundaries are continuous. Defaults to
                False.
            as_isolated_cluster (bool, optional): If True, unwrap coordinates
                around the core and drop ``cell`` / ``pbc`` to produce an
                isolated non-periodic cluster. Defaults to False.
            **kwargs: Ignored.
        """
        tree: MICKDTree | None = None
        if isinstance(spatial_index, SpatialNeighborIndex):
            tree = spatial_index.tree
            if neighbor_ids is None:
                neighbor_ids = spatial_index.neighbor_csr
        else:
            tree = spatial_index
        do_unwrap = bool(unwrap_to_core or as_isolated_cluster)

        if method == "hop":
            env = 3 if env_threshold is None else env_threshold
            moved = (
                min(2, env)
                if max_moved_threshold is None
                else max_moved_threshold
            )
            if int(moved) != moved or int(env) != env:
                raise ValueError(
                    'For method="hop" the thresholds are hop counts and '
                    f"must be integers; got {moved!r} and {env!r}."
                )
            if moved < 0 or env < 0:
                raise ValueError(
                    "Hop thresholds must be >= 0; "
                    f"got max_moved_threshold={moved!r}, env_threshold={env!r}."
                )
            if env < moved:
                raise ValueError(
                    "env_threshold must be >= max_moved_threshold."
                )
            cluster = cls.__select_by_hop(
                system,
                core,
                env_hop=int(env) - int(moved),
                max_moved_hop=int(moved),
                neighbor_ids=neighbor_ids,
            )
        elif method == "distance":
            env_f = float(15.0 if env_threshold is None else env_threshold)
            moved_f = (
                min(8.0, env_f)
                if max_moved_threshold is None
                else float(max_moved_threshold)
            )
            if not (np.isfinite(moved_f) and np.isfinite(env_f)):
                raise ValueError(
                    "Distance thresholds must be finite numbers; "
                    f"got {moved_f!r} and {env_f!r}."
                )
            if moved_f < 0.0 or env_f < 0.0:
                raise ValueError(
                    "Distance thresholds must be >= 0; "
                    f"got max_moved_threshold={moved_f!r}, "
                    f"env_threshold={env_f!r}."
                )
            if env_f < moved_f:
                raise ValueError(
                    "env_threshold must be >= max_moved_threshold."
                )
            cluster = cls.__select_by_distance(
                system,
                core,
                env_distance=env_f,
                max_moved_distance=moved_f,
                workers=workers,
                neighbor_ids=neighbor_ids,
                spatial_index=tree,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        if do_unwrap and cluster.is_periodic:
            unwrapped = np.array(
                _unwrap_periodic_cluster_positions(cluster),
                dtype=float,
                copy=True,
            )
            unwrapped.setflags(write=False)
            update: dict[str, Any] = {"positions": unwrapped}
            if as_isolated_cluster:
                update["cell"] = None
                update["pbc"] = None
                # Remove periodic wrap-around bonds that become unphysically
                # long once periodicity is dropped, and recompute distances.
                if cluster.pair is not None and cluster.P.size:
                    p_arr = cluster.P
                    euclid = np.linalg.norm(
                        unwrapped[p_arr[:, 0]] - unwrapped[p_arr[:, 1]],
                        axis=1,
                    )
                    if cluster.distance is not None:
                        old_d = np.asarray(cluster.distance, dtype=float)
                        keep_b = np.abs(euclid - old_d) <= 0.25
                    else:
                        from ase.data import covalent_radii as cov_r

                        r_sum = (
                            cov_r[cluster.numbers[p_arr[:, 0]]]
                            + cov_r[cluster.numbers[p_arr[:, 1]]]
                        )
                        keep_b = euclid <= 1.5 * r_sum + 0.5
                    kept_p = p_arr[keep_b]
                    update["pair"] = kept_p if kept_p.size else None
                    if cluster.distance is not None:
                        update["distance"] = (
                            euclid[keep_b].astype(np.float32)
                            if kept_p.size
                            else None
                        )
            cluster = cluster.model_copy(update=update)
        elif as_isolated_cluster and (
            cluster.cell is not None or cluster.pbc is not None
        ):
            cluster = cluster.model_copy(update={"cell": None, "pbc": None})
        return cluster

    @classmethod
    def batch_from_select(
        cls,
        system: System,
        cores: Iterable[np.ndarray | Sequence[int]],
        *,
        method: str | Literal["hop", "distance"] = "distance",
        max_moved_threshold: float | int | None = None,
        env_threshold: float | int | None = None,
        workers: int = 1,
        spatial_index: MICKDTree | SpatialNeighborIndex | None = None,
        unwrap_to_core: bool = False,
        as_isolated_cluster: bool = False,
    ) -> list[Self]:
        """Extract many clusters from ``system`` sharing one spatial/CSR index.

        Builds the symmetric CSR adjacency and (for ``method="distance"``) a
        single :class:`MICKDTree` once, then slices every core in O(local)
        time.
        """
        core_list = list(cores)
        if not core_list:
            return []
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = (
            spatial_index.neighbor_csr
            if isinstance(spatial_index, SpatialNeighborIndex)
            else None
        )
        if neighbor_ids is None and system.pair is not None:
            neighbor_ids = system._neighbor_csr()

        tree: MICKDTree | None = None
        if method == "distance":
            env = 15.0 if env_threshold is None else float(env_threshold)
            if isinstance(spatial_index, SpatialNeighborIndex):
                tree = (
                    spatial_index.tree
                    if spatial_index.cutoff >= env
                    else MICKDTree(
                        np.asarray(system.positions, dtype=float),
                        cell=system.ase_cell.array
                        if system.is_periodic
                        else None,
                        pbc=system.ase_pbc if system.is_periodic else False,
                        cutoff=env,
                    )
                )
            elif spatial_index is not None and spatial_index.cutoff >= env:
                tree = spatial_index
            else:
                tree = MICKDTree(
                    np.asarray(system.positions, dtype=float),
                    cell=system.ase_cell.array if system.is_periodic else None,
                    pbc=system.ase_pbc if system.is_periodic else False,
                    cutoff=env,
                )

        def _one(core: np.ndarray | Sequence[int]) -> Self:
            return cls.from_select(
                system,
                core,
                method=method,
                max_moved_threshold=max_moved_threshold,
                env_threshold=env_threshold,
                workers=1,
                neighbor_ids=neighbor_ids,
                spatial_index=tree,
                unwrap_to_core=unwrap_to_core,
                as_isolated_cluster=as_isolated_cluster,
            )

        if workers == 1 or len(core_list) <= 1:
            return [_one(c) for c in core_list]
        from graphatoms.parallel._exec import _thread_executor

        n_workers = None if int(workers) <= 0 else int(workers)
        with _thread_executor(nworkers=n_workers, thread_limit=1) as executor:
            return executor.map(_one, core_list)

    @classmethod
    def __select_by_hop(
        cls,
        system: System,
        core: np.ndarray | Sequence[int],
        env_hop: int = 1,
        max_moved_hop: int = 2,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Self:
        """Get Cluster by bounded local CSR k-hop BFS (O(local), not O(N))."""
        kidxs = cls.get_index(core, system.numbers.shape[0])
        max_total = int(max_moved_hop + env_hop)
        csr = (
            neighbor_ids if neighbor_ids is not None else system._neighbor_csr()
        )
        idxs, hop_arr = k_hop_neighbors(kidxs, max_total, csr[0], csr[1])
        hop = hop_arr.astype(int)
        tag = np.where(hop > max_moved_hop, -hop, hop)
        return cls.select(
            system,
            sub_idxs=idxs,
            movefixtag=tag,
            neighbor_ids=csr,
        )

    @classmethod
    def __select_by_distance(
        cls,
        system: System,
        core: np.ndarray | Sequence[int],
        env_distance: float = 12.0,
        max_moved_distance: float = 8.0,
        *,
        workers: int = 1,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
        spatial_index: MICKDTree | None = None,
    ) -> Self:
        """Get Cluster by distance information under MIC."""
        kidxs = cls.get_index(core, system.numbers.shape[0])
        cutoff = float(env_distance)
        if spatial_index is not None:
            _, j, d = spatial_index.query_points(
                system.positions[kidxs],
                cutoff=cutoff,
                workers=workers,
            )
        else:
            _, j, d = mic_pairs_within(
                p1=system.positions[kidxs],
                p2=system.positions,
                cell=system.ase_cell.array,
                pbc=system.ase_pbc,
                cutoff=cutoff,
                workers=workers,
            )
        d_work = np.where(d < 1e-5, np.inf, d)
        d1 = np.full(len(system.positions), np.inf, dtype=float)
        np.minimum.at(d1, j, d_work)
        d1[kidxs] = 0.0
        idxs = np.flatnonzero(d1 <= cutoff)
        is_core_sub = d1[idxs] == 0.0
        hop = np.maximum(np.round(d1[idxs]).astype(int), 1)
        tag = np.where(
            is_core_sub,
            0,
            np.where(d1[idxs] > float(max_moved_distance), -hop, hop),
        )
        return cls.select(
            system,
            sub_idxs=idxs,
            movefixtag=tag,
            neighbor_ids=neighbor_ids,
        )

    @classmethod
    def select2dct(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict:
        """Return a dictionary for the selected induced subgraph."""
        sub_arr = np.asarray(sub_idxs)
        is_bool_mask = sub_arr.dtype == np.bool_
        if is_bool_mask:
            idxs = cls.get_index(sub_idxs, sys.natoms)
            mft_order: np.ndarray | None = None
        else:
            raw_idx = sub_arr.astype(int).ravel()
            if raw_idx.size:
                raw_norm = np.where(raw_idx < 0, raw_idx + sys.natoms, raw_idx)
                if int(raw_norm.min()) < 0 or int(raw_norm.max()) >= sys.natoms:
                    raise IndexError(
                        f"Selected indices out of bounds for size {sys.natoms}."
                    )
                idxs, mft_order = np.unique(raw_norm, return_index=True)
            else:
                idxs = np.empty(0, dtype=int)
                mft_order = np.empty(0, dtype=int)
        n_sel = len(idxs)
        dct: dict[str, Any] = {
            "numbers": np.asarray(sys.numbers)[idxs],
            "positions": np.asarray(sys.positions)[idxs],
            "coordination": sys.CN[idxs],
        }
        if sys.cell is not None:
            dct["cell"] = sys.cell
        if sys.pbc is not None:
            dct["pbc"] = sys.pbc
        for k in AtomTag.__pydantic_fields__:
            val = getattr(sys, k)
            if val is not None:
                dct[k] = np.asarray(val)[idxs]
        if not exclude_energetics:
            for k in Energetics.__pydantic_fields__:
                val = getattr(sys, k)
                if val is not None:
                    dct[k] = val

        sub_map = np.full(sys.natoms, -1, dtype=np.int32)
        sub_map[idxs] = np.arange(n_sel, dtype=np.int32)
        if sys.pair is not None:
            if neighbor_ids is not None:
                indptr, indices = neighbor_ids
                starts = indptr[idxs]
                ends = indptr[idxs + 1]
                deg = ends - starts
                if int(deg.sum()):
                    local_u = np.repeat(np.arange(n_sel, dtype=np.int32), deg)
                    global_u = idxs[local_u]
                    parts = [
                        indices[int(s) : int(e)]
                        for s, e in zip(
                            starts.tolist(), ends.tolist(), strict=True
                        )
                        if e > s
                    ]
                    global_v = np.concatenate(parts)
                    local_v = sub_map[global_v]
                    keep = (global_v > global_u) & (local_v >= 0)
                    if np.any(keep):
                        sub_pair = np.column_stack(
                            [local_u[keep], local_v[keep]]
                        ).astype(np.int32)
                    else:
                        sub_pair = np.empty((0, 2), dtype=np.int32)
                else:
                    sub_pair = np.empty((0, 2), dtype=np.int32)
                dct["pair"] = sub_pair
                if sys.distance is not None:
                    if len(sub_pair):
                        global_lo = idxs[sub_pair[:, 0]]
                        global_hi = idxs[sub_pair[:, 1]]
                        packed = (sys.P[:, 0].astype(np.int64) << 32) | sys.P[
                            :, 1
                        ].astype(np.int64)
                        query = (
                            global_lo.astype(np.int64) << 32
                        ) | global_hi.astype(np.int64)
                        pos = np.searchsorted(packed, query)
                        pos = np.minimum(pos, len(packed) - 1)
                        dct["distance"] = np.asarray(sys.distance)[pos]
                    else:
                        dct["distance"] = np.empty(0, dtype=np.float32)
            else:
                pair = sys.P
                u = sub_map[pair[:, 0]]
                v = sub_map[pair[:, 1]]
                keep = (u >= 0) & (v >= 0)
                dct["pair"] = np.column_stack([u[keep], v[keep]]).astype(
                    np.int32
                )
                if sys.distance is not None:
                    dct["distance"] = np.asarray(sys.distance)[keep]

        if movefixtag is not None:
            mft = np.asarray(movefixtag).ravel()
            if mft_order is not None:
                if len(mft) == len(sub_arr.ravel()):
                    mft = mft[mft_order]
                elif len(mft) != n_sel:
                    raise ValueError(
                        f"Invalid movefixtag: got {len(mft)} values for "
                        f"{n_sel} selected atoms."
                    )
            if len(mft) != n_sel:
                raise ValueError(
                    f"Invalid movefixtag: got {len(mft)} values for "
                    f"{n_sel} selected atoms."
                )
            is_core: np.ndarray = mft == 0
            is_fix: np.ndarray = mft < 0
            if "is_fix" in dct:
                is_fix = np.logical_or(is_fix, dct["is_fix"])
            dct.update({"is_core": is_core, "is_fix": is_fix})
        return dct

    @classmethod
    def select2dct_fast(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict:
        """Alias of :meth:`select2dct` for the direct-slicing fast path."""
        return cls.select2dct(
            sys,
            sub_idxs,
            movefixtag,
            exclude_energetics=exclude_energetics,
            neighbor_ids=neighbor_ids,
        )

    @classmethod
    def select2sysgraph(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> SysGraph:
        """Select a SysGraph object from a System object."""
        dct = cls.select2dct(
            sys=sys,
            sub_idxs=sub_idxs,
            movefixtag=movefixtag,
            exclude_energetics=exclude_energetics,
            neighbor_ids=neighbor_ids,
        )
        if dct.get("pair") is not None and len(dct["pair"]) == 0:
            dct["pair"] = None
            dct.pop("distance", None)
        return SysGraph._build_validated(dct)

    @classmethod
    def select(
        cls,
        sys: SysGraph,
        sub_idxs: np.ndarray,
        movefixtag: np.ndarray | None = None,
        *,
        exclude_energetics: bool = True,
        neighbor_ids: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Self:
        """Select a Cluster object from a System object."""
        dct = cls.select2dct(
            sys=sys,
            sub_idxs=sub_idxs,
            movefixtag=movefixtag,
            exclude_energetics=exclude_energetics,
            neighbor_ids=neighbor_ids,
        )
        if dct.get("sticking") is not None:
            raise ValueError("A Cluster cannot be a gas (`sticking` is set).")
        for req_k in ("coordination", "is_fix"):
            if dct.get(req_k) is None:
                raise ValueError(f"A Cluster needs `{req_k}`.")
        if dct.get("pair") is not None and len(dct["pair"]) == 0:
            dct["pair"] = None
            dct.pop("distance", None)
        return cls._build_validated(dct)
