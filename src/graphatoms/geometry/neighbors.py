"""Minimum-image neighbour and spatial index with optional ``arrayff`` support.

Preferentially delegates mixed-PBC ghost-image KD-tree and MIC primitives to
optional :mod:`arrayff.neighbors` (``arrayff>=0.4.0``) when installed, and
seamlessly falls back to the built-in implementation in
:mod:`graphatoms.geometry._neighbors_builtin` otherwise. Also provides
chemical-graph CSR traversal (:func:`k_hop_neighbors`,
:class:`SpatialNeighborIndex`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from graphatoms.utils._arrayff import get_arrayff_neighbors
from graphatoms.geometry._neighbors_builtin import _normalize_cell_pbc

if TYPE_CHECKING:
    from graphatoms.geometry._neighbors_builtin import (
        MICKDTree,
        PeriodicImageTree,
        aabb_mic_candidates,
        complete_cell,
        displacements_mic,
        lattice_shifts,
        mic_pairs_within,
        mic_self_pairs_within,
    )
    from graphatoms.system.graph import SysGraph

_DELEGATED_EXPORTS: frozenset[str] = frozenset(
    {
        "MICKDTree",
        "PeriodicImageTree",
        "aabb_mic_candidates",
        "complete_cell",
        "displacements_mic",
        "lattice_shifts",
        "mic_pairs_within",
        "mic_self_pairs_within",
    }
)

__all__ = [
    "MICKDTree",
    "PeriodicImageTree",
    "SpatialNeighborIndex",
    "aabb_mic_candidates",
    "complete_cell",
    "displacements_mic",
    "k_hop_neighbors",
    "lattice_shifts",
    "mic_pairs_within",
    "mic_self_pairs_within",
]


def _resolve_mic_attr(name: str) -> Any:
    """Resolve a MIC/KD-tree symbol from ``arrayff.neighbors`` or built-in."""
    mod = get_arrayff_neighbors()
    if mod is not None:
        return getattr(mod, name)
    from graphatoms.geometry import _neighbors_builtin

    return getattr(_neighbors_builtin, name)


def _clear_delegated_cache() -> None:
    """Remove cached delegated exports from module globals (for tests)."""
    g = globals()
    for name in _DELEGATED_EXPORTS:
        g.pop(name, None)


def __getattr__(name: str) -> Any:
    if name in _DELEGATED_EXPORTS:
        # Resolve dynamically via _arrayff so runtime changes to
        # GRAPHATOMS_USE_ARRAYFF always stay in sync with
        # active_neighbors_backend().
        return _resolve_mic_attr(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def k_hop_neighbors(
    seeds: np.ndarray | Sequence[int],
    max_hop: int,
    indptr: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bounded local BFS up to ``max_hop`` hops on a symmetric CSR graph.

    Visits only vertices within ``max_hop`` of ``seeds`` so runtime and memory
    scale with the local cluster size rather than total graph size ``N``.

    Returns:
        ``(visited_sorted, hop_distances)`` where ``visited_sorted`` is a
        sorted ``intp`` array of reachable atom indices and ``hop_distances``
        holds the exact minimum hop distance from ``seeds`` (0 for seeds).
    """
    n = len(indptr) - 1
    max_h = int(max_hop)
    if max_h < 0:
        raise ValueError(f"max_hop must be >= 0, got {max_hop}.")
    seed_arr = np.unique(np.asarray(seeds, dtype=np.intp).ravel())
    if seed_arr.size == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, np.empty(0, dtype=np.int32)
    if int(seed_arr[0]) < 0 or int(seed_arr[-1]) >= n:
        raise IndexError(f"Seed indices out of bounds for graph of size {n}.")
    dist: dict[int, int] = {int(s): 0 for s in seed_arr.tolist()}
    frontier = list(dist.keys())
    for hop in range(1, max_h + 1):
        if not frontier:
            break
        nxt: list[int] = []
        for u in frontier:
            s = int(indptr[u])
            e = int(indptr[u + 1])
            for v in indices[s:e].tolist():
                if v not in dist:
                    dist[v] = hop
                    nxt.append(v)
        frontier = nxt
    visited = np.fromiter(dist.keys(), dtype=np.intp, count=len(dist))
    hops = np.fromiter(dist.values(), dtype=np.int32, count=len(dist))
    order = np.argsort(visited)
    return visited[order], hops[order]


class SpatialNeighborIndex:
    """Reusable PBC-aware spatial KD-tree + symmetric CSR bond index.

    Combines a :class:`MICKDTree` (from optional ``arrayff.neighbors`` when
    installed, else built-in) for fast radius and steric-clash queries with
    an optional symmetric CSR bond adjacency table for O(local) k-hop
    traversals and local cluster slicing.
    """

    __slots__ = (
        "_neighbor_csr",
        "_numbers",
        "_positions",
        "_tree",
        "cell",
        "cutoff",
        "pbc",
    )

    def __init__(
        self,
        positions: np.ndarray,
        numbers: np.ndarray | None = None,
        cell: np.ndarray | None = None,
        pbc: np.ndarray | bool | None = None,
        cutoff: float = 6.0,
        *,
        neighbor_csr: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        pos = np.asarray(positions, dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                f"positions must have shape (n, 3); got {pos.shape}."
            )
        self._positions = pos
        self._numbers = (
            None if numbers is None else np.asarray(numbers, dtype=np.int64)
        )
        if self._numbers is not None and len(self._numbers) != len(pos):
            raise ValueError(
                f"numbers has length {len(self._numbers)}, expected {len(pos)}."
            )
        cell_arr, periodic = _normalize_cell_pbc(cell, pbc)
        self.cell = cell_arr
        self.pbc = periodic
        self.cutoff = float(cutoff)
        if np.isnan(self.cutoff) or self.cutoff < 0.0:
            raise ValueError(f"cutoff must be non-negative; got {cutoff}.")
        tree_cls = _resolve_mic_attr("MICKDTree")
        self._tree: MICKDTree = tree_cls(
            pos, cell=cell_arr, pbc=periodic, cutoff=cutoff
        )
        self._neighbor_csr = neighbor_csr

    @classmethod
    def from_sysgraph(
        cls,
        sys: SysGraph,
        max_cutoff: float = 6.0,
    ) -> Self:
        """Build a reusable :class:`SpatialNeighborIndex` from ``sys``."""
        neighbor_csr = sys.get_neighbor_csr() if sys.pair is not None else None
        return cls(
            positions=np.asarray(sys.positions, dtype=float),
            numbers=np.asarray(sys.numbers, dtype=np.int64),
            cell=sys.ase_cell.array if sys.is_periodic else None,
            pbc=sys.ase_pbc if sys.is_periodic else False,
            cutoff=float(max_cutoff),
            neighbor_csr=neighbor_csr,
        )

    @property
    def natoms(self) -> int:
        """Number of atoms indexed."""
        return len(self._positions)

    @property
    def tree(self) -> MICKDTree:
        """Underlying :class:`MICKDTree`."""
        return self._tree

    @property
    def neighbor_csr(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Optional symmetric CSR adjacency ``(indptr, indices)``."""
        return self._neighbor_csr

    def query_ball(
        self,
        centers: np.ndarray,
        radius: float | None = None,
        *,
        workers: int = 1,
        return_distances: bool = True,
        return_all_images: bool = False,
    ) -> Any:
        """Query atoms within ``radius`` of ``centers`` under MIC."""
        pts = np.asarray(centers, dtype=float)
        if pts.ndim == 1 and pts.shape[0] == 3:
            pts = pts.reshape(1, 3)
        if return_all_images:
            return self._tree.query_all_images(
                pts, cutoff=radius, workers=workers
            )
        i, j, d = self._tree.query_points(pts, cutoff=radius, workers=workers)
        if return_distances:
            return i, j, d
        return i, j

    def has_steric_clash(
        self,
        query_positions: np.ndarray,
        query_numbers: np.ndarray | Sequence[int],
        *,
        exclude_indices: np.ndarray | Sequence[int] | None = None,
        scale: float = 0.75,
    ) -> bool:
        """Return True if any query atom clashes with indexed atoms."""
        from ase.data import covalent_radii as cov_r

        if not np.isfinite(scale) or float(scale) < 0.0:
            raise ValueError(
                f"scale must be finite and non-negative, got {scale!r}."
            )
        if self._numbers is None:
            raise ValueError(
                "has_steric_clash requires `numbers` to be indexed."
            )
        q_pos = np.asarray(query_positions, dtype=float)
        if q_pos.ndim == 1 and q_pos.shape[0] == 3:
            q_pos = q_pos.reshape(1, 3)
        q_num = np.asarray(query_numbers, dtype=np.int64).ravel()
        if len(q_pos) == 0 or self.natoms == 0:
            return False
        if len(q_num) != len(q_pos):
            raise ValueError(
                f"query_numbers length {len(q_num)} != "
                f"query_positions length {len(q_pos)}."
            )
        if int(q_num.min()) < 0 or int(q_num.max()) >= len(cov_r):
            raise ValueError(
                f"query_numbers must lie in [0, {len(cov_r) - 1}], "
                f"got [{int(q_num.min())}, {int(q_num.max())}]."
            )
        if int(self._numbers.min()) < 0 or int(self._numbers.max()) >= len(
            cov_r
        ):
            raise ValueError(
                f"indexed numbers must lie in [0, {len(cov_r) - 1}], "
                f"got [{int(self._numbers.min())}, {int(self._numbers.max())}]."
            )
        q_rad = cov_r[q_num]
        sub_rad = cov_r[self._numbers]
        max_sub_r = float(np.max(sub_rad))
        min_sub_r = float(np.min(sub_rad))
        scale_f = float(scale)
        max_r = float(np.max(q_rad) + max_sub_r) * scale_f
        if max_r <= 0.0:
            return False

        excl_arr: np.ndarray | None = None
        if exclude_indices is not None:
            excl_raw = np.asarray(exclude_indices, dtype=np.intp).ravel()
            if excl_raw.size:
                excl_raw = np.where(
                    excl_raw < 0, excl_raw + self.natoms, excl_raw
                )
                if (
                    int(excl_raw.min()) < 0
                    or int(excl_raw.max()) >= self.natoms
                ):
                    raise IndexError(
                        f"exclude_indices out of bounds for size {self.natoms}."
                    )
                excl_arr = excl_raw

        # Fast O(log N) branch-and-bound clash probe via has_any_within
        # (exposed by both arrayff>=0.4.2 and built-in MICKDTree).
        has_within = getattr(self._tree, "has_any_within", None)
        if max_r <= self.cutoff and callable(has_within):
            upper_radii = (q_rad + max_sub_r) * scale_f
            if not has_within(
                q_pos,
                upper_radii,
                exclude_indices=excl_arr,
                strict=True,
            ):
                return False
            # Uniform substrate radii (e.g. pure metal slabs): upper_radii is
            # exact, so a True hit is already a proven steric clash.
            if abs(max_sub_r - min_sub_r) < 1e-12:
                return True
            # Multi-element substrate: also check guaranteed lower bound before
            # falling back to exact pair filtering.
            lower_radii = (q_rad + min_sub_r) * scale_f
            if has_within(
                q_pos,
                lower_radii,
                exclude_indices=excl_arr,
                strict=True,
            ):
                return True

        if max_r <= self.cutoff:
            i, j, d = self._tree.query_points(q_pos, cutoff=max_r)
        else:
            pairs_fn = _resolve_mic_attr("mic_pairs_within")
            i, j, d = pairs_fn(
                q_pos,
                self._positions,
                cell=self.cell if np.any(self.pbc) else None,
                pbc=self.pbc,
                cutoff=max_r,
            )
        if i.size == 0:
            return False
        if excl_arr is not None:
            keep = ~np.isin(j, excl_arr)
            i, j, d = i[keep], j[keep], d[keep]
            if i.size == 0:
                return False
        thresh = (q_rad[i] + sub_rad[j]) * scale_f
        return bool(np.any(d < thresh))

    def k_hop_neighbors(
        self,
        seeds: np.ndarray | Sequence[int],
        max_hop: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run bounded local k-hop BFS using the indexed symmetric CSR."""
        if self._neighbor_csr is None:
            raise ValueError(
                "k_hop_neighbors requires `neighbor_csr` on the index."
            )
        indptr, indices = self._neighbor_csr
        return k_hop_neighbors(seeds, max_hop, indptr, indices)
