"""Minimum-image neighbour and distance queries with arbitrary PBC.

``arrayff.neighbours`` and ``ase.neighborlist`` fall back to pure-Python
loops (and hold the GIL) when a cell has mixed periodic boundary conditions
such as a slab with ``pbc=[True, True, False]``.  This module provides one
ghost-image ``cKDTree`` implementation that handles non-periodic structures,
fully periodic triclinic cells and mixed PBC alike, parallelises over query
points in C (``workers``) and keeps only the small boundary skin of ghost
atoms needed for a given cutoff.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    from graphatoms.system.graph import SysGraph

__all__ = [
    "MICKDTree",
    "PeriodicImageTree",
    "SpatialNeighborIndex",
    "aabb_mic_candidates",
    "complete_cell",
    "k_hop_neighbors",
    "lattice_shifts",
    "mic_pairs_within",
    "mic_self_pairs_within",
]

_DIST_CHUNK = 32_768


def _chunked_distances_and_filter(
    p1: np.ndarray,
    p2: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    cutoff: float,
    *,
    orig2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Euclidean distances for pairs ``(i, j)`` in bounded chunks.

    Evaluating ``np.linalg.norm(p2[j] - p1[i], axis=1)`` in one shot on 300k+
    pairs allocates ~28 MB of temporary float64 arrays; chunking keeps peak
    memory O(1) while preserving exact results.
    """
    total = len(i)
    if total == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=float)
    if total <= _DIST_CHUNK:
        d = np.linalg.norm(p2[j] - p1[i], axis=1)
        keep = d <= cutoff
        j_out = orig2[j[keep]] if orig2 is not None else j[keep]
        return i[keep], j_out, d[keep]
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    d_parts: list[np.ndarray] = []
    for s in range(0, total, _DIST_CHUNK):
        e = min(s + _DIST_CHUNK, total)
        ii = i[s:e]
        jj = j[s:e]
        d = np.linalg.norm(p2[jj] - p1[ii], axis=1)
        keep = d <= cutoff
        if np.any(keep):
            i_parts.append(ii[keep])
            j_parts.append(orig2[jj[keep]] if orig2 is not None else jj[keep])
            d_parts.append(d[keep])
    if not i_parts:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=float)
    return (
        np.concatenate(i_parts),
        np.concatenate(j_parts),
        np.concatenate(d_parts),
    )


def _collapse_closest_pairs(
    i: np.ndarray,
    j: np.ndarray,
    d: np.ndarray,
    n_targets: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the shortest periodic image for each ``(i, j)`` pair."""
    if i.size == 0:
        return i, j, d
    key = i.astype(np.int64) * int(n_targets) + j.astype(np.int64)
    order = np.lexsort((d, key))
    key_sorted = key[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = key_sorted[1:] != key_sorted[:-1]
    sel = order[first]
    return i[sel], j[sel], d[sel]


class MICKDTree:
    """Reusable ghost-image ``cKDTree`` for repeated MIC distance queries.

    Building the wrapped ghost skin and KD-tree once per large system and
    reusing it across many core queries (e.g. ``Cluster.from_select`` or
    ``select_clusters_many``) reduces batch complexity from ``O(S * N log N)``
    to ``O(N log N + S * k log N)``.
    """

    __slots__ = (
        "_all_pts",
        "_full",
        "_inv_full",
        "_orig",
        "_periodic",
        "_tree",
        "cutoff",
        "natoms",
    )

    def __init__(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None = None,
        pbc: np.ndarray | bool | None = None,
        cutoff: float = 6.0,
    ) -> None:
        pos = np.asarray(positions, dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                f"positions must have shape (n, 3); got {pos.shape}."
            )
        self.natoms = len(pos)
        self.cutoff = float(cutoff)
        if self.cutoff < 0:
            raise ValueError(f"cutoff must be non-negative; got {cutoff}.")
        cell_array, periodic = _normalize_cell_pbc(cell, pbc)
        if not np.isfinite(self.cutoff) and np.any(periodic):
            raise ValueError("cutoff must be finite for periodic queries.")
        self._periodic = periodic
        if self.natoms == 0:
            self._full: np.ndarray | None = None
            self._inv_full: np.ndarray | None = None
            self._all_pts = pos
            self._orig = np.empty(0, dtype=np.intp)
            self._tree: object | None = None
            return
        from scipy.spatial import cKDTree  # type: ignore[attr-defined]

        if np.any(periodic):
            full = complete_cell(cell_array, periodic)
            self._full = full
            self._inv_full = np.linalg.inv(full)
            _, all_pts, orig = _wrap_with_ghosts(
                pos, full, periodic, self.cutoff
            )
            self._all_pts = all_pts
            self._orig = orig
        else:
            self._full = None
            self._inv_full = None
            self._all_pts = pos
            self._orig = np.arange(self.natoms, dtype=np.intp)
        self._tree = cKDTree(self._all_pts)

    def query_points(
        self,
        p1: np.ndarray,
        cutoff: float | None = None,
        *,
        workers: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return closest MIC pairs ``(i, j, d)`` between ``p1`` and tree.

        Args:
            p1: ``(m, 3)`` query coordinates.
            cutoff: Search radius (must be ``<= self.cutoff``). Defaults to
                ``self.cutoff``.
            workers: Threads passed to ``cKDTree.query_ball_point``.
        """
        p1_arr = np.asarray(p1, dtype=float)
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(f"p1 must have shape (m, 3); got {p1_arr.shape}.")
        q_cut = self.cutoff if cutoff is None else float(cutoff)
        if q_cut < 0 or self.natoms == 0 or len(p1_arr) == 0:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty, np.empty(0, dtype=float)
        if q_cut > self.cutoff + 1e-12:
            raise ValueError(
                f"Query cutoff {q_cut} exceeds MICKDTree cutoff {self.cutoff}."
            )
        if self._full is not None and self._inv_full is not None:
            frac = p1_arr @ self._inv_full
            wrapped_frac = np.where(self._periodic, frac % 1.0, frac)
            q_pts = wrapped_frac @ self._full
        else:
            q_pts = p1_arr
        assert self._tree is not None  # noqa: S101 - internal invariant
        hits = self._tree.query_ball_point(  # type: ignore[attr-defined]
            q_pts, r=q_cut, workers=_kd_workers(workers)
        )
        i, idx_all, _ = _flatten_hits(hits)
        if i.size == 0:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty, np.empty(0, dtype=float)
        i_f, j_f, d_f = _chunked_distances_and_filter(
            q_pts, self._all_pts, i, idx_all, q_cut, orig2=self._orig
        )
        return _collapse_closest_pairs(i_f, j_f, d_f, self.natoms)

    def query_all_images(
        self,
        p1: np.ndarray,
        cutoff: float | None = None,
        *,
        workers: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return every periodic image within ``cutoff`` with image coordinates.

        Unlike :meth:`query_points`, multiple periodic images of the same
        target atom are preserved and returned with their coordinates relative
        to the wrapped query frame (so ``img_pos[k] - q_wrapped[i[k]]`` is the
        exact displacement vector with norm ``d[k]``).

        Returns:
            ``(i, j_orig, d, displacements)`` where ``displacements`` has shape
            ``(M, 3)`` equal to ``target_image - query_point``.
        """
        p1_arr = np.asarray(p1, dtype=float)
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(f"p1 must have shape (m, 3); got {p1_arr.shape}.")
        q_cut = self.cutoff if cutoff is None else float(cutoff)
        if q_cut < 0 or self.natoms == 0 or len(p1_arr) == 0:
            empty = np.empty(0, dtype=np.intp)
            return (
                empty,
                empty,
                np.empty(0, dtype=float),
                np.empty((0, 3), dtype=float),
            )
        if q_cut > self.cutoff + 1e-12:
            raise ValueError(
                f"Query cutoff {q_cut} exceeds MICKDTree cutoff {self.cutoff}."
            )
        if self._full is not None and self._inv_full is not None:
            frac = p1_arr @ self._inv_full
            wrapped_frac = np.where(self._periodic, frac % 1.0, frac)
            q_pts = wrapped_frac @ self._full
        else:
            q_pts = p1_arr
        assert self._tree is not None  # noqa: S101 - internal invariant
        hits = self._tree.query_ball_point(  # type: ignore[attr-defined]
            q_pts, r=q_cut, workers=_kd_workers(workers)
        )
        i, idx_all, _ = _flatten_hits(hits)
        if i.size == 0:
            empty = np.empty(0, dtype=np.intp)
            return (
                empty,
                empty,
                np.empty(0, dtype=float),
                np.empty((0, 3), dtype=float),
            )
        disp = self._all_pts[idx_all] - q_pts[i]
        d = np.linalg.norm(disp, axis=1)
        keep = d <= q_cut
        return i[keep], self._orig[idx_all[keep]], d[keep], disp[keep]


PeriodicImageTree = MICKDTree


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

    Combines a :class:`MICKDTree` for fast radius / steric-clash queries with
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
        self._tree = MICKDTree(pos, cell=cell_arr, pbc=periodic, cutoff=cutoff)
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
        """Query atoms within ``radius`` of ``centers`` under MIC.

        Args:
            centers: ``(m, 3)`` (or single ``(3,)``) Cartesian query points.
            radius: Search radius (``<= self.cutoff``). Defaults to
                ``self.cutoff``.
            workers: Threads passed to ``cKDTree.query_ball_point``.
            return_distances: If True (default), return ``(i, j, d)``;
                otherwise return ``(i, j)``.
            return_all_images: If True, keep all periodic images and return
                ``(i, j, d, displacements)``.
        """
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
        """Return True if any query atom clashes sterically with indexed atoms.

        Two atoms clash when ``d < scale * (r_cov(Z_q) + r_cov(Z_t))``.
        """
        from ase.data import covalent_radii as cov_r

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
        q_rad = cov_r[q_num]
        max_r = float(np.max(q_rad) + np.max(cov_r[self._numbers])) * float(
            scale
        )
        if max_r <= 0.0:
            return False
        if max_r <= self.cutoff:
            i, j, d = self._tree.query_points(q_pos, cutoff=max_r)
        else:
            i, j, d = mic_pairs_within(
                q_pos,
                self._positions,
                cell=self.cell if np.any(self.pbc) else None,
                pbc=self.pbc,
                cutoff=max_r,
            )
        if i.size == 0:
            return False
        if exclude_indices is not None:
            excl = np.asarray(exclude_indices, dtype=np.intp).ravel()
            if excl.size:
                keep = ~np.isin(j, excl)
                i, j, d = i[keep], j[keep], d[keep]
                if i.size == 0:
                    return False
        thresh = (q_rad[i] + cov_r[self._numbers[j]]) * float(scale)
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


def aabb_mic_candidates(
    positions: np.ndarray,
    seeds: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Return atom indices that may lie within ``cutoff`` of any seed.

    Uses a zero-KD-tree vectorized box / Cauchy-Schwarz fractional filter
    guaranteed to have zero false negatives for any non-periodic, orthogonal
    or triclinic cell.
    """
    n = len(positions)
    if n == 0 or len(seeds) == 0:
        return np.empty(0, dtype=np.intp)
    periodic = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
    if not np.any(periodic):
        lo = seeds.min(axis=0) - cutoff - 1e-6
        hi = seeds.max(axis=0) + cutoff + 1e-6
        mask = (
            (positions[:, 0] >= lo[0])
            & (positions[:, 0] <= hi[0])
            & (positions[:, 1] >= lo[1])
            & (positions[:, 1] <= hi[1])
            & (positions[:, 2] >= lo[2])
            & (positions[:, 2] <= hi[2])
        )
        return np.flatnonzero(mask)
    if len(seeds) > 64:
        _, j, _ = mic_pairs_within(
            seeds, positions, cell=cell, pbc=periodic, cutoff=cutoff + 1e-6
        )
        return np.unique(j)
    try:
        full = complete_cell(cell, periodic)
        inv_full = np.linalg.inv(full)
    except (ValueError, np.linalg.LinAlgError):
        return np.arange(n, dtype=np.intp)
    recip_norms = np.linalg.norm(inv_full, axis=0)
    df = cutoff * recip_norms + 1e-6
    f_all = positions @ inv_full
    f_seed = seeds @ inv_full
    active = np.arange(n, dtype=np.intp)
    axis_order = [k for k in range(3) if not periodic[k]] + [
        k for k in range(3) if periodic[k]
    ]
    for k in axis_order:
        if len(active) == 0:
            break
        fk = f_all[active, k]
        sk = f_seed[:, k]
        if not periodic[k]:
            lo_k = float(sk.min()) - float(df[k])
            hi_k = float(sk.max()) + float(df[k])
            keep = (fk >= lo_k) & (fk <= hi_k)
        else:
            if float(df[k]) >= 0.5:
                continue
            fk_w = fk % 1.0
            sk_w = sk % 1.0
            diff = np.abs(((fk_w[:, None] - sk_w[None, :] + 0.5) % 1.0) - 0.5)
            keep = np.any(diff <= float(df[k]), axis=1)
        active = active[keep]
    return active


def complete_cell(cell: np.ndarray, periodic: np.ndarray) -> np.ndarray:
    """Return a full-rank cell whose periodic rows equal ``cell``.

    Non-periodic rows are never used for images, so they are replaced by
    unit vectors orthogonal to the periodic rows when that is needed to make
    the matrix invertible.

    Args:
        cell: ``(3, 3)`` cell matrix with lattice vectors as rows.
        periodic: ``(3,)`` boolean periodic flags.

    Returns:
        ``(3, 3)`` full-rank cell matrix.

    Raises:
        ValueError: If the periodic cell vectors are linearly dependent.
    """
    full = np.array(cell, dtype=float)
    if full.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3); got {full.shape}.")
    periodic = np.asarray(periodic, dtype=bool).reshape(3)
    if np.linalg.matrix_rank(full[periodic]) < int(periodic.sum()):
        raise ValueError("The periodic cell vectors are linearly dependent.")
    if np.linalg.matrix_rank(full) == 3:
        return full
    basis = full[periodic]
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    complement = vt[len(basis) :]
    full[np.flatnonzero(~periodic)] = complement[: int((~periodic).sum())]
    return full


def lattice_shifts(
    cell: np.ndarray,
    periodic: np.ndarray,
    reach: float,
) -> np.ndarray:
    """Return integer image shifts that may bring a wrapped vector within reach.

    For a vector with fractional coordinate ``f_k`` in ``[-0.5, 0.5]`` along a
    periodic axis ``k``, ``|x + s @ cell| >= |f_k + s_k| * h_k`` where ``h_k``
    is the spacing of the lattice planes normal to the reciprocal vector
    ``b_k``.  Hence only ``|s_k| <= reach / h_k + 0.5`` can matter.

    Args:
        cell: ``(3, 3)`` full-rank cell matrix.
        periodic: ``(3,)`` periodic flags.
        reach: Search radius in Angstrom.

    Returns:
        ``(n_shifts, 3)`` float array of integer lattice shifts.
    """
    reciprocal = np.linalg.inv(cell).T  # row k of reciprocal is b_k
    nmax = np.ceil(reach * np.linalg.norm(reciprocal, axis=1) + 0.5)
    nmax = np.where(periodic, nmax, 0).astype(int)
    grid = np.meshgrid(*[np.arange(-k, k + 1) for k in nmax], indexing="ij")
    return np.column_stack([g.reshape(-1) for g in grid]).astype(float)


def _kd_workers(workers: int) -> int:
    """Translate our ``workers`` convention (<=0 means all cores) for scipy."""
    workers = int(workers)
    return -1 if workers <= 0 else workers


def _normalize_cell_pbc(
    cell: np.ndarray | None,
    pbc: np.ndarray | bool | None,
) -> tuple[np.ndarray, np.ndarray]:
    if cell is None:
        cell_array = np.zeros((3, 3), dtype=float)
    else:
        cell_array = np.asarray(cell, dtype=float)
        if cell_array.shape != (3, 3):
            raise ValueError(
                f"cell must have shape (3, 3); got {cell_array.shape}."
            )
    nonzero = np.any(cell_array != 0.0, axis=1)
    if pbc is None:
        pbc_arr = nonzero
    elif isinstance(pbc, bool | np.bool_):
        pbc_arr = np.full(3, bool(pbc), dtype=bool) & nonzero
    else:
        pbc_arr = np.asarray(pbc, dtype=bool).reshape(3) & nonzero
    return cell_array, pbc_arr


def _flatten_hits(
    hits: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten per-point hit lists into ``(i, j, counts)`` arrays."""
    counts = np.fromiter((len(h) for h in hits), dtype=np.intp, count=len(hits))
    total = int(counts.sum())
    if total == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, counts
    i = np.repeat(np.arange(len(hits), dtype=np.intp), counts)
    j = np.fromiter((x for h in hits for x in h), dtype=np.intp, count=total)
    return i, j, counts


def _wrap_with_ghosts(
    points: np.ndarray,
    full: np.ndarray,
    periodic: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap ``points`` and generate boundary-skin periodic ghost images.

    Returns:
        ``(wrapped_points, all_points, orig_indices)`` where ``all_points``
        concatenates ``wrapped_points`` with the ghost images and
        ``orig_indices[k]`` maps row ``k`` of ``all_points`` back to its
        original atom index.
    """
    n = len(points)
    inv_full = np.linalg.inv(full)
    frac = points @ inv_full
    wrapped_frac = np.where(periodic, frac % 1.0, frac)
    wrapped_pos = wrapped_frac @ full
    if not np.any(periodic):
        return wrapped_pos, wrapped_pos, np.arange(n, dtype=np.intp)

    # Column k of inv(full) is the reciprocal vector dual to axis k, so the
    # fractional difference along axis k is bounded by cutoff * ||b_k||.
    recip_norms = np.linalg.norm(inv_full, axis=0)
    skin = np.where(periodic, cutoff * recip_norms + 1e-7, 0.0)
    shifts = lattice_shifts(full, periodic, cutoff + 1e-6)

    pts_list = [wrapped_pos]
    orig_list = [np.arange(n, dtype=np.intp)]
    for s in shifts:
        if not np.any(s):
            continue
        mask = np.ones(n, dtype=bool)
        for k in range(3):
            if not periodic[k]:
                continue
            sk = float(s[k])
            if sk > 0:
                mask &= wrapped_frac[:, k] <= 1.0 + skin[k] - sk
            elif sk < 0:
                mask &= wrapped_frac[:, k] >= -skin[k] - sk
        idx = np.flatnonzero(mask)
        if idx.size:
            pts_list.append(wrapped_pos[idx] + (s @ full))
            orig_list.append(idx)
    if len(pts_list) == 1:
        return wrapped_pos, wrapped_pos, orig_list[0]
    return wrapped_pos, np.vstack(pts_list), np.concatenate(orig_list)


def _all_mic_pairs(
    p1: np.ndarray,
    p2: np.ndarray,
    cell_array: np.ndarray,
    periodic: np.ndarray,
    cutoff: float,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return every minimum-image pair image ``(i, j, d)`` within ``cutoff``.

    Multiple periodic images of the same ``(i, j)`` pair are returned as
    separate rows; callers that only need the closest image must collapse by
    ``(i, j)`` (see :func:`mic_pairs_within`).
    """
    m, n = len(p1), len(p2)
    empty_i = np.empty(0, dtype=np.intp)
    if m == 0 or n == 0 or cutoff < 0:
        return empty_i, empty_i, np.empty(0, dtype=float)
    from scipy.spatial import cKDTree  # type: ignore[attr-defined]

    kd_workers = _kd_workers(workers)
    if not np.any(periodic):
        tree = cKDTree(p2)
        hits = tree.query_ball_point(p1, r=cutoff, workers=kd_workers)
        i, j, _ = _flatten_hits(hits)
        return _chunked_distances_and_filter(p1, p2, i, j, cutoff)

    full = complete_cell(cell_array, periodic)
    inv_full = np.linalg.inv(full)
    frac1 = p1 @ inv_full
    w1 = np.where(periodic, frac1 % 1.0, frac1) @ full
    _, all_pts, orig2 = _wrap_with_ghosts(p2, full, periodic, cutoff)
    tree = cKDTree(all_pts)
    hits = tree.query_ball_point(w1, r=cutoff, workers=kd_workers)
    i, idx_all, _ = _flatten_hits(hits)
    return _chunked_distances_and_filter(
        w1, all_pts, i, idx_all, cutoff, orig2=orig2
    )


def mic_pairs_within(
    p1: np.ndarray,
    p2: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    cutoff: float = 6.0,
    *,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find closest minimum-image distances between ``p1`` and ``p2``.

    Handles non-periodic systems, fully periodic triclinic cells and mixed
    PBC (e.g. slabs with ``pbc=[True, True, False]``).  Each reachable pair
    ``(i, j)`` is returned once with its shortest periodic image distance.

    Args:
        p1: ``(m, 3)`` query points.
        p2: ``(n, 3)`` target points.
        cell: Optional ``(3, 3)`` cell matrix (rows are lattice vectors).
        pbc: Optional per-axis ``(3,)`` boolean flags or a single bool. When
            ``None`` every non-zero cell vector is treated as periodic.
        cutoff: Maximum distance in Angstrom.
        workers: Threads passed to ``cKDTree.query_ball_point`` (``1`` = serial,
            ``<= 0`` = all CPUs).

    Returns:
        ``(i, j, d)`` intp/intp/float arrays sorted by ``(i, j)``.
    """
    p1_arr = np.asarray(p1, dtype=float)
    p2_arr = np.asarray(p2, dtype=float)
    if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
        raise ValueError(f"p1 must have shape (m, 3); got {p1_arr.shape}.")
    if p2_arr.ndim != 2 or p2_arr.shape[1] != 3:
        raise ValueError(f"p2 must have shape (n, 3); got {p2_arr.shape}.")
    cutoff = float(cutoff)
    if not np.isfinite(cutoff) and pbc is not None:
        raise ValueError("cutoff must be finite for periodic queries.")
    cell_array, periodic = _normalize_cell_pbc(cell, pbc)
    i, j, d = _all_mic_pairs(
        p1_arr, p2_arr, cell_array, periodic, cutoff, workers
    )
    return _collapse_closest_pairs(i, j, d, len(p2_arr))


def mic_self_pairs_within(
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    cutoff: float = 6.0,
    *,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all periodic/non-periodic point pairs within ``cutoff``.

    Unlike :func:`mic_pairs_within`, this keeps distinct periodic images
    (including self-images ``i == j`` with non-zero lattice shift) so callers
    such as :func:`graphatoms.geometry.bond_list` can apply element-pair
    cutoffs and detect invalid self-loop bonds in tiny periodic cells.

    Returns:
        ``(i, j, d)`` arrays with one entry per image pair within ``cutoff``.
    """
    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (n, 3); got {pos.shape}.")
    n = len(pos)
    empty_i = np.empty(0, dtype=np.intp)
    if n == 0 or cutoff < 0:
        return empty_i, empty_i, np.empty(0, dtype=float)
    from scipy.spatial import cKDTree  # type: ignore[attr-defined]

    cell_array, periodic = _normalize_cell_pbc(cell, pbc)
    if not np.any(periodic):
        tree = cKDTree(pos)
        pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
        if len(pairs) == 0:
            return empty_i, empty_i, np.empty(0, dtype=float)
        i = pairs[:, 0].astype(np.intp, copy=False)
        j = pairs[:, 1].astype(np.intp, copy=False)
        return _chunked_distances_and_filter(pos, pos, i, j, cutoff)

    full = complete_cell(cell_array, periodic)
    w, all_pts, orig = _wrap_with_ghosts(pos, full, periodic, cutoff)
    tree_base = cKDTree(w)
    pairs0 = tree_base.query_pairs(r=cutoff, output_type="ndarray")
    i0 = pairs0[:, 0].astype(np.intp, copy=False)
    j0 = pairs0[:, 1].astype(np.intp, copy=False)
    i0_f, j0_f, d0_f = _chunked_distances_and_filter(w, w, i0, j0, cutoff)
    i_parts = [i0_f]
    j_parts = [j0_f]
    d_parts = [d0_f]

    if len(all_pts) > n:
        ghost_pts = all_pts[n:]
        ghost_orig = orig[n:]
        kd_workers = _kd_workers(workers)
        hits = tree_base.query_ball_point(
            ghost_pts, r=cutoff, workers=kd_workers
        )
        g_idx, b_idx, _ = _flatten_hits(hits)
        if g_idx.size:
            og = ghost_orig[g_idx]
            # Keep one direction of every unordered pair: base <= ghost_orig.
            # Self-images (og == b_idx) are kept for both +s and -s images.
            keep_dir = b_idx <= og
            b_idx = b_idx[keep_dir]
            g_idx = g_idx[keep_dir]
            b_f, g_f, d1_f = _chunked_distances_and_filter(
                w, ghost_pts, b_idx, g_idx, cutoff, orig2=ghost_orig
            )
            i_parts.append(b_f)
            j_parts.append(g_f)
            d_parts.append(d1_f)

    i_all = np.concatenate(i_parts)
    j_all = np.concatenate(j_parts)
    d_all = np.concatenate(d_parts)
    return i_all, j_all, d_all
