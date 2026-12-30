"""Geometric inner/outer (bulk vs surface) atom classification."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from ase.cell import Cell
from ase.data import covalent_radii as COV_R

from graphatoms.geometry.sample import antipodal_fibonacci_lattice

if TYPE_CHECKING:
    from scipy import sparse as sp

__all__ = [
    "atom_exposure_fraction",
    "check_atom_is_inner",
    "check_atoms_is_inner",
]


def _normalize_pbc_mask(
    cell_array: np.ndarray,
    pbc: np.ndarray | bool | None,
) -> np.ndarray:
    nonzero = cell_array.any(axis=1)
    if pbc is None:
        return nonzero
    if isinstance(pbc, bool | np.bool_):
        return np.full(3, bool(pbc), dtype=bool) & nonzero
    return np.asarray(pbc, dtype=bool).reshape(3) & nonzero


def check_atom_is_inner(
    index: int,
    numbers: np.ndarray,
    geometry: np.ndarray,
    adjacency_array: sp.csr_matrix | sp.spmatrix | sp.sparray,
    cell: Cell | np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
) -> bool:
    """Check whether atom ``index`` is geometrically buried (inner).

    Samples an inversion-symmetric antipodal Fibonacci mesh on the covalent
    sphere of atom ``index`` and checks whether every mesh point is occluded
    by at least one bonded neighbor ``j`` (i.e. ``||p - x_j|| <= r_i + r_j``),
    including non-zero periodic self-images on tiny primitive cells.

    Args:
        index: The index of the atom.
        numbers: ``(N,)`` atomic numbers.
        geometry: ``(N, 3)`` atomic Cartesian coordinates.
        adjacency_array: One row ``(1, N)`` of the symmetric adjacency matrix.
        cell: Optional periodic cell.
        pbc: Optional ``(3,)`` periodic flags or scalar bool. Defaults to
            ``None`` (all non-zero cell axes treated as periodic).

    Returns:
        ``True`` if atom ``index`` is completely occluded by its neighbors.
    """
    from scipy import sparse as sp

    geometry = np.asarray(geometry, dtype=float)
    numbers = np.asarray(numbers, dtype=int)
    n = len(numbers)
    if index < 0:
        index += n
    if index < 0 or index >= n:
        raise IndexError(
            f"Atom index {index} out of bounds for system of size {n}."
        )
    if n > 0 and (int(numbers.min()) < 0 or int(numbers.max()) >= len(COV_R)):
        raise ValueError(
            f"Atomic numbers must lie in [0, {len(COV_R) - 1}], "
            f"got [{int(numbers.min())}, {int(numbers.max())}]."
        )
    nbr = sp.csr_matrix(adjacency_array, copy=True)
    nbr.eliminate_zeros()
    if nbr.shape != (1, n):
        raise ValueError(
            "adjacency_array must be one row of the symmetric adjacency "
            f"matrix with shape (1, {n}); got {nbr.shape}."
        )
    cell_arr = (
        np.zeros((3, 3), dtype=float)
        if cell is None
        else np.asarray(cell, dtype=float)
    )
    periodic = _normalize_pbc_mask(cell_arr, pbc)
    is_per = bool(periodic.any())

    if is_per:
        idxs_neighbor = np.unique(nbr.indices)
    else:
        idxs_neighbor = np.setdiff1d(nbr.indices, [index])
    if len(idxs_neighbor) == 0:
        return False
    # An isolated non-periodic atom with <= 2 neighbors (e.g., central C in
    # linear CO2/HCN/C2H2) has an exposed equatorial band and cannot be a
    # 3D-buried bulk atom. Periodic surfaces/bulks are untouched.
    if not is_per and len(idxs_neighbor) <= 2:
        return False

    if is_per and np.linalg.matrix_rank(cell_arr[periodic]) < int(
        periodic.sum()
    ):
        from ase.neighborlist import primitive_neighbor_list

        r_i = float(COV_R[numbers[index]])
        r_nbrs = np.asarray(COV_R[numbers[idxs_neighbor]], dtype=float)
        unit = antipodal_fibonacci_lattice(1000)
        p1 = geometry[index] + unit * r_i
        p2 = np.atleast_2d(geometry[idxs_neighbor])
        cutoff = float(np.max(r_nbrs)) + r_i
        self_pos_arr = np.flatnonzero(idxs_neighbor == index)
        self_tgt = int(self_pos_arr[0]) if self_pos_arr.size else -1
        all_pos = np.vstack([p1, p2])
        i_all, j_all, d_all, D_all = primitive_neighbor_list(
            "ijdD",
            pbc=periodic,
            cell=cell_arr,
            positions=all_pos,
            cutoff=cutoff,
        )
        n_mesh = len(p1)
        cross = (i_all < n_mesh) & (j_all >= n_mesh)
        src = i_all[cross]
        tgt = j_all[cross] - n_mesh
        d = d_all[cross]
        if len(d) == 0:
            return False
        atom_vec = unit[src] * r_i + D_all[cross]
        hemi_ok = np.einsum("ij,ij->i", atom_vec, unit[src]) >= -1e-12
        if self_tgt >= 0:
            atom_dist2 = np.einsum("ij,ij->i", atom_vec, atom_vec)
            disp_ok = hemi_ok & ((tgt != self_tgt) | (atom_dist2 > 1e-12))
        else:
            disp_ok = hemi_ok
        pair_cut = r_i + r_nbrs[tgt]
        ok = disp_ok & (d <= pair_cut + 1e-12)
        if not np.any(ok):
            return False
        covered = np.zeros(len(p1), dtype=bool)
        covered[src[ok]] = True
        return bool(covered.all())

    # Vectorized single-atom evaluation via _eval_atom_exposed_fraction (~50x
    # faster than building a 1000-point KDTree per atom).
    full, inv_full = _prepare_inner_cell(cell_arr, periodic)
    radius = np.asarray(COV_R[numbers], dtype=float)
    unit_T = _CACHED_UNIT_T
    indptr = np.zeros(n + 1, dtype=np.intp)
    indptr[index + 1 :] = len(idxs_neighbor)
    exposed = _eval_atom_exposed_fraction(
        np.array([index], dtype=np.intp),
        indptr,
        idxs_neighbor.astype(np.intp, copy=False),
        geometry,
        radius,
        full,
        inv_full,
        periodic,
        unit_T,
        64,
    )
    return bool(exposed[0] <= 0.0)


_CACHED_UNIT_T: np.ndarray = np.ascontiguousarray(
    antipodal_fibonacci_lattice(1000).T
)

# Exposure assigned to non-periodic atoms with <= 2 bonded neighbours whose
# hemispheric-occlusion estimate is exactly zero (e.g. the centre of linear
# CO2 / HCN / C2H2: two antipodal neighbours each occlude a full hemisphere).
# One sampling direction, i.e. "exposed below the sampling resolution": such
# atoms stay outer at the default threshold without inflating downstream
# solvent-accessible areas.
_LINEAR_EXPOSURE_FLOOR: float = 1.0 / float(_CACHED_UNIT_T.shape[1])


def _prepare_inner_cell(
    cell_array: np.ndarray,
    periodic: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not periodic.any():
        return None, None
    from ase.geometry import minkowski_reduce

    from graphatoms.geometry._neighbors_builtin import (
        _orthogonal_periodic_cell,
    )

    ortho = _orthogonal_periodic_cell(cell_array, periodic)
    p_idx = np.flatnonzero(periodic)
    if len(p_idx) >= 2:
        if len(p_idx) == 3:
            rcell, _ = minkowski_reduce(ortho)
            full = np.asarray(rcell, dtype=float)
        else:
            rcell, _ = minkowski_reduce(ortho, pbc=periodic)  # type: ignore[arg-type]
            full = _orthogonal_periodic_cell(
                np.asarray(rcell, dtype=float), periodic
            )
    else:
        full = ortho
    return full, np.linalg.inv(full)


def _spatial_occlusion_csr(
    numbers: np.ndarray,
    geometry: np.ndarray,
    adj: sp.csr_matrix | sp.csr_array,
    cell_array: np.ndarray,
    periodic: np.ndarray,
    occlusion_cutoff: float | None = None,
) -> sp.csr_matrix:
    """Augment bonded adjacency with non-bonded occluding spatial neighbors."""
    from scipy import sparse as sp_mod

    from graphatoms.geometry.neighbors import mic_self_pairs_within

    n = len(numbers)
    if n == 0:
        return sp_mod.csr_matrix((0, 0), dtype=bool)
    max_r = float(np.max(COV_R[numbers]))
    cut = (
        float(occlusion_cutoff)
        if occlusion_cutoff is not None
        else 3.0 * max_r + 1e-6
    )
    if not np.isfinite(cut) or cut <= 0.0:
        raise ValueError(
            f"occlusion_cutoff must be finite > 0, got {occlusion_cutoff!r}."
        )
    i_p, j_p, _ = mic_self_pairs_within(
        geometry,
        cell=cell_array if periodic.any() else None,
        pbc=periodic if periodic.any() else False,
        cutoff=cut,
    )
    if i_p.size == 0:
        return sp_mod.csr_matrix(adj, dtype=bool)
    rows = np.concatenate([i_p, j_p])
    cols = np.concatenate([j_p, i_p])
    spatial = sp_mod.csr_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n)
    )
    merged = sp_mod.csr_matrix(adj, dtype=bool) + spatial
    merged.sum_duplicates()
    merged.eliminate_zeros()
    merged.sort_indices()
    return merged


def _accumulate_coverage(
    covered: np.ndarray,
    src_local: np.ndarray,
    dst: np.ndarray,
    vec: np.ndarray,
    r_block: np.ndarray,
    radius: np.ndarray,
    unit_T: np.ndarray,
    dot_step: int,
) -> None:
    """OR sphere coverage for a sorted chunk of neighbor vectors."""
    n_pairs = len(src_local)
    for start in range(0, n_pairs, dot_step):
        stop = min(start + dot_step, n_pairs)
        s = src_local[start:stop]
        v = vec[start:stop]
        r_s = r_block[s]
        r_d = radius[dst[start:stop]]
        c_pair = r_s + r_d
        v2 = np.einsum("ij,ij->i", v, v)
        inv_2rs = 0.5 / r_s
        # Occlusion condition: ||v - r_s u||^2 <= (r_s + r_d)^2
        #   <=> v^2 + r_s^2 - 2 r_s (v . u) <= c_pair^2
        #   <=> v . u >= (v^2 + r_s^2 - c_pair^2) / (2 r_s)
        # Also restrict each neighbor to occlude only the forward hemisphere
        # (v . u >= 0) so a single large neighbor with d_ij <= r_j (e.g. a
        # terminal hydride La-H) cannot engulf the entire test sphere of i.
        lo = np.maximum((v2 + r_s * r_s - c_pair * c_pair) * inv_2rs, 0.0)
        dots = v @ unit_T
        hit = dots >= lo[:, None] - 1e-12
        heads = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        covered[s[heads]] |= np.logical_or.reduceat(hit, heads, axis=0)


def _eval_atom_exposed_fraction(
    atom_ids: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    geometry: np.ndarray,
    radius: np.ndarray,
    full: np.ndarray | None,
    inv_full: np.ndarray | None,
    periodic: np.ndarray,
    unit_T: np.ndarray,
    dot_step: int,
) -> np.ndarray:
    """Return exposed solid-angle fraction in ``[0.0, 1.0]`` per atom."""
    from graphatoms.geometry.neighbors import lattice_shifts

    m = len(atom_ids)
    if m == 0:
        return np.zeros(0, dtype=float)
    starts = indptr[atom_ids]
    ends = indptr[atom_ids + 1]
    counts = ends - starts
    total_pairs = int(counts.sum())
    if total_pairs == 0:
        return np.ones(m, dtype=float)
    src_local = np.repeat(np.arange(m, dtype=np.intp), counts)
    dst = np.concatenate(
        [
            indices[int(s) : int(e)]
            for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
            if e > s
        ]
    ).astype(np.intp, copy=False)
    src_global = atom_ids[src_local]
    is_per = full is not None and inv_full is not None
    if not is_per:
        keep = src_global != dst
        if not np.any(keep):
            return np.ones(m, dtype=float)
        src_local = src_local[keep]
        src_global = src_global[keep]
        dst = dst[keep]

    r_block = radius[atom_ids]
    has_nbr = np.zeros(m, dtype=bool)
    has_nbr[src_local] = True

    vec = geometry[dst] - geometry[src_global]
    covered = np.zeros((m, unit_T.shape[1]), dtype=bool)
    if is_per:
        assert full is not None and inv_full is not None  # noqa: S101
        frac = vec @ inv_full
        frac = np.where(periodic, np.round(frac), 0.0)
        vec = vec - frac @ full
        # Maximum distance between atom centers for any sphere point to overlap
        # is (r_s + r_d) + r_s = 2 r_s + r_d.
        reach = 2.0 * r_block[src_local] + radius[dst]
        reach_sq = reach * reach + 1e-9
        is_self = src_global == dst
        shifts = lattice_shifts(full, periodic, float(reach.max()) + 1e-6)
        shift_vecs = shifts @ full
        for sv in shift_vecs:
            cand = vec + sv
            cand_sq = np.einsum("ij,ij->i", cand, cand)
            ok = cand_sq <= reach_sq
            if np.any(is_self):
                ok &= (~is_self) | (cand_sq > 1e-12)
            if not np.any(ok):
                continue
            _accumulate_coverage(
                covered,
                src_local[ok],
                dst[ok],
                cand[ok],
                r_block,
                radius,
                unit_T,
                dot_step,
            )
    else:
        _accumulate_coverage(
            covered,
            src_local,
            dst,
            vec,
            r_block,
            radius,
            unit_T,
            dot_step,
        )
    frac_exposed = 1.0 - covered.mean(axis=1)
    return np.where(has_nbr, frac_exposed, 1.0)


def _eval_atom_indices(
    atom_ids: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    geometry: np.ndarray,
    radius: np.ndarray,
    full: np.ndarray | None,
    inv_full: np.ndarray | None,
    periodic: np.ndarray,
    unit_T: np.ndarray,
    dot_step: int,
    max_exposed_fraction: float = 0.0,
) -> np.ndarray:
    """Evaluate ``is_inner`` for an arbitrary subset of atom indices."""
    exposed = _eval_atom_exposed_fraction(
        atom_ids,
        indptr,
        indices,
        geometry,
        radius,
        full,
        inv_full,
        periodic,
        unit_T,
        dot_step,
    )
    if max_exposed_fraction <= 0.0:
        return exposed <= 0.0
    return exposed <= float(max_exposed_fraction) + 1e-12


def _eval_atom_block_exposed(
    a0: int,
    a1: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    geometry: np.ndarray,
    radius: np.ndarray,
    full: np.ndarray | None,
    inv_full: np.ndarray | None,
    periodic: np.ndarray,
    unit_T: np.ndarray,
    dot_step: int,
) -> tuple[int, int, np.ndarray]:
    """Evaluate exposed fraction for contiguous atoms ``[a0, a1)``."""
    atom_ids = np.arange(a0, a1, dtype=np.intp)
    block_res = _eval_atom_exposed_fraction(
        atom_ids,
        indptr,
        indices,
        geometry,
        radius,
        full,
        inv_full,
        periodic,
        unit_T,
        dot_step,
    )
    return a0, a1, block_res


def atom_exposure_fraction(
    numbers: np.ndarray,
    geometry: np.ndarray,
    adjacency_csr_symmetric: sp.csr_matrix | sp.spmatrix | sp.sparray,
    cell: Cell | np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    chunk_size: int = 2048,
    *,
    workers: int = 1,
    target_indices: np.ndarray | Sequence[int] | None = None,
    spatial_occlusion: bool = False,
    occlusion_cutoff: float | None = None,
) -> np.ndarray:
    """Return continuous exposed solid-angle fraction in ``[0.0, 1.0]``.

    ``0.0`` means completely occluded (buried inner atom); ``1.0`` means
    completely unoccluded (isolated atom).  Setting ``spatial_occlusion=True``
    includes non-bonded spatial neighbors within the overlap shell so
    subsurface atoms occluded by non-bonded overlayers are recognized.
    """
    from scipy import sparse as sp

    geometry = np.asarray(geometry, dtype=float)
    numbers = np.asarray(numbers, dtype=int)
    n = len(numbers)
    if geometry.shape != (n, 3):
        raise ValueError(
            f"geometry must have shape ({n}, 3); got {geometry.shape}."
        )
    if n > 0 and (int(numbers.min()) < 0 or int(numbers.max()) >= len(COV_R)):
        raise ValueError(
            f"Atomic numbers must lie in [0, {len(COV_R) - 1}], "
            f"got [{int(numbers.min())}, {int(numbers.max())}]."
        )
    target_arr: np.ndarray | None = None
    if target_indices is not None:
        target_arr = np.asarray(target_indices, dtype=np.intp).ravel()
        if target_arr.size and (
            int(target_arr.min()) < 0 or int(target_arr.max()) >= n
        ):
            raise IndexError(
                f"target_indices out of bounds for system of size {n}."
            )
    if isinstance(adjacency_csr_symmetric, (sp.csr_matrix, sp.csr_array)):
        adj = adjacency_csr_symmetric
        has_explicit_zeros = bool(adj.nnz and np.any(adj.data == 0))
        if not adj.has_canonical_format or has_explicit_zeros:
            adj = adj.copy()
            adj.sum_duplicates()
            adj.eliminate_zeros()
            adj.sort_indices()
    else:
        adj = sp.csr_matrix(adjacency_csr_symmetric, copy=True)
        adj.sum_duplicates()
        adj.eliminate_zeros()
        adj.sort_indices()
    if adj.shape != (n, n):
        raise ValueError(
            f"adjacency_csr_symmetric must have shape ({n}, {n}); "
            f"got {adj.shape}."
        )
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")
    cell_array = np.zeros((3, 3)) if cell is None else np.asarray(cell, float)
    if cell_array.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3); got {cell_array.shape}")
    periodic = _normalize_pbc_mask(cell_array, pbc)

    if spatial_occlusion and n > 0:
        adj = _spatial_occlusion_csr(
            numbers,
            geometry,
            adj,
            cell_array,
            periodic,
            occlusion_cutoff=occlusion_cutoff,
        )

    if target_arr is not None:
        if target_arr.size == 0 or n == 0 or adj.nnz == 0:
            return np.ones(len(target_arr), dtype=float)
    elif n == 0 or adj.nnz == 0:
        return np.ones(n, dtype=float)

    if periodic.any() and np.linalg.matrix_rank(cell_array[periodic]) < int(
        periodic.sum()
    ):
        eval_ids = range(n) if target_arr is None else target_arr.tolist()
        return np.asarray(
            [
                0.0
                if check_atom_is_inner(
                    i,
                    numbers,
                    geometry,
                    adj[[i]],
                    Cell.new(cell_array),
                    pbc=periodic,
                )
                else 1.0
                for i in eval_ids
            ],
            dtype=float,
        )

    full, inv_full = _prepare_inner_cell(cell_array, periodic)
    radius = np.asarray(COV_R[numbers], dtype=float)
    unit_T = _CACHED_UNIT_T

    atom_block = 256
    dot_step = min(int(chunk_size), 64)
    indptr = adj.indptr
    indices = adj.indices
    if target_arr is not None:
        m_tot = len(target_arr)
        result = np.ones(m_tot, dtype=float)
        for s0 in range(0, m_tot, atom_block):
            s1 = min(s0 + atom_block, m_tot)
            result[s0:s1] = _eval_atom_exposed_fraction(
                target_arr[s0:s1],
                indptr,
                indices,
                geometry,
                radius,
                full,
                inv_full,
                periodic,
                unit_T,
                dot_step,
            )
        if not bool(periodic.any()):
            deg_t = indptr[target_arr + 1] - indptr[target_arr]
            lin_mask = (deg_t <= 2) & (result <= 0.0)
            if np.any(lin_mask):
                result[lin_mask] = _LINEAR_EXPOSURE_FLOOR
        return result
    blocks = [(a0, min(a0 + atom_block, n)) for a0 in range(0, n, atom_block)]
    result = np.ones(n, dtype=float)
    if workers == 1 or len(blocks) <= 1:
        for a0, a1 in blocks:
            _, _, block_exp = _eval_atom_block_exposed(
                a0,
                a1,
                indptr,
                indices,
                geometry,
                radius,
                full,
                inv_full,
                periodic,
                unit_T,
                dot_step,
            )
            result[a0:a1] = block_exp
    else:
        from graphatoms.parallel._exec import _thread_executor

        n_workers = None if int(workers) <= 0 else int(workers)
        with _thread_executor(nworkers=n_workers, thread_limit=1) as executor:
            futures = executor.map(
                lambda blk: _eval_atom_block_exposed(
                    blk[0],
                    blk[1],
                    indptr,
                    indices,
                    geometry,
                    radius,
                    full,
                    inv_full,
                    periodic,
                    unit_T,
                    dot_step,
                ),
                blocks,
            )
            for a0, a1, block_exp in futures:
                result[a0:a1] = block_exp
    if not bool(periodic.any()):
        deg_all = np.diff(indptr)
        lin_mask = (deg_all <= 2) & (result <= 0.0)
        if np.any(lin_mask):
            result[lin_mask] = _LINEAR_EXPOSURE_FLOOR
    return result


def check_atoms_is_inner(
    numbers: np.ndarray,
    geometry: np.ndarray,
    adjacency_csr_symmetric: sp.csr_matrix | sp.spmatrix | sp.sparray,
    cell: Cell | np.ndarray | None = None,
    pbc: np.ndarray | bool | None = None,
    chunk_size: int = 2048,
    *,
    workers: int = 1,
    target_indices: np.ndarray | Sequence[int] | None = None,
    max_exposed_fraction: float = 0.0,
    spatial_occlusion: bool = False,
    occlusion_cutoff: float | None = None,
) -> np.ndarray:
    """Vectorized :func:`check_atom_is_inner` for every atom at once.

    The result matches calling :func:`check_atom_is_inner` for each atom with
    the matching row of ``adjacency_csr_symmetric`` and the same ``pbc``,
    while constructing the inversion-symmetric sphere mesh once.

    Args:
        numbers: ``(N,)`` atomic numbers.
        geometry: ``(N, 3)`` Cartesian positions.
        adjacency_csr_symmetric: ``(N, N)`` symmetric adjacency matrix that
            lists every bond in both directions, e.g. ``m + m.T``.
        cell: Optional periodic cell.
        pbc: Optional ``(3,)`` periodic flags or bool. Defaults to ``None``,
            treating every non-zero cell vector as periodic.
        chunk_size: Number of ``(atom, neighbor image)`` pairs evaluated per
            vectorized block. Defaults to ``2048``.
        workers: Number of worker threads for the chunked dot-product pass
            (``1`` runs serially, ``<= 0`` uses all CPUs).
        target_indices: When given, evaluate only these atom indices and
            return a ``(len(target_indices),)`` boolean array in the same order.
        max_exposed_fraction: Maximum exposed solid-angle fraction still
            classified as inner (``0.0`` default requires complete occlusion).
        spatial_occlusion: If ``True``, include non-bonded spatial neighbors
            when checking occlusion (e.g. subsurface atoms under overlayers).
        occlusion_cutoff: Optional cutoff (A) when ``spatial_occlusion=True``.

    Returns:
        ``(N,)`` (or ``(len(target_indices),)``) bool array, ``True`` where
        the atom is geometrically inner (buried).
    """
    max_exp = float(max_exposed_fraction)
    if not np.isfinite(max_exp) or not (0.0 <= max_exp <= 1.0):
        raise ValueError(
            "max_exposed_fraction must be in [0.0, 1.0], "
            f"got {max_exposed_fraction!r}."
        )
    exposed = atom_exposure_fraction(
        numbers=numbers,
        geometry=geometry,
        adjacency_csr_symmetric=adjacency_csr_symmetric,
        cell=cell,
        pbc=pbc,
        chunk_size=chunk_size,
        workers=workers,
        target_indices=target_indices,
        spatial_occlusion=spatial_occlusion,
        occlusion_cutoff=occlusion_cutoff,
    )
    if max_exp <= 0.0:
        return exposed <= 0.0
    return exposed <= max_exp + 1e-12


def _complete_cell(cell: np.ndarray, periodic: np.ndarray) -> np.ndarray:
    """Backward-compatible alias of :func:`complete_cell`."""
    from graphatoms.geometry.neighbors import complete_cell

    return complete_cell(cell, periodic)


def _lattice_shifts(
    cell: np.ndarray,
    periodic: np.ndarray,
    reach: float,
) -> np.ndarray:
    """Backward-compatible alias of :func:`lattice_shifts`."""
    from graphatoms.geometry.neighbors import lattice_shifts

    return lattice_shifts(cell, periodic, reach)
