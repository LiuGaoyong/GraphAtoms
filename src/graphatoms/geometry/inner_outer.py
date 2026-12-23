"""Distance calculation factory for atomic configurations."""

from collections.abc import Sequence

import numpy as np
from ase.cell import Cell
from ase.data import covalent_radii as COV_R
from scipy import sparse as sp

from graphatoms.geometry.neighbors import complete_cell, lattice_shifts
from graphatoms.geometry.sample import (
    fibonacci_lattice as inverse_3d_sphere_surface_sampling,
)


def check_atom_is_inner(  # noqa: D417
    index: int,
    numbers: np.ndarray,
    geometry: np.ndarray,
    adjacency_array: sp.csr_matrix | sp.spmatrix | sp.sparray,
    cell: Cell | None = None,
) -> bool:
    """Check whether the given atom is inner by distance.

    Args:
        index (int): the index of the atom.
        numbers (np.ndarray): the atomic number.
        geometry (np.ndarray): the atomic geometry.
        adjacency_matrix (sp.csr_matrix): the adjacency matrix.
        cell (Cell, optional): the periodic cell. Defaults to None.

    Returns:
        bool: whether the given atom is inner.
    """
    geometry = np.asarray(geometry, dtype=float)
    numbers = np.asarray(numbers)
    # The row must list *all* neighbours of `index`. `bond_list` stores each
    # bond once (upper triangle), so callers pass a row of the symmetric
    # matrix ``m + m.T``; a single upper-triangular row would miss every
    # neighbour j < index.
    nbr = sp.csr_matrix(adjacency_array)
    if nbr.shape != (1, len(numbers)):
        raise ValueError(
            "adjacency_array must be one row of the symmetric adjacency "
            f"matrix with shape (1, {len(numbers)}); got {nbr.shape}."
        )
    idxs_neighbor = np.setdiff1d(nbr.indices, [index])
    if len(idxs_neighbor) == 0:
        return False
    else:
        from graphatoms._arrayff import get_arrayff_neighbors

        # create sphere surface points sampling
        mesh = inverse_3d_sphere_surface_sampling(1000)
        mesh = p1 = geometry[index] + mesh * COV_R[numbers[index]]
        # get distance between mesh and neighbor
        p2 = np.atleast_2d(geometry[idxs_neighbor])
        cutoff = float(
            np.max(COV_R[numbers[idxs_neighbor]]) + float(COV_R[numbers[index]])
        )
        aff_nbr = get_arrayff_neighbors()
        if aff_nbr is not None:
            src, tgt, d = aff_nbr.distance_pairs(
                quantities="ijd",
                p1=p1,
                p2=p2,
                cutoff=cutoff,
                cell=cell,
            )
        else:
            from graphatoms.geometry.neighbors import MICKDTree

            cell_arr = None if cell is None else np.asarray(cell, dtype=float)
            pbc_arr: np.ndarray | bool = (
                False if cell_arr is None else np.any(cell_arr != 0.0, axis=1)
            )
            try:
                tree = MICKDTree(p2, cell=cell_arr, pbc=pbc_arr, cutoff=cutoff)
                src, tgt, d, _ = tree.query_all_images(p1, cutoff=cutoff)
            except ValueError:
                from ase.neighborlist import primitive_neighbor_list

                all_pos = np.vstack([p1, p2])
                i_all, j_all, d_all = primitive_neighbor_list(
                    "ijd",
                    pbc=pbc_arr,
                    cell=cell_arr
                    if cell_arr is not None
                    else np.zeros((3, 3), dtype=float),
                    positions=all_pos,
                    cutoff=cutoff,
                )
                n_mesh = len(p1)
                cross = (i_all < n_mesh) & (j_all >= n_mesh)
                src = i_all[cross]
                tgt = j_all[cross] - n_mesh
                d = d_all[cross]
        # get mesh mask array; `tgt` indexes `p2`, so map it back to the
        # neighbour's atomic number before looking up its covalent radius.
        mask = d >= COV_R[numbers[idxs_neighbor][tgt]]
        d, src, tgt = d[mask], src[mask], tgt[mask]
        mask = sp.csr_matrix(
            (np.ones_like(d, dtype=bool), (src, tgt)),
            shape=(p1.shape[0], p2.shape[0]),
            dtype=bool,
        )
        assert mask.shape == (len(mesh), len(idxs_neighbor))  # noqa: S101 - internal invariant
        mask_array = mask.sum(axis=1, dtype=bool)
        # set is_inner
        return bool(np.sum(mask_array) == len(mesh))


def _accumulate_coverage(
    covered: np.ndarray,
    src_local: np.ndarray,
    dst: np.ndarray,
    vec: np.ndarray,
    r_block: np.ndarray,
    radius: np.ndarray,
    cutoff_block: np.ndarray,
    unit_T: np.ndarray,
    dot_step: int,
) -> None:
    """OR sphere coverage for a sorted chunk of neighbour vectors."""
    n_pairs = len(src_local)
    for start in range(0, n_pairs, dot_step):
        stop = min(start + dot_step, n_pairs)
        s = src_local[start:stop]
        v = vec[start:stop]
        r_s = r_block[s]
        r_d = radius[dst[start:stop]]
        c_s = cutoff_block[s]
        v2 = np.einsum("ij,ij->i", v, v)
        inv_2rs = 0.5 / r_s
        # |v - r_s u|^2 = v^2 + r_s^2 - 2 r_s (v . u) must lie in
        # [r_d^2, c_s^2], which is linear in (v . u):
        #   (v^2 + r_s^2 - c_s^2) / (2 r_s) <= v . u
        #   <= (v^2 + r_s^2 - r_d^2) / (2 r_s)
        lo = (v2 + r_s * r_s - c_s * c_s) * inv_2rs
        hi = (v2 + r_s * r_s - r_d * r_d) * inv_2rs
        dots = v @ unit_T
        hit = (dots >= lo[:, None]) & (dots <= hi[:, None])
        heads = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        covered[s[heads]] |= np.logical_or.reduceat(hit, heads, axis=0)


def _eval_atom_block(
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
    """Evaluate ``is_inner`` for atoms ``[a0, a1)`` in O(block) memory."""
    m = a1 - a0
    p_start = int(indptr[a0])
    p_end = int(indptr[a1])
    if p_start == p_end:
        return a0, a1, np.zeros(m, dtype=bool)
    counts = np.diff(indptr[a0 : a1 + 1])
    src_local = np.repeat(np.arange(m, dtype=np.intp), counts)
    dst = indices[p_start:p_end].astype(np.intp, copy=False)
    keep = (src_local + a0) != dst
    if not np.any(keep):
        return a0, a1, np.zeros(m, dtype=bool)
    src_local = src_local[keep]
    dst = dst[keep]

    r_block = radius[a0:a1]
    nbr_max = np.zeros(m, dtype=float)
    np.maximum.at(nbr_max, src_local, radius[dst])
    cutoff_block = nbr_max + r_block
    has_nbr = np.zeros(m, dtype=bool)
    has_nbr[src_local] = True

    vec = geometry[dst] - geometry[src_local + a0]
    covered = np.zeros((m, unit_T.shape[1]), dtype=bool)
    if full is not None and inv_full is not None:
        # Wrap along periodic axes, then iterate shift-by-shift so we never
        # allocate the full (E_dir, n_shifts, 3) tensor.
        frac = vec @ inv_full
        frac = np.where(periodic, np.round(frac), 0.0)
        vec = vec - frac @ full
        reach = cutoff_block[src_local] + r_block[src_local]
        reach_sq = reach * reach + 1e-9
        shifts = lattice_shifts(full, periodic, float(reach.max()) + 1e-6)
        shift_vecs = shifts @ full
        for sv in shift_vecs:
            cand = vec + sv
            ok = np.einsum("ij,ij->i", cand, cand) <= reach_sq
            if not np.any(ok):
                continue
            _accumulate_coverage(
                covered,
                src_local[ok],
                dst[ok],
                cand[ok],
                r_block,
                radius,
                cutoff_block,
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
            cutoff_block,
            unit_T,
            dot_step,
        )
    return a0, a1, has_nbr & covered.all(axis=1)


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
) -> np.ndarray:
    """Evaluate ``is_inner`` for an arbitrary subset of atom indices."""
    m = len(atom_ids)
    if m == 0:
        return np.zeros(0, dtype=bool)
    starts = indptr[atom_ids]
    ends = indptr[atom_ids + 1]
    counts = ends - starts
    total_pairs = int(counts.sum())
    if total_pairs == 0:
        return np.zeros(m, dtype=bool)
    src_local = np.repeat(np.arange(m, dtype=np.intp), counts)
    dst = np.concatenate(
        [
            indices[int(s) : int(e)]
            for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
            if e > s
        ]
    ).astype(np.intp, copy=False)
    src_global = atom_ids[src_local]
    keep = src_global != dst
    if not np.any(keep):
        return np.zeros(m, dtype=bool)
    src_local = src_local[keep]
    src_global = src_global[keep]
    dst = dst[keep]

    r_block = radius[atom_ids]
    nbr_max = np.zeros(m, dtype=float)
    np.maximum.at(nbr_max, src_local, radius[dst])
    cutoff_block = nbr_max + r_block
    has_nbr = np.zeros(m, dtype=bool)
    has_nbr[src_local] = True

    vec = geometry[dst] - geometry[src_global]
    covered = np.zeros((m, unit_T.shape[1]), dtype=bool)
    if full is not None and inv_full is not None:
        frac = vec @ inv_full
        frac = np.where(periodic, np.round(frac), 0.0)
        vec = vec - frac @ full
        reach = cutoff_block[src_local] + r_block[src_local]
        reach_sq = reach * reach + 1e-9
        shifts = lattice_shifts(full, periodic, float(reach.max()) + 1e-6)
        shift_vecs = shifts @ full
        for sv in shift_vecs:
            cand = vec + sv
            ok = np.einsum("ij,ij->i", cand, cand) <= reach_sq
            if not np.any(ok):
                continue
            _accumulate_coverage(
                covered,
                src_local[ok],
                dst[ok],
                cand[ok],
                r_block,
                radius,
                cutoff_block,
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
            cutoff_block,
            unit_T,
            dot_step,
        )
    return has_nbr & covered.all(axis=1)


def check_atoms_is_inner(
    numbers: np.ndarray,
    geometry: np.ndarray,
    adjacency_csr_symmetric: sp.csr_matrix | sp.spmatrix | sp.sparray,
    cell: Cell | np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    chunk_size: int = 2048,
    *,
    workers: int = 1,
    target_indices: np.ndarray | Sequence[int] | None = None,
) -> np.ndarray:
    """Vectorized :func:`check_atom_is_inner` for every atom at once.

    The result is the same as calling :func:`check_atom_is_inner` for each
    atom with the matching row of ``adjacency_csr_symmetric``, but the sphere
    mesh is built once and no neighbour search tree is fitted per atom.

    Args:
        numbers (np.ndarray): (N,) atomic numbers.
        geometry (np.ndarray): (N, 3) Cartesian positions.
        adjacency_csr_symmetric (sp.csr_matrix): (N, N) adjacency matrix that
            lists every bond in both directions, e.g. ``m + m.T``.
        cell (Cell | np.ndarray, optional): the periodic cell. Defaults to
            None, i.e. no periodic images.
        pbc (np.ndarray, optional): (3,) periodic flags. Defaults to None,
            which treats every non-zero cell vector as periodic; this is what
            :func:`check_atom_is_inner` does, so leave it as None to keep both
            functions in agreement.
        chunk_size (int, optional): number of (atom, neighbour image) pairs
            evaluated per vectorized block. Defaults to 2048.
        workers (int, optional): number of worker threads for the chunked
            dot-product pass (``1`` runs serially, ``<= 0`` uses all CPUs).
            Defaults to 1.
        target_indices (np.ndarray | Sequence[int], optional): When given,
            evaluate only these atom indices and return a ``(len(target),)``
            boolean array in the same order. Defaults to None (all atoms).

    Returns:
        np.ndarray: ``(N,)`` (or ``(len(target_indices),)``) bool array,
        True where the atom is inner.
    """
    geometry = np.asarray(geometry, dtype=float)
    numbers = np.asarray(numbers)
    n = len(numbers)
    if geometry.shape != (n, 3):
        raise ValueError(
            f"geometry must have shape ({n}, 3); got {geometry.shape}."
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
    # Avoid copying already-canonical CSR matrices (saves a full sparse copy
    # on large systems); otherwise copy before in-place canonicalization.
    if isinstance(adjacency_csr_symmetric, (sp.csr_matrix, sp.csr_array)):
        adj = adjacency_csr_symmetric
        if not adj.has_canonical_format:
            adj = adj.copy()
            adj.sum_duplicates()
            adj.sort_indices()
    else:
        adj = sp.csr_matrix(adjacency_csr_symmetric, copy=True)
        adj.sum_duplicates()
        adj.sort_indices()
    if adj.shape != (n, n):
        raise ValueError(
            f"adjacency_csr_symmetric must have shape ({n}, {n}); "
            f"got {adj.shape}."
        )
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1; got {chunk_size}.")
    if target_arr is not None:
        if target_arr.size == 0 or n == 0 or adj.nnz == 0:
            return np.zeros(len(target_arr), dtype=bool)
    elif n == 0 or adj.nnz == 0:
        return np.zeros(n, dtype=bool)
    cell_array = np.zeros((3, 3)) if cell is None else np.asarray(cell, float)
    if cell_array.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3); got {cell_array.shape}")
    nonzero = cell_array.any(axis=1)
    if pbc is None:
        # `check_atom_is_inner` hands an ase `Cell` (which has no `pbc`) to
        # `distance_pairs`, so every non-zero cell vector is periodic there.
        periodic = nonzero
        if nonzero.any() and np.linalg.matrix_rank(cell_array) < 3:
            # Rank-deficient cell: keep the per-atom reference path so the
            # result stays identical to `check_atom_is_inner`.
            eval_ids = range(n) if target_arr is None else target_arr.tolist()
            return np.asarray(
                [
                    check_atom_is_inner(
                        i, numbers, geometry, adj[[i]], Cell.new(cell_array)
                    )
                    for i in eval_ids
                ],
                dtype=bool,
            )
    else:
        periodic = np.asarray(pbc, dtype=bool).reshape(3) & nonzero
        if periodic.any() and np.linalg.matrix_rank(cell_array[periodic]) < int(
            periodic.sum()
        ):
            eval_ids = range(n) if target_arr is None else target_arr.tolist()
            return np.asarray(
                [
                    check_atom_is_inner(
                        i, numbers, geometry, adj[[i]], Cell.new(cell_array)
                    )
                    for i in eval_ids
                ],
                dtype=bool,
            )
    full = complete_cell(cell_array, periodic) if periodic.any() else None
    inv_full = np.linalg.inv(full) if full is not None else None

    radius = np.asarray(COV_R[numbers], dtype=float)
    unit = inverse_3d_sphere_surface_sampling(1000)
    unit_T = np.ascontiguousarray(unit.T)

    # Stream in compact blocks so peak memory stays < 2 MB for small/medium
    # systems and O(1) in N for 50k+ atom systems (never allocates the full
    # (N, 2000) covered array or the (E_dir, n_shifts, 3) candidate tensor).
    atom_block = 256
    dot_step = min(int(chunk_size), 64)
    indptr = adj.indptr
    indices = adj.indices
    if target_arr is not None:
        m_tot = len(target_arr)
        result = np.zeros(m_tot, dtype=bool)
        for s0 in range(0, m_tot, atom_block):
            s1 = min(s0 + atom_block, m_tot)
            result[s0:s1] = _eval_atom_indices(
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
        return result
    blocks = [(a0, min(a0 + atom_block, n)) for a0 in range(0, n, atom_block)]
    result = np.zeros(n, dtype=bool)
    if workers == 1 or len(blocks) <= 1:
        for a0, a1 in blocks:
            _, _, block_inner = _eval_atom_block(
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
            result[a0:a1] = block_inner
    else:
        from graphatoms.parallel import _thread_executor

        n_workers = None if int(workers) <= 0 else int(workers)
        with _thread_executor(nworkers=n_workers, thread_limit=1) as executor:
            futures = executor.map(
                lambda blk: _eval_atom_block(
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
            for a0, a1, block_inner in futures:
                result[a0:a1] = block_inner
    return result


def _complete_cell(cell: np.ndarray, periodic: np.ndarray) -> np.ndarray:
    """Backward-compatible alias of :func:`complete_cell`."""
    return complete_cell(cell, periodic)


def _lattice_shifts(
    cell: np.ndarray,
    periodic: np.ndarray,
    reach: float,
) -> np.ndarray:
    """Backward-compatible alias of :func:`lattice_shifts`."""
    return lattice_shifts(cell, periodic, reach)
