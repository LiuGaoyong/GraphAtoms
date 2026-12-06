"""Distance calculation factory for atomic configurations."""

import numpy as np
from arrayff.neighbors import distance_pairs
from ase.cell import Cell
from ase.data import covalent_radii as COV_R
from scipy import sparse as sp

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
        # create sphere surface points sampling
        mesh = inverse_3d_sphere_surface_sampling(1000)
        mesh = p1 = geometry[index] + mesh * COV_R[numbers[index]]
        # get distance between mesh and neighbor
        p2 = np.atleast_2d(geometry[idxs_neighbor])
        src, tgt, d = distance_pairs(
            quantities="ijd",
            p1=p1,
            p2=p2,
            cutoff=(
                np.max(COV_R[numbers[idxs_neighbor]])
                + float(COV_R[numbers[index]])
            ),
            cell=cell,
        )
        # get mesh mask array; `tgt` indexes `p2`, so map it back to the
        # neighbour's atomic number before looking up its covalent radius.
        mask = d >= COV_R[numbers[idxs_neighbor][tgt]]
        d, src, tgt = d[mask], src[mask], tgt[mask]
        mask = sp.csr_matrix(
            (np.ones_like(d, dtype=bool), (src, tgt)),
            shape=(p1.shape[0], p2.shape[0]),
            dtype=bool,
        )
        assert mask.shape == (len(mesh), len(idxs_neighbor))
        mask_array = mask.sum(axis=1, dtype=bool)
        # set is_inner
        return bool(np.sum(mask_array) == len(mesh))


def check_atoms_is_inner(
    numbers: np.ndarray,
    geometry: np.ndarray,
    adjacency_csr_symmetric: sp.csr_matrix | sp.spmatrix | sp.sparray,
    cell: Cell | np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    chunk_size: int = 2048,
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

    Returns:
        np.ndarray: (N,) bool array, True where the atom is inner.
    """
    geometry = np.asarray(geometry, dtype=float)
    numbers = np.asarray(numbers)
    n = len(numbers)
    if geometry.shape != (n, 3):
        raise ValueError(
            f"geometry must have shape ({n}, 3); got {geometry.shape}."
        )
    # Copy: `sum_duplicates` / `sort_indices` below work in place.
    adj = sp.csr_matrix(adjacency_csr_symmetric, copy=True)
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
    nonzero = cell_array.any(axis=1)
    if pbc is None:
        # `check_atom_is_inner` hands an ase `Cell` (which has no `pbc`) to
        # `distance_pairs`, so every non-zero cell vector is periodic there.
        periodic = nonzero
        if nonzero.any() and np.linalg.matrix_rank(cell_array) < 3:
            # Rank-deficient cell: keep the per-atom reference path so the
            # result stays identical to `check_atom_is_inner`.
            return np.asarray(
                [
                    check_atom_is_inner(
                        i, numbers, geometry, adj[[i]], Cell.new(cell_array)
                    )
                    for i in range(n)
                ],
                dtype=bool,
            )
    else:
        periodic = np.asarray(pbc, dtype=bool).reshape(3) & nonzero
    if periodic.any():
        full = _complete_cell(cell_array, periodic)
    else:
        full = None

    # Directed neighbour pairs (i, j), j != i, one entry per distinct j,
    # grouped by i in ascending order.
    adj.sum_duplicates()
    adj.sort_indices()
    src = np.repeat(np.arange(n), np.diff(adj.indptr))
    dst = adj.indices.astype(int)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    if src.size == 0:
        return np.zeros(n, dtype=bool)

    radius = np.asarray(COV_R[numbers], dtype=float)
    # Same global cutoff per atom as `check_atom_is_inner`:
    # max(r_neighbour) + r_i.
    nbr_max = np.zeros(n)
    np.maximum.at(nbr_max, src, radius[dst])
    cutoff = nbr_max + radius
    vec = geometry[dst] - geometry[src]
    if full is not None:
        # Wrap along the periodic axes, then keep every image of j that can
        # reach a mesh point of i (mesh points lie r_i away from atom i).
        frac = vec @ np.linalg.inv(full)
        frac = np.where(periodic, np.round(frac), 0.0)
        vec = vec - frac @ full
        reach = cutoff[src] + radius[src]
        shifts = _lattice_shifts(full, periodic, float(reach.max()) + 1e-6)
        cand = vec[:, None, :] + (shifts @ full)[None, :, :]
        ok = np.einsum("pak,pak->pa", cand, cand) <= (reach**2)[:, None] + 1e-9
        pidx, sidx = np.nonzero(ok)  # row-major, so `src` stays sorted
        vec, src, dst = cand[pidx, sidx], src[pidx], dst[pidx]

    unit = inverse_3d_sphere_surface_sampling(1000)
    covered = np.zeros((n, len(unit)), dtype=bool)
    step = int(chunk_size)
    for start in range(0, len(src), step):
        stop = min(start + step, len(src))
        s = src[start:stop]
        # Mesh point m = p_i + r_i * u and the image of j sits at p_i + vec,
        # so |m - p_j| = |vec - r_i * u|, as `distance_pairs` measures it.
        diff = (
            vec[start:stop, None, :]
            - radius[s][:, None, None] * unit[None, :, :]
        )
        d = np.sqrt(np.einsum("tmk,tmk->tm", diff, diff))
        hit = (d >= radius[dst[start:stop]][:, None]) & (
            d <= cutoff[s][:, None]
        )
        heads = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        covered[s[heads]] |= np.logical_or.reduceat(hit, heads, axis=0)
    has_nbr = np.zeros(n, dtype=bool)
    has_nbr[src] = True
    return has_nbr & covered.all(axis=1)


def _complete_cell(cell: np.ndarray, periodic: np.ndarray) -> np.ndarray:
    """Return a full-rank cell whose periodic rows equal ``cell``.

    Non-periodic rows are never used for images, so they are replaced by
    unit vectors orthogonal to the periodic rows when that is needed to make
    the matrix invertible.
    """
    full = np.array(cell, dtype=float)
    if np.linalg.matrix_rank(full[periodic]) < int(periodic.sum()):
        raise ValueError("The periodic cell vectors are linearly dependent.")
    if np.linalg.matrix_rank(full) == 3:
        return full
    basis = full[periodic]
    _, _, vt = np.linalg.svd(basis, full_matrices=True)
    complement = vt[len(basis) :]
    k = 0
    for row in np.flatnonzero(~periodic):
        full[row] = complement[k]
        k += 1
    return full


def _lattice_shifts(
    cell: np.ndarray,
    periodic: np.ndarray,
    reach: float,
) -> np.ndarray:
    """Integer image shifts that may bring a wrapped vector within ``reach``.

    For a vector with fractional coordinate ``f_k`` in ``[-0.5, 0.5]`` along a
    periodic axis ``k``, ``|x + s @ cell| >= |f_k + s_k| * h_k`` where ``h_k``
    is the spacing of the lattice planes normal to the reciprocal vector
    ``b_k``. Hence only ``|s_k| <= reach / h_k + 0.5`` can matter.
    """
    reciprocal = np.linalg.inv(cell).T  # row k is b_k, a_l . b_k = delta_lk
    nmax = np.ceil(reach * np.linalg.norm(reciprocal, axis=1) + 0.5)
    nmax = np.where(periodic, nmax, 0).astype(int)
    grid = np.meshgrid(*[np.arange(-k, k + 1) for k in nmax], indexing="ij")
    return np.column_stack([g.reshape(-1) for g in grid]).astype(float)
