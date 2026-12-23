from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import array_api_extra as xpx

from graphatoms.arrayapi import get_namespace

if TYPE_CHECKING:
    from graphatoms.arrayapi.typing import (
        Array,
        ArrayNamespace,
        LinalgNamespace,
    )

__all__ = [
    "find_mic",
    "general_find_mic",
    "naive_find_mic",
    "pbc2pbc",
    "translate_pretty",
    "wrap_positions",
]


def _get_linalg(xp: ArrayNamespace) -> LinalgNamespace:
    linalg = getattr(xp, "linalg", None)
    if linalg is None or not hasattr(linalg, "solve"):
        raise TypeError(f"ArrayNamespace({xp}) does not have linalg attribute.")
    return linalg  # type: ignore[return-value]


def pbc2pbc(pbc: bool, np: ArrayNamespace) -> Array:
    """Convert a boolean pbc to an Array pbc."""
    return np.full(3, fill_value=bool(pbc))


def _is_bool_scalar(value: object) -> bool:
    import numpy as _np

    return isinstance(value, (bool, _np.bool_))


def _orthogonalize_cell_array(cell: Array, pbc: Array) -> Array:
    """Orthogonalize non-periodic axes for mixed-PBC array-API calls."""
    xp: ArrayNamespace = get_namespace(cell)
    import numpy as _np

    pbc_np = _np.asarray(pbc, dtype=bool).reshape(3)
    if pbc_np.all() or not pbc_np.any():
        return cell
    from graphatoms.geometry._neighbors_builtin import (
        _orthogonal_periodic_cell,
    )

    ortho_np = _orthogonal_periodic_cell(_np.asarray(cell, dtype=float), pbc_np)
    return xp.asarray(ortho_np, dtype=cell.dtype)  # type: ignore[return-value]


def translate_pretty(fractional: Array, pbc: Array) -> Array:
    """Translates atoms such that fractional positions are minimized."""
    np: ArrayNamespace = get_namespace(fractional)
    if fractional.shape[0] == 0:
        return fractional

    frac_T = fractional.T
    wrapped_T = frac_T % 1.0
    indices = np.argsort(wrapped_T, axis=1)  # (3, N)
    sp = np.take_along_axis(wrapped_T, indices, axis=1)  # (3, N)
    rolled = np.concat([sp[:, -1:], sp[:, :-1]], axis=1)  # (3, N)
    # Use the largest cyclic gap rather than argmin of (rolled - sp) % 1.0:
    # duplicate fractional coordinates produce a 0 gap, which (rolled - sp) % 1
    # mistakenly turns into width 0 and picks as the origin.
    gaps = (sp - rolled) % 1.0  # (3, N)
    max_idx = np.argmax(gaps, axis=1)  # (3,)
    shifts = sp[np.arange(3), max_idx]  # (3,)
    new_frac_T = (frac_T - shifts[:, np.newaxis]) % 1.0  # (3, N)
    return np.where(pbc[:, np.newaxis], new_frac_T, frac_T).T


def wrap_positions(
    positions: Array,
    complete_cell: Array,
    pbc: bool | Array = True,
    center: float | tuple[float, ...] = (0.5, 0.5, 0.5),
    pretty_translation: bool = False,
    eps: float = 1e-7,
) -> Array:
    """Wrap positions to unit cell.

    Returns positions changed by a multiple of the unit cell vectors to
    fit inside the space spanned by these vectors. See also
    :meth:`ase.Atoms.wrap`.
    """
    np: ArrayNamespace = get_namespace(complete_cell, positions)  # type: ignore
    linalg = _get_linalg(np)

    if not hasattr(center, "__len__"):
        center = (center,) * 3  # type: ignore
    center = np.asarray(center)  # type: ignore
    if _is_bool_scalar(pbc):
        pbc = pbc2pbc(bool(pbc), np)  # type: ignore
    if not bool(np.any(pbc)):
        return np.asarray(positions, copy=True)
    cell = _orthogonalize_cell_array(complete_cell, pbc)  # type: ignore[arg-type]
    shift = np.asarray(center) - 0.5 - eps

    # Don't change coordinates when pbc is False
    shift = xpx.at(shift, np.logical_not(pbc)).set(0.0)

    fractional = linalg.solve(cell.T, positions.T).T - shift

    if pretty_translation:
        fractional = np.where(
            np.reshape(pbc, (1, -1)),
            fractional % 1.0,
            fractional,
        )
        fractional = translate_pretty(fractional, pbc)  # type: ignore[arg-type]
        shift = np.asarray(center) - 0.5
        shift = xpx.at(shift, np.logical_not(pbc)).set(0.0)
        fractional = fractional + shift  # type: ignore
    else:
        fractional = np.where(
            np.reshape(pbc, (1, -1)),
            (fractional % 1.0) + shift,
            fractional,
        )
    return np.matmul(fractional, cell)


# General MIC helpers
def naive_find_mic(v: Array, complete_cell: Array) -> tuple[Array, Array]:
    """Find the minimum-image representation of vector(s) ``v``.

    Safe to use only when ``pbc.all()`` and ``complete_cell`` is
    Minkowski-reduced (or ``norm(v_mic) < 0.5 * min(cell_heights)``).
    Can otherwise fail for skewed non-orthorhombic cells.

    Reference:
        W. Smith, "The Minimum Image Convention in Non-Cubic MD Cells", 1989.
    """
    np: ArrayNamespace = get_namespace(complete_cell, v)  # type: ignore
    linalg = _get_linalg(np)

    f = linalg.solve(complete_cell.T, v.T).T
    vmin = (f - np.floor(f + 0.5)) @ complete_cell
    vlen = linalg.vector_norm(vmin, axis=1, ord=2)  # L2 norm
    return vmin, vlen


def general_find_mic(
    v: Array,
    minkowski_rcell: Array,
    pbc: bool | Array = True,
) -> tuple[Array, Array]:
    """Find the minimum-image representation of vector(s) ``v``.

    Uses a Minkowski-reduced cell and orthogonalized non-periodic axes so it
    is safe for any skewed or mixed-PBC cell.
    """
    np: ArrayNamespace = get_namespace(minkowski_rcell, v)
    linalg = _get_linalg(np)
    if _is_bool_scalar(pbc):
        pbc = pbc2pbc(bool(pbc), np)
    if not bool(np.any(pbc)):
        vmin = np.asarray(v, copy=True)
        vlen = linalg.vector_norm(vmin, axis=1, ord=2)
        return vmin, vlen
    rcell = _orthogonalize_cell_array(minkowski_rcell, pbc)  # type: ignore[arg-type]
    # Center periodic fractional coordinates into [-0.5, 0.5) so searching
    # {-1, 0, 1}^d covers [-1.5, 1.5)^d symmetrically (required for 3D
    # Minkowski-reduced triclinic cells where [0, 1)^3 + {-1, 0, 1}^3 misses
    # shifts such as (-2, 0, 0)).
    positions = wrap_positions(v, rcell, pbc=pbc, center=(0.0, 0.0, 0.0), eps=0)
    npos = int(v.shape[0])  # type: ignore

    # Define ranges [-1, 0, 1] for periodic directions and [0] for aperiodic
    # directions.
    ranges = [np.arange(-1 * p, p + 1) for p in pbc]  # type: ignore

    # Pre-pend (0, 0, 0) to resolve tie-breaking consistently.
    hkls = np.asarray(
        [(0, 0, 0), *list(itertools.product(*ranges))], dtype=rcell.dtype
    )
    vrvecs = np.matmul(hkls, rcell)

    x = positions + vrvecs[:, None]
    lengths = linalg.vector_norm(x, axis=2, ord=2)  # L2 norm
    indices = np.argmin(lengths, axis=0)
    vmin = x[indices, np.arange(npos), :]
    vlen = lengths[indices, np.arange(npos)]
    return vmin, vlen


def find_mic(
    v: Array,
    minkowski_rcell: Array,
    pbc: bool | Array = True,
) -> tuple[Array, Array]:
    """Find the minimum-image representation of vector(s) ``v``.

    Picks one of two algorithms depending on the given cell, ``v`` and ``pbc``.
    """
    np: ArrayNamespace = get_namespace(minkowski_rcell, v)
    linalg = _get_linalg(np)
    if v.ndim == 1:
        if v.shape[0] != 3:
            raise ValueError(f"Invalid vector shape: {v.shape}.")
        v, single = np.reshape(v, (-1, 3)), True
    else:
        single = False
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"Invalid vector shape: {v.shape}.")

    cell = minkowski_rcell
    if _is_bool_scalar(pbc):
        pbc = pbc2pbc(bool(pbc), np)  # type: ignore
    pbc = np.any(cell, axis=1) & pbc
    dim = int(np.sum(pbc))
    vmin, vlen = None, None
    if dim > 0:
        naive_find_mic_is_safe = False
        if dim == 3:
            vmin, vlen = naive_find_mic(v, cell)
            # Safe only when vlen < 0.5 * min(perpendicular cell heights).
            inv_cell = linalg.inv(cell)
            heights = 1.0 / linalg.vector_norm(inv_cell.T, axis=1, ord=2)
            if np.all(vlen < 0.5 * float(np.min(heights))):
                naive_find_mic_is_safe = True
        if not naive_find_mic_is_safe:
            vmin, vlen = general_find_mic(v, cell, pbc=pbc)
    else:
        vmin = np.asarray(v, copy=True)
        vlen = linalg.vector_norm(vmin, axis=1, ord=2)  # L2 norm
    assert vmin is not None and vlen is not None, "vmin or vlen are None."  # noqa: S101 - type narrowing

    if single:
        vmin = vmin[0]
        vlen = vlen[0]
    return vmin, vlen  # type: ignore
