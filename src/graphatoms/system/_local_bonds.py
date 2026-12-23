"""Lightweight bond-perception, MIC, and mask helpers for local keys.

Kept free of Pydantic, SciPy, igraph, RDKit, and arrayff imports at module
load time so :mod:`graphatoms.system.local_key` stays fast and lean.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from ase.data import covalent_radii as COV_R

from graphatoms.geometry.bond_list import (
    _apply_pair_overrides,
    _bond_pairs_raw,
    _normalize_pair_overrides,
    bond_list,
)
from graphatoms.system._canonical import (
    _hash_text,
    _iter_edges,
    canonical_key,
    canonical_key_nauty,
    wl_hashes_from_arrays,
)

if TYPE_CHECKING:
    from ase import Atoms

    from graphatoms.system._substrate_ref import SubstrateReference
    from graphatoms.system.graph import SysGraph

_DEFAULT_RAW_SIGNATURE: tuple[Any, ...] = ("raw", 0.3, 1.0, ())


def _extract_arrays(
    obj: Atoms | SysGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read ``(numbers, positions, cell_3x3, pbc_3)`` without copying Atoms."""
    numbers = np.asarray(obj.numbers, dtype=np.int64)
    positions = np.asarray(obj.positions, dtype=float)
    raw_pbc = getattr(obj, "pbc", None)
    raw_cell = getattr(obj, "cell", None)
    if raw_pbc is None:
        pbc = np.zeros(3, dtype=bool)
    else:
        pbc = np.asarray(raw_pbc, dtype=bool).reshape(3)
    if raw_cell is None:
        cell = np.zeros((3, 3), dtype=float)
    elif hasattr(raw_cell, "array"):
        cell = np.asarray(raw_cell.array, dtype=float)
    else:
        cell = np.asarray(raw_cell, dtype=float)
    return numbers, positions, cell, pbc


def _strip_to_atoms(obj: Atoms | SysGraph) -> Atoms:
    """Convert an ``Atoms`` or ``SysGraph`` into a plain ``ase.Atoms``."""
    from ase import Atoms

    numbers, positions, cell, pbc = _extract_arrays(obj)
    return Atoms(
        numbers=numbers.astype(int, copy=False),
        positions=positions,
        cell=cell,
        pbc=pbc,
    )


def _extract_raw_cfg(
    parse_bonds: Mapping[str, Any] | None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
) -> tuple[bool, float, float, dict[tuple[int, int], float], int]:
    """Check whether ``parse_bonds`` uses ``method='raw'`` and unpack params."""
    if parse_bonds is None:
        return True, 0.3, 1.0, _normalize_pair_overrides(pair_overrides), 1
    method = str(parse_bonds.get("method", "raw"))
    if method != "raw" or parse_bonds.get("infer_order", False):
        return False, 0.3, 1.0, _normalize_pair_overrides(pair_overrides), 1
    cfg = parse_bonds.get("cfg")
    plus = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))
    mul = 1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))
    cfg_ov = None if cfg is None else cfg.get("pair_overrides")
    overrides = _normalize_pair_overrides(
        pair_overrides if pair_overrides is not None else cfg_ov
    )
    workers = int(parse_bonds.get("workers", 1))
    return True, plus, mul, overrides, workers


def _bond_rule_signature(
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
) -> tuple[Any, ...]:
    """Return a canonical hashable signature for bond-perception rules."""
    is_raw, plus, mul, overrides, _ = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    ov_sig = tuple(
        sorted(
            (int(a), int(b), round(float(v), 12))
            for (a, b), v in overrides.items()
        )
    )
    if is_raw:
        return ("raw", round(float(plus), 12), round(float(mul), 12), ov_sig)
    spec = parse_bonds or {}
    cfg = spec.get("cfg")
    if isinstance(cfg, Mapping):
        cfg_sig: Any = tuple(sorted((str(k), repr(v)) for k, v in cfg.items()))
    else:
        cfg_sig = repr(cfg)
    return (
        "nonraw",
        str(spec.get("method", "raw")),
        bool(spec.get("infer_order", False)),
        cfg_sig,
        ov_sig,
    )


def _mic_vectors(
    vecs: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    full: np.ndarray | None = None,
    inv_full: np.ndarray | None = None,
    is_ortho: bool | None = None,
    shift_vecs: np.ndarray | None = None,
    shift_reach: float = 0.0,
    half_h_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact minimum-image vectors and lengths for ``(M, 3)`` vecs."""
    v = np.asarray(vecs, dtype=float).reshape(-1, 3)
    if len(v) == 0:
        return v, np.empty(0, dtype=float)
    periodic = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
    if not np.any(periodic):
        return v, np.linalg.norm(v, axis=1)
    if full is None or inv_full is None:
        from graphatoms.geometry.neighbors import displacements_mic

        vmin = displacements_mic(v, cell, periodic)
        return vmin, np.linalg.norm(vmin, axis=1)

    frac = v @ inv_full
    frac = np.where(periodic, frac - np.round(frac), frac)
    v0 = frac @ full
    d0 = np.linalg.norm(v0, axis=1)
    if is_ortho is None:
        # Both periodic-periodic and periodic-nonperiodic pairs must be
        # orthogonal; otherwise non-periodic displacements leak into periodic
        # fractional coordinates and naive rounding returns wrong images.
        p_axes = full[periodic]
        gram_pp = p_axes @ p_axes.T
        off_pp = gram_pp - np.diag(np.diag(gram_pp))
        is_ortho = bool(np.all(np.abs(off_pp) < 1e-9))
        if is_ortho and not bool(np.all(periodic)):
            np_axes = full[~periodic]
            is_ortho = bool(np.all(np.abs(p_axes @ np_axes.T) < 1e-9))
    if is_ortho:
        return v0, d0
    max_d = float(np.max(d0))
    if max_d <= 1e-12 or (half_h_min > 0.0 and max_d < half_h_min):
        return v0, d0
    if shift_vecs is not None and max_d <= shift_reach:
        s_vecs = shift_vecs
    else:
        from graphatoms.geometry.neighbors import lattice_shifts

        shifts = lattice_shifts(full, periodic, max_d + 1e-6)
        s_vecs = shifts[np.any(shifts != 0.0, axis=1)] @ full
    if len(s_vecs) == 0:
        return v0, d0
    best_v = v0.copy()
    best_d2 = d0 * d0
    for sv in s_vecs:
        cand = v0 + sv
        d2 = np.einsum("ij,ij->i", cand, cand)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_v[better] = cand[better]
    return best_v, np.sqrt(best_d2)


def _mic_pair_distances(
    p1: np.ndarray,
    p2: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    full: np.ndarray | None = None,
    inv_full: np.ndarray | None = None,
    is_ortho: bool | None = None,
    shift_vecs: np.ndarray | None = None,
    shift_reach: float = 0.0,
    half_h_min: float = 0.0,
) -> np.ndarray:
    """Exact MIC distances between matched rows of ``p1`` and ``p2``."""
    _, dists = _mic_vectors(
        p2 - p1,
        cell,
        pbc,
        full=full,
        inv_full=inv_full,
        is_ortho=is_ortho,
        shift_vecs=shift_vecs,
        shift_reach=shift_reach,
        half_h_min=half_h_min,
    )
    return dists


@overload
def _bond_pairs_general(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: Literal[False] = False,
) -> np.ndarray: ...


@overload
def _bond_pairs_general(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def _bond_pairs_general(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute sorted undirected ``(i, j)`` bond pairs and optional dists."""
    n = len(numbers)
    if n == 0:
        empty = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty, np.empty(0, dtype=np.float32)
        return empty
    is_raw, plus, mul, overrides, workers = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    if is_raw:
        cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
        if return_distances:
            pairs, dists = _bond_pairs_raw(
                numbers,
                positions,
                cell,
                pbc,
                cfg=cfg_raw,
                workers=workers,
                pair_overrides=overrides,
                return_distances=True,
            )
            if pairs.size and np.any(pairs[:, 0] == pairs[:, 1]):
                raise RuntimeError(
                    "The `pair` should not contain self-loop bonds."
                )
            return pairs, dists
        pairs = _bond_pairs_raw(
            numbers,
            positions,
            cell,
            pbc,
            cfg=cfg_raw,
            workers=workers,
            pair_overrides=overrides,
            return_distances=False,
        )
        if pairs.size and np.any(pairs[:, 0] == pairs[:, 1]):
            raise RuntimeError("The `pair` should not contain self-loop bonds.")
        return pairs

    # Non-raw backend (e.g. pymatgen): fall back to bond_list via Atoms.
    from ase import Atoms

    plain = Atoms(
        numbers=numbers.astype(int, copy=False),
        positions=positions,
        cell=cell,
        pbc=pbc,
    )
    spec = dict(parse_bonds or {})
    method = str(spec.get("method", "raw"))
    cfg = spec.get("cfg")
    if cfg is None:
        cfg_obj: Any = None
    else:
        from omegaconf import DictConfig as _DictConfig

        if isinstance(cfg, _DictConfig) or type(cfg).__name__ == "DictConfig":
            cfg_obj = cfg
        elif isinstance(cfg, Mapping):
            cfg_obj = _DictConfig(dict(cfg))
        else:
            raise TypeError(
                "cfg must be None, Mapping or DictConfig, "
                f"got {type(cfg).__name__}."
            )
    mat = bond_list(atoms=plain, method=method, cfg=cfg_obj).tocoo()
    if mat.nnz == 0:
        empty = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty, np.empty(0, dtype=np.float32)
        return empty
    lo = np.minimum(mat.row, mat.col)
    hi = np.maximum(mat.row, mat.col)
    keep = lo != hi
    if n >= 1 and bool(np.any(pbc)) and np.any(mat.row == mat.col):
        raise RuntimeError("The `pair` should not contain self-loop bonds.")
    if not np.any(keep):
        empty = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty, np.empty(0, dtype=np.float32)
        return empty
    lo_k, hi_k = lo[keep].astype(np.int32), hi[keep].astype(np.int32)
    key = lo_k.astype(np.int64) * n + hi_k.astype(np.int64)
    _, first = np.unique(key, return_index=True)
    pairs = np.column_stack([lo_k[first], hi_k[first]])
    if not return_distances:
        return pairs
    dists = _mic_pair_distances(
        positions[pairs[:, 0]], positions[pairs[:, 1]], cell, pbc
    ).astype(np.float32)
    return pairs, dists


def _wl_hashes_and_ranks(
    numbers: np.ndarray,
    pairs: np.ndarray,
    depth: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute coordination numbers, 1-based WL ranks, and stable 56-bit WL IDs.

    The stable 56-bit WL ID is derived directly from each atom's deterministic
    3-hop WL hash, independent of other atoms in the substrate—eliminating both
    far-field rank drift and cross-substrate rank collisions.
    """
    n = len(numbers)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    cn = (
        np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
        if pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    hashes = wl_hashes_from_arrays(numbers, pairs, hash_depth=depth)
    uniq = {h: idx + 1 for idx, h in enumerate(sorted(set(hashes)))}
    ranks = np.fromiter((uniq[h] for h in hashes), dtype=np.int64, count=n)
    wl_ids = np.fromiter(
        (int(h[:14], 16) for h in hashes), dtype=np.int64, count=n
    )
    return cn, ranks, wl_ids


def _wl_ranks(
    numbers: np.ndarray,
    pairs: np.ndarray,
    depth: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute coordination numbers and 1-based WL class ranks."""
    cn, ranks, _ = _wl_hashes_and_ranks(numbers, pairs, depth=depth)
    return cn, ranks


def _canonical_digest(
    n_vertices: int,
    edges: list[tuple[int, int]] | np.ndarray,
    colors: np.ndarray,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
) -> str:
    """Compute the canonical graph digest using BLISS, Nauty, or WL."""
    edge_arr = (
        np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if len(edges)
        else np.empty((0, 2), dtype=np.int64)
    )
    if edge_arr.size:
        lo = np.minimum(edge_arr[:, 0], edge_arr[:, 1])
        hi = np.maximum(edge_arr[:, 0], edge_arr[:, 1])
        keep = lo != hi
        if np.any(keep):
            lo, hi = lo[keep], hi[keep]
            key = lo * int(n_vertices) + hi
            _, first = np.unique(key, return_index=True)
            simple = np.column_stack([lo[first], hi[first]])
        else:
            simple = np.empty((0, 2), dtype=np.int64)
    else:
        simple = edge_arr

    if method == "bliss":
        from igraph import Graph as IGraph

        graph = IGraph(
            n=n_vertices,
            edges=_iter_edges(simple),
            directed=False,
        )
        return canonical_key(graph, colors, edges=simple)
    if method == "nauty":
        return canonical_key_nauty(n_vertices, simple, colors)
    if method == "wl":
        labels = wl_hashes_from_arrays(
            np.zeros(n_vertices, dtype=np.int64),
            simple,
            hash_depth=3,
            atomcolor=colors,
        )
        return _hash_text(",".join(sorted(labels)))
    raise ValueError(f"Unknown method for canonical key: {method!r}")


def _resolve_adsorbate_mask(
    atoms: Atoms | SysGraph,
    is_adsorbate: np.ndarray | Sequence[bool] | Sequence[int] | int | None,
) -> np.ndarray:
    """Resolve ``is_adsorbate`` from mask, indices, ``n_substrate``, or info."""
    n = len(atoms)
    if isinstance(is_adsorbate, (int, np.integer)) and not isinstance(
        is_adsorbate, (bool, np.bool_)
    ):
        n_sub = int(is_adsorbate)
        if not 0 <= n_sub <= n:
            raise ValueError(f"n_substrate must be in [0, {n}], got {n_sub}.")
        mask = np.zeros(n, dtype=bool)
        mask[n_sub:] = True
        return mask
    if is_adsorbate is not None:
        arr = np.asarray(is_adsorbate)
        if arr.dtype == np.bool_:
            if arr.shape != (n,):
                raise ValueError(
                    f"is_adsorbate has shape {arr.shape}, expected ({n},)."
                )
            return arr.astype(bool, copy=False)
        if np.issubdtype(arr.dtype, np.integer):
            idx = arr.ravel()
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
                raise ValueError(
                    f"is_adsorbate indices out of bounds for size {n}."
                )
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            return mask
        # Empty list/tuple -> no adsorbate atoms.
        if arr.size == 0:
            return np.zeros(n, dtype=bool)
        raise ValueError(
            "is_adsorbate must be an integer n_substrate, a boolean mask of "
            f"length {n}, or integer atom indices; got dtype {arr.dtype}."
        )
    ads_attr = getattr(atoms, "is_adsorbate", None)
    if ads_attr is not None:
        return np.asarray(ads_attr, dtype=bool)
    info = getattr(atoms, "info", None)
    if isinstance(info, Mapping) and "n_substrate" in info:
        return _resolve_adsorbate_mask(atoms, int(info["n_substrate"]))
    raise ValueError(
        "Adsorbate atoms must be specified via `is_adsorbate`, integer "
        "`n_substrate`, `SysGraph.is_adsorbate`, or "
        "`atoms.info['n_substrate']`."
    )


def _expand_is_adsorbate_masks(is_adsorbate: Any, n_items: int) -> list[Any]:
    """Expand shared vs per-structure ``is_adsorbate`` specifications safely.

    A 1D ``Sequence[int]`` (such as ``[8, 9]``) is ALWAYS treated as shared
    adsorbate atom indices broadcast to every structure — never silently split
    into per-structure integer ``n_substrate`` counts when ``len == n_items``.
    Per-structure specifications are recognized when ``is_adsorbate`` is a 2D
    ``ndarray`` of shape ``(n_items, ...)`` or a length-``n_items`` sequence
    whose elements are per-structure masks/index arrays (``Sequence``,
    ``ndarray``, or ``None``).
    """
    if is_adsorbate is None:
        return [None] * n_items
    if isinstance(is_adsorbate, bool):
        return [is_adsorbate] * n_items
    if hasattr(is_adsorbate, "ndim") and hasattr(is_adsorbate, "shape"):
        if (
            int(is_adsorbate.ndim) == 2
            and int(is_adsorbate.shape[0]) == n_items
        ):
            return [is_adsorbate[i] for i in range(n_items)]
        return [is_adsorbate] * n_items
    if (
        isinstance(is_adsorbate, Sequence)
        and not isinstance(is_adsorbate, (str, bytes))
        and len(is_adsorbate) == n_items
        and n_items > 0
        and all(
            elem is None
            or (
                isinstance(elem, Sequence)
                and not isinstance(elem, (str, bytes))
            )
            or (hasattr(elem, "ndim") and int(getattr(elem, "ndim", 0)) >= 1)
            for elem in is_adsorbate
        )
    ):
        return list(is_adsorbate)
    return [is_adsorbate] * n_items


def _check_periodic_self_loops(
    numbers: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    plus: float,
    mul: float,
    overrides: dict[tuple[int, int], float],
    full_cell: np.ndarray | None,
    is_ortho: bool | None,
) -> None:
    """Raise ``RuntimeError`` if any atom bonds to its own periodic image."""
    if len(numbers) == 0:
        return
    pbc_eff = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
    if not np.any(pbc_eff):
        return
    uniq_z = np.unique(numbers)
    deq_self = (2.0 * COV_R[uniq_z]) * mul + plus
    if overrides:
        deq_self = _apply_pair_overrides(deq_self, uniq_z, uniq_z, overrides)
    max_self = float(np.max(deq_self))
    if max_self <= 1e-3:
        return

    if is_ortho:
        axis_lens = np.linalg.norm(cell[pbc_eff], axis=1)
        min_lat = float(np.min(axis_lens))
        if 1e-3 < min_lat < max_self:
            raise RuntimeError("The `pair` should not contain self-loop bonds.")
        return

    from graphatoms.geometry.neighbors import complete_cell, lattice_shifts

    fc = full_cell if full_cell is not None else complete_cell(cell, pbc_eff)
    shifts = lattice_shifts(fc, pbc_eff, max_self + 1e-6)
    nz = shifts[np.any(shifts != 0.0, axis=1)]
    if len(nz) == 0:
        return
    norms = np.linalg.norm(nz @ fc, axis=1)
    if np.any((norms > 1e-3) & (norms < max_self)):
        raise RuntimeError("The `pair` should not contain self-loop bonds.")


def _fast_ads_and_cross_bonds(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    ads_indices: np.ndarray,
    sub_indices: np.ndarray,
    *,
    plus: float,
    mul: float,
    overrides: dict[tuple[int, int], float],
    ref_obj: SubstrateReference | None,
    ref_direct: bool,
    ref_max_disp: float,
    return_distances: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute adsorbate-adsorbate and adsorbate-substrate bonds directly.

    Skips substrate-substrate bond perception completely.
    Returns ``(ads_pairs, cross_pairs, ads_dists, cross_dists)`` in global
    atom indices, with ``lo < hi``.
    """
    n_ads = len(ads_indices)
    n_sub = len(sub_indices)
    periodic = bool(np.any(pbc & np.any(cell != 0.0, axis=1)))
    ref_cell_ok = (
        ref_obj is not None and ref_direct and ref_obj.matches_cell(cell, pbc)
    )
    full_cell: np.ndarray | None = None
    inv_full: np.ndarray | None = None
    is_ortho: bool | None = None
    s_vecs: np.ndarray | None = None
    s_reach = 0.0
    hh_min = 0.0
    if ref_cell_ok and ref_obj is not None:
        full_cell, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
            ref_obj._get_cell_info()
        )
    elif periodic:
        from graphatoms.geometry._neighbors_builtin import (
            _orthogonal_periodic_cell,
        )

        try:
            full_cell = _orthogonal_periodic_cell(cell, pbc)
            inv_full = np.linalg.inv(full_cell)
        except (ValueError, np.linalg.LinAlgError):
            full_cell, inv_full = None, None

    # 1. Adsorbate-adsorbate internal bonds.
    ads_pos = positions[ads_indices]
    ads_num = numbers[ads_indices]
    ads_dists: np.ndarray | None = None
    if n_ads == 0:
        ads_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            ads_dists = np.empty(0, dtype=np.float32)
    elif n_ads <= 64:
        if periodic:
            _check_periodic_self_loops(
                ads_num,
                cell,
                pbc,
                plus=plus,
                mul=mul,
                overrides=overrides,
                full_cell=full_cell,
                is_ortho=is_ortho,
            )
        if n_ads == 1:
            ads_pairs = np.empty((0, 2), dtype=np.int32)
            if return_distances:
                ads_dists = np.empty(0, dtype=np.float32)
        else:
            ii, jj = np.triu_indices(n_ads, k=1)
            d = _mic_pair_distances(
                ads_pos[ii],
                ads_pos[jj],
                cell,
                pbc,
                full=full_cell,
                inv_full=inv_full,
                is_ortho=is_ortho,
                shift_vecs=s_vecs,
                shift_reach=s_reach,
                half_h_min=hh_min,
            )
            z_i = ads_num[ii]
            z_j = ads_num[jj]
            deq = (COV_R[z_i] + COV_R[z_j]) * mul + plus
            if overrides:
                deq = _apply_pair_overrides(deq, z_i, z_j, overrides)
            keep = (d > 1e-3) & (d < deq)
            if np.any(keep):
                ga = ads_indices[ii[keep]]
                gb = ads_indices[jj[keep]]
                lo = np.minimum(ga, gb).astype(np.int32)
                hi = np.maximum(ga, gb).astype(np.int32)
                ads_pairs = np.column_stack([lo, hi])
                if return_distances:
                    ads_dists = d[keep].astype(np.float32)
            else:
                ads_pairs = np.empty((0, 2), dtype=np.int32)
                if return_distances:
                    ads_dists = np.empty(0, dtype=np.float32)
    else:
        cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
        if return_distances:
            ap_loc, ads_dists = _bond_pairs_raw(
                ads_num,
                ads_pos,
                cell,
                pbc,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=True,
            )
        else:
            ap_loc = _bond_pairs_raw(
                ads_num,
                ads_pos,
                cell,
                pbc,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=False,
            )
        if ap_loc.size and np.any(ap_loc[:, 0] == ap_loc[:, 1]):
            raise RuntimeError("The `pair` should not contain self-loop bonds.")
        if ap_loc.size:
            ga = ads_indices[ap_loc[:, 0]]
            gb = ads_indices[ap_loc[:, 1]]
            ads_pairs = np.column_stack(
                [np.minimum(ga, gb), np.maximum(ga, gb)]
            ).astype(np.int32)
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)

    # 2. Adsorbate-substrate cross bonds.
    cross_dists: np.ndarray | None = None
    if n_ads == 0 or n_sub == 0:
        cross_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            cross_dists = np.empty(0, dtype=np.float32)
        return ads_pairs, cross_pairs, ads_dists, cross_dists

    sub_pos = positions[sub_indices]
    sub_num = numbers[sub_indices]
    max_ads_r = float(np.max(COV_R[ads_num]))
    max_sub_r = float(np.max(COV_R[sub_num]))
    max_cross = (max_ads_r + max_sub_r) * mul + plus + 1e-6
    if overrides:
        max_cross = max(max_cross, max(overrides.values()) + 1e-6)

    can_use_tree = ref_cell_ok and ref_max_disp < 0.5
    if can_use_tree and ref_obj is not None:
        search_r = max_cross + ref_max_disp + 1e-5
        tree = ref_obj._get_kdtree(search_r)
        ia, js, d_tree = tree.query_points(ads_pos, cutoff=search_r)
        if ia.size and ref_max_disp > 1e-9:
            d_cross = _mic_pair_distances(
                ads_pos[ia],
                sub_pos[js],
                cell,
                pbc,
                full=full_cell,
                inv_full=inv_full,
                is_ortho=is_ortho,
                shift_vecs=s_vecs,
                shift_reach=s_reach,
                half_h_min=hh_min,
            )
        else:
            d_cross = d_tree
    else:
        from graphatoms.geometry.neighbors import mic_pairs_within

        ia, js, d_cross = mic_pairs_within(
            ads_pos,
            sub_pos,
            cell=cell if periodic else None,
            pbc=pbc if periodic else False,
            cutoff=max_cross,
        )

    if ia.size == 0:
        cross_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            cross_dists = np.empty(0, dtype=np.float32)
        return ads_pairs, cross_pairs, ads_dists, cross_dists

    z_a = ads_num[ia]
    z_s = sub_num[js]
    deq_c = (COV_R[z_a] + COV_R[z_s]) * mul + plus
    if overrides:
        deq_c = _apply_pair_overrides(deq_c, z_a, z_s, overrides)
    keep_c = (d_cross > 1e-3) & (d_cross < deq_c)
    if not np.any(keep_c):
        cross_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            cross_dists = np.empty(0, dtype=np.float32)
        return ads_pairs, cross_pairs, ads_dists, cross_dists

    ga = ads_indices[ia[keep_c]]
    gs = sub_indices[js[keep_c]]
    lo_c = np.minimum(ga, gs).astype(np.int32)
    hi_c = np.maximum(ga, gs).astype(np.int32)
    cross_pairs = np.column_stack([lo_c, hi_c])
    if return_distances:
        cross_dists = d_cross[keep_c].astype(np.float32)
    return ads_pairs, cross_pairs, ads_dists, cross_dists


def _count_ads_components(
    ads_indices: np.ndarray, ads_pairs: np.ndarray
) -> int:
    """Count connected components among adsorbate atoms."""
    n_ads = len(ads_indices)
    if n_ads == 0:
        return 0
    if ads_pairs.size == 0:
        return n_ads
    idx_map = {int(a): i for i, a in enumerate(ads_indices.tolist())}
    parent = list(range(n_ads))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in ads_pairs.tolist():
        iu = idx_map.get(int(u))
        iv = idx_map.get(int(v))
        if iu is None or iv is None:
            continue
        ru, rv = find(iu), find(iv)
        if ru != rv:
            parent[rv] = ru
    return len({find(i) for i in range(n_ads)})
