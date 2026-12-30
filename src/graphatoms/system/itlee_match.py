"""Subgraph matching filtered by ITLEE geometric equivalence."""

from collections.abc import Sequence
from math import sqrt
from typing import TYPE_CHECKING, Literal
import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse as sp

from graphatoms.geometry.itlee import (
    ITLIEEResult,
    _anchor_index,
    _normal_orientation_ok,
    _resolve_normal_guard,
    _result_from_permutation,
    _shortest_arc_rotation,
    _triad_frame,
    itlee_check_rows,
    itlee_equiv,
)
from graphatoms.geometry.neighbors import (
    MICKDTree,
    SpatialNeighborIndex,
    displacements_mic,
)
from graphatoms.system.bonds import (
    BondGraph,
    count_match_sites,
    deduplicate_match_sites,
    match_rows_to_sparse,
    subgraph_isomorphisms_between,
)
from graphatoms.system.subiso import (
    Algorithm,
    Backend,
    subgraph_isomorphisms,
)

if TYPE_CHECKING:
    from ase import Atoms

    from graphatoms.system.graph import SysGraph

__all__ = ["match_itlee", "match_local_itlee"]


def _get_subisomorphisms(
    pattern: BondGraph,
    target: BondGraph,
    only_number_color: bool,
    algorithm: Algorithm,
    backend: Backend,
    induced: bool,
    *,
    target_colors: np.ndarray | None = None,
) -> np.ndarray:
    """Return subgraph isomorphism mappings for the given colours."""
    if target_colors is not None and not only_number_color:
        algo = algorithm
        if backend != "igraph" and algo == "lad":
            algo = "vf2"
        kw = {}
        if backend == "igraph":
            kw = {
                "target_graph": target.get_igraph(),
                "pattern_graph": pattern.get_igraph(),
            }
        return subgraph_isomorphisms(
            target.P,
            np.asarray(target_colors, dtype=np.int64),
            pattern.P,
            pattern.node_colors,
            backend=backend,
            algorithm=algo,
            induced=induced,
            **kw,
        )
    return subgraph_isomorphisms_between(
        pattern,
        target,
        backend=backend,
        algorithm=algorithm,
        induced=induced,
        only_number_color=only_number_color,
    )


_ITLEE_MATCH_CHUNK = 4096


def _bond_forest(
    pattern: BondGraph,
) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Return ``(within_component_tree_edges, components)`` for ``pattern``."""
    g = pattern.get_igraph()
    seen = np.zeros(pattern.natoms, dtype=bool)
    edges: list[tuple[int, int]] = []
    components: list[list[int]] = []
    for root in range(pattern.natoms):
        if seen[root]:
            continue
        vids, _, parents = g.bfs(root)
        comp: list[int] = []
        for v in vids:
            vi = int(v)
            seen[vi] = True
            comp.append(vi)
            if vi != root:
                p = int(parents[vi])
                if p >= 0 and p != vi:
                    edges.append((p, vi))
        components.append(comp)
    return edges, components


def _unwrap_row_boundary_aware(
    raw_row: np.ndarray,
    ref_positions: np.ndarray,
    pattern_adj: list[list[int]],
    forest_edges: list[tuple[int, int]],
    components: list[list[int]],
    cell: np.ndarray,
    pbc: np.ndarray,
    tolerance: float,
    allow_reflection: bool,
    *,
    normal_ref: ArrayLike | None = None,
    normal_cur_row: ArrayLike | None = None,
    max_normal_angle: float | None = None,
) -> tuple[bool, float]:
    """Boundary-aware periodic unwrapping for a single candidate match row.

    Resolves two periodic failure modes of naive BFS ``find_mic``:
    1. Small supercells (e.g. 2x2 slabs) where a bond sits right on a +-0.5
       Wigner-Seitz face so a 1e-6 A perturbation flips one edge to the wrong
       periodic image.
    2. Disconnected patterns (coadsorbates, bond-breaking TS) whose inter-
       component distance exceeds or straddles ``L / 2``.
    """
    import itertools

    from graphatoms.geometry.itlee import itlee_check_rows
    from graphatoms.geometry.neighbors import displacements_mic

    k = len(raw_row)
    periodic_axes = [a for a in range(3) if bool(pbc[a])]
    # Small shift grid {-1, 0, 1}^d for intra-component Wigner-Seitz ties.
    intra_ranges = [(-1, 0, 1) if bool(pbc[a]) else (0,) for a in range(3)]
    intra_shifts = (
        np.asarray(list(itertools.product(*intra_ranges)), dtype=float) @ cell
    )

    # 1. Unwrap each connected component, choosing periodic images that match
    #    both the parent bond length and any cycle-closing edges in `pattern`.
    placed = np.zeros(k, dtype=bool)
    out = raw_row.copy()
    comp_map: dict[int, int] = {}
    for cid, comp in enumerate(components):
        for v in comp:
            comp_map[v] = cid
        placed[comp[0]] = True
        out[comp[0]] = raw_row[comp[0]]

    # Build quick lookup of forest edges per component in BFS order.
    ref_dmat = np.linalg.norm(
        ref_positions[:, None, :] - ref_positions[None, :, :], axis=-1
    )
    edge_tol = max(float(tolerance), 0.35)

    for comp in components:
        c_edges = [
            (p, c) for p, c in forest_edges if comp_map[c] == comp_map[comp[0]]
        ]
        if not c_edges:
            continue
        # Collect near-tied candidate images for each tree edge (p -> c).
        # Start with greedy best image matching all already-placed neighbors.
        cand_per_step: list[list[np.ndarray]] = []
        # First compute greedy baseline and check for Wigner-Seitz ties.
        for p, c in c_edges:
            base_disp = displacements_mic(
                (raw_row[c] - out[p])[None, :], cell, pbc
            )[0]
            base_pos = out[p] + base_disp
            d_ref = float(ref_dmat[p, c])
            imgs = base_pos[None, :] + intra_shifts
            dists_p = np.linalg.norm(imgs - out[p], axis=1)
            # Keep images whose parent bond length is close to d_ref.
            ok = np.abs(dists_p - d_ref) <= edge_tol + 0.15
            if not np.any(ok):
                best_i = int(np.argmin(np.abs(dists_p - d_ref)))
                chosen = [imgs[best_i]]
            else:
                ok_idx = np.flatnonzero(ok)
                # Score by total error to already-placed bonded neighbors.
                placed_nbrs = [nb for nb in pattern_adj[c] if placed[nb]]
                scores = []
                for idx_im in ok_idx:
                    pos_im = imgs[idx_im]
                    err = sum(
                        abs(
                            float(np.linalg.norm(pos_im - out[nb]))
                            - float(ref_dmat[c, nb])
                        )
                        for nb in placed_nbrs
                    )
                    scores.append(
                        (err, abs(float(dists_p[idx_im]) - d_ref), int(idx_im))
                    )
                scores.sort()
                best_err = scores[0][0]
                chosen = [
                    imgs[idx_im]
                    for err, _, idx_im in scores[:3]
                    if err <= best_err + edge_tol
                ]
            out[c] = chosen[0]
            placed[c] = True
            cand_per_step.append(chosen)

        # If a small component had tied images (e.g. 2x2 hollow triangle where
        # the first child has two valid images before the closing edge is seen),
        # pick the combination minimizing total intra-component distance error.
        n_combos = 1
        for lst in cand_per_step:
            n_combos *= len(lst)
        if 1 < n_combos <= 64:
            # Re-evaluate relative displacements from root using shifts.
            # Collect per-child shift offsets relative to raw_row[c].
            c_nodes = comp
            best_comp_err = float("inf")
            best_comp_pos: np.ndarray | None = None
            step_shifts: list[list[np.ndarray]] = []
            for p, c in c_edges:
                base_disp = displacements_mic(
                    (raw_row[c] - raw_row[p])[None, :], cell, pbc
                )[0]
                d_ref = float(ref_dmat[p, c])
                cands_d = base_disp[None, :] + intra_shifts
                lens = np.linalg.norm(cands_d, axis=1)
                order_d = np.argsort(np.abs(lens - d_ref))
                keep_d = [
                    cands_d[int(ii)]
                    for ii in order_d[:3]
                    if abs(float(lens[int(ii)]) - d_ref) <= edge_tol + 0.2
                ]
                if not keep_d:
                    keep_d = [cands_d[int(order_d[0])]]
                step_shifts.append(keep_d)
            total_c = 1
            for s_lst in step_shifts:
                total_c *= len(s_lst)
            if total_c <= 64:
                for combo in itertools.product(*step_shifts):
                    trial = out.copy()
                    trial[comp[0]] = raw_row[comp[0]]
                    for (p, c), dv in zip(c_edges, combo, strict=True):
                        trial[c] = trial[p] + dv
                    sub_t = trial[c_nodes]
                    d_t = np.linalg.norm(
                        sub_t[:, None, :] - sub_t[None, :, :], axis=-1
                    )
                    d_r = ref_dmat[np.ix_(c_nodes, c_nodes)]
                    err_sum = float(np.sum((d_t - d_r) ** 2))
                    if err_sum < best_comp_err:
                        best_comp_err = err_sum
                        best_comp_pos = sub_t.copy()
                if best_comp_pos is not None:
                    out[c_nodes] = best_comp_pos

    # 2. Align disconnected components relative to component 0.
    if len(components) == 1:
        valid, rmsd = itlee_check_rows(
            ref_positions,
            out[None, :, :],
            tolerance,
            allow_reflection=allow_reflection,
            normal_ref=normal_ref,
            normal_cur=normal_cur_row,
            max_normal_angle=max_normal_angle,
        )
        return bool(valid[0]), float(rmsd[0])

    c0 = components[0]
    cent0_cur = out[c0].mean(axis=0)
    cent0_ref = ref_positions[c0].mean(axis=0)
    # Determine lattice shift range to reach reference inter-component dist.
    p_vecs = cell[periodic_axes] if periodic_axes else np.empty((0, 3))
    min_axis = (
        float(np.min(np.linalg.norm(p_vecs, axis=1)))
        if len(p_vecs)
        else float("inf")
    )
    comp_shift_cands: list[list[np.ndarray]] = []
    for comp in components[1:]:
        cent_m_cur = out[comp].mean(axis=0)
        cent_m_ref = ref_positions[comp].mean(axis=0)
        d_ref_m = float(np.linalg.norm(cent_m_ref - cent0_ref))
        # Base MIC displacement brings cent_m close to cent0_cur.
        mic_d = displacements_mic((cent_m_cur - cent0_cur)[None, :], cell, pbc)[
            0
        ]
        base_shift = (cent0_cur + mic_d) - cent_m_cur
        max_n = (
            max(1, int(np.ceil((d_ref_m + edge_tol) / max(min_axis, 1e-6))) + 1)
            if np.isfinite(min_axis)
            else 0
        )
        max_n = min(max_n, 3)
        ranges_m = [
            range(-max_n, max_n + 1) if bool(pbc[a]) else (0,) for a in range(3)
        ]
        lat_vecs = (
            np.asarray(list(itertools.product(*ranges_m)), dtype=float) @ cell
        )
        trial_cents = (cent0_cur + mic_d)[None, :] + lat_vecs
        dists_m = np.linalg.norm(trial_cents - cent0_cur, axis=1)
        order_m = np.argsort(np.abs(dists_m - d_ref_m))
        cands_m = [
            base_shift + lat_vecs[int(ii)]
            for ii in order_m[:6]
            if abs(float(dists_m[int(ii)]) - d_ref_m) <= edge_tol + 0.5
        ]
        if not cands_m:
            cands_m = [base_shift + lat_vecs[int(order_m[0])]]
        comp_shift_cands.append(cands_m)

    best_rmsd = float("inf")
    best_valid = False
    # Cap total combinations for safety.
    combos = list(itertools.islice(itertools.product(*comp_shift_cands), 64))
    trials = np.empty((len(combos), k, 3), dtype=float)
    for t_idx, combo in enumerate(combos):
        trials[t_idx] = out
        for comp, sh in zip(components[1:], combo, strict=True):
            trials[t_idx, comp] += sh
    valid_arr, rmsd_arr = itlee_check_rows(
        ref_positions,
        trials,
        tolerance,
        allow_reflection=allow_reflection,
        normal_ref=normal_ref,
        normal_cur=normal_cur_row,
        max_normal_angle=max_normal_angle,
    )
    if np.any(valid_arr):
        ok_rmsds = np.where(valid_arr, rmsd_arr, np.inf)
        best_i = int(np.argmin(ok_rmsds))
        best_valid = True
        best_rmsd = float(rmsd_arr[best_i])
    else:
        best_i = int(np.argmin(rmsd_arr))
        best_rmsd = float(rmsd_arr[best_i])
    return best_valid, best_rmsd


def _filter_matches_by_itlee(
    pattern: "SysGraph",
    target: "SysGraph",
    matches: list[list[int]] | np.ndarray,
    tolerance: float,
    *,
    allow_reflection: bool,
    keep_all: bool = False,
    enforce_numbers: bool = True,
    normal_ref: ArrayLike | None = None,
    normal_cur: ArrayLike | None = None,
    max_normal_angle: float | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Keep graph embeddings whose geometry passes the ITLEE criterion.

    When ``keep_all=True`` (used for ``verify_exact=False`` with
    ``return_metrics=True``), computes RMSD metrics for every row without
    filtering out rows above ``tolerance``.
    """
    if not hasattr(pattern, "positions") or not hasattr(target, "positions"):
        raise TypeError(
            "tolerance requires SysGraph-like objects with positions."
        )
    n_pattern = len(pattern.numbers)
    rows = np.asarray(matches, dtype=int)
    if rows.size == 0:
        return []
    rows = rows.reshape(-1, n_pattern)
    tree = _bond_tree(pattern)
    forest_edges, components = _bond_forest(pattern)
    ref_positions = (
        _unwrapped_positions(pattern, np.arange(n_pattern)[None], tree)[0]
        if pattern.is_periodic
        else np.asarray(pattern.positions, dtype=float)
    )
    pat_nums = pattern.numbers[None]
    pattern_adj: list[list[int]] = [[] for _ in range(n_pattern)]
    if pattern.pair is not None and len(pattern.pair):
        for u, v in pattern.P.tolist():
            pattern_adj[int(u)].append(int(v))
            pattern_adj[int(v)].append(int(u))

    target_is_per = bool(target.is_periodic)
    target_cell = (
        np.asarray(target.ase_cell.array, dtype=float)
        if target_is_per
        else np.zeros((3, 3), dtype=float)
    )
    target_pbc = (
        np.asarray(target.ase_pbc, dtype=bool).reshape(3)
        if target_is_per
        else np.zeros(3, dtype=bool)
    )
    raw_pos_all = np.asarray(target.positions, dtype=float)
    # Check whether small-cell boundary flips or disconnected components could
    # cause naive BFS find_mic to miss a valid periodic embedding.
    need_boundary_rescue = target_is_per and (
        len(components) > 1
        or _may_have_half_cell_tie(ref_positions, target_cell, target_pbc)
    )

    results: list[tuple[np.ndarray, float]] = []
    n_rows = len(rows)
    nc_arr: np.ndarray | None = None
    nc_is_2d = False
    if normal_cur is not None:
        nc_arr = np.asarray(normal_cur, dtype=float)
        if nc_arr.ndim == 2:
            if nc_arr.shape != (n_rows, 3):
                raise ValueError(
                    f"normal_cur must have shape (3,) or ({n_rows}, 3), "
                    f"got {nc_arr.shape}."
                )
            nc_is_2d = True
    for s in range(0, n_rows, _ITLEE_MATCH_CHUNK):
        e = min(s + _ITLEE_MATCH_CHUNK, n_rows)
        blk = rows[s:e]
        nc_blk: ArrayLike | None = (
            nc_arr[s:e] if (nc_is_2d and nc_arr is not None) else normal_cur
        )
        if enforce_numbers:
            same_z = np.all(target.numbers[blk] == pat_nums, axis=1)
            if not np.any(same_z):
                continue
            if not np.all(same_z):
                blk = blk[same_z]
                if nc_is_2d and isinstance(nc_blk, np.ndarray):
                    nc_blk = nc_blk[same_z]
        cur_positions = _unwrapped_positions(target, blk, tree)
        valid, rmsd = itlee_check_rows(
            ref_positions,
            cur_positions,
            tolerance,
            allow_reflection=allow_reflection,
            normal_ref=normal_ref,
            normal_cur=nc_blk,
            max_normal_angle=max_normal_angle,
        )
        if need_boundary_rescue:
            # Only rescue rows that failed geometric distance, not rows that
            # passed distance and were rejected by the surface-normal guard.
            dist_failed = (~valid) & (
                rmsd * sqrt(n_pattern) > tolerance + 1e-12
            )
            failed = np.flatnonzero(dist_failed)
            for idx in failed.tolist():
                nc_row: ArrayLike | None = (
                    nc_blk[idx]
                    if (nc_is_2d and isinstance(nc_blk, np.ndarray))
                    else nc_blk
                )
                v_ok, r_val = _unwrap_row_boundary_aware(
                    raw_pos_all[blk[idx]],
                    ref_positions,
                    pattern_adj,
                    forest_edges,
                    components,
                    target_cell,
                    target_pbc,
                    tolerance,
                    allow_reflection,
                    normal_ref=normal_ref,
                    normal_cur_row=nc_row,
                    max_normal_angle=max_normal_angle,
                )
                if v_ok:
                    valid[idx] = True
                    rmsd[idx] = r_val
                elif keep_all and r_val < rmsd[idx]:
                    rmsd[idx] = r_val
        if keep_all:
            for idx in range(len(blk)):
                results.append((blk[idx].copy(), float(rmsd[idx])))
        else:
            keep = np.flatnonzero(valid)
            for idx in keep.tolist():
                results.append((blk[idx].copy(), float(rmsd[idx])))
    return results


def _may_have_half_cell_tie(
    ref_positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> bool:
    """Return True if any periodic cell height is close to 2 * pattern span."""
    if len(ref_positions) < 2 or not bool(np.any(pbc)):
        return False
    from graphatoms.geometry._neighbors_builtin import _orthogonal_periodic_cell

    try:
        ortho = _orthogonal_periodic_cell(cell, pbc)
        inv_o = np.linalg.inv(ortho)
    except (ValueError, np.linalg.LinAlgError):
        return True
    heights = 1.0 / np.linalg.norm(inv_o[:, pbc], axis=0)
    min_h = float(np.min(heights))
    span = float(
        np.max(
            np.linalg.norm(
                ref_positions[:, None, :] - ref_positions[None, :, :], axis=-1
            )
        )
    )
    return min_h <= 2.3 * span + 0.5


def _bond_tree(pattern: BondGraph) -> list[tuple[int, int]]:
    """Return ``(parent, child)`` pattern vertex pairs in BFS order.

    The edges form a spanning forest of the pattern bond graph.  Roots of
    later components get ``parent = 0``.
    """
    g = pattern.get_igraph()
    seen = np.zeros(pattern.natoms, dtype=bool)
    tree: list[tuple[int, int]] = []
    for root in range(pattern.natoms):
        if seen[root]:
            continue
        vids, _, parents = g.bfs(root)
        for v in vids:
            seen[v] = True
            if v != 0:
                p = parents[v]
                # igraph.bfs sets parent == -1 at the root of each component.
                tree.append((0 if (p < 0 or p == v) else int(p), int(v)))
    return tree


def _unwrapped_positions(
    obj: "SysGraph", rows: np.ndarray, tree: list[tuple[int, int]]
) -> np.ndarray:
    """Return ``(n_rows, k, 3)`` positions of each row as one compact cluster.

    For periodic systems the atoms are placed one bond at a time along
    ``tree`` (see :func:`_bond_tree`): each child takes the minimum image of
    its bond to the already placed parent.  A matched cluster that crosses
    the cell boundary therefore stays in one piece, as long as each bond is
    shorter than half the cell.
    """
    raw = np.asarray(obj.positions, dtype=float)[rows]
    if not obj.is_periodic or not tree:
        return raw
    out = raw.copy()
    cell, pbc = obj.ase_cell.array, obj.ase_pbc
    for parent, child in tree:
        delta = displacements_mic(
            raw[:, child] - out[:, parent],
            cell,
            pbc,
        )
        out[:, child] = out[:, parent] + delta
    return out


def _build_match_result(
    matches: list[np.ndarray] | np.ndarray,
    n_target: int,
    n_pattern: int,
    *,
    return_match_target: bool | Literal["sparse"],
) -> np.ndarray | sp.csr_array:
    rows = np.asarray(matches, dtype=int)
    if rows.size == 0:
        if return_match_target == "sparse":
            return sp.csr_array((0, n_target), dtype=np.int32)
        return np.empty(
            (0, n_target if return_match_target else n_pattern), dtype=int
        )
    rows = rows.reshape(-1, n_pattern)
    if return_match_target is False:
        return rows
    if return_match_target == "sparse":
        return match_rows_to_sparse(rows, n_target)
    warnings.warn(
        "return_match_target=True returns a dense (N_match, N_system) array "
        "that uses O(N_match * N_system) memory and is incompatible with "
        "matchmode2nmatch; pass return_match_target=False for the compact "
        "(N_match, N_pattern) layout or return_match_target='sparse' for a "
        "zero-padding CSR matrix.",
        DeprecationWarning,
        stacklevel=3,
    )
    result = -np.ones(shape=(len(rows), n_target), dtype=int)
    result[np.arange(len(rows))[:, None], rows] = np.arange(
        n_pattern, dtype=int
    )
    return result


def match_itlee(
    pattern: "SysGraph",  # small graph
    pattern4match: "SysGraph",  # big graph
    algorithm: Algorithm = "lad",
    return_match_target: bool | Literal["sparse"] = False,
    only_number_color: bool = False,
    only_count: bool = False,
    *,
    tolerance: float | None = None,
    other_tolerance: float | None = None,
    verify_exact: bool = True,
    relax_coordination: bool = True,
    allow_reflection: bool = False,
    return_metrics: bool = False,
    max_branches: int = 200_000,
    backend: Backend = "igraph",
    induced: bool = True,
    target_colors: np.ndarray | None = None,
    unique_sites: bool = False,
    normal_ref: ArrayLike | None = None,
    normal_cur: ArrayLike | None = None,
    max_normal_angle: float | None = None,
) -> int | np.ndarray | sp.csr_array | list[tuple[np.ndarray, float]] | None:
    """Match two pattern by subisomorphisms algorithm.

    Args:
        pattern (SysGraph): the target pattern(small).
        pattern4match (SysGraph): the pattern(big) for matching.
        algorithm (Literal["lad", "vf2"], optional): the igraph
            algorithm; other backends always use VF2.  Defaults to "lad".
        return_match_target (bool, optional): return the legacy dense
            ``(N_match, N_system)`` layout when True (deprecated because of
            O(N_match * N_system) memory). Defaults to False: compact
            ``(N_match, N_pattern)`` rows.
        only_number_color (bool, optional): wether only color
            by numbers. Defaults to False.
        only_count (bool, optional): wether only return matching number.
            Defaults to False.
        tolerance (float | None, optional): ITLEE L2 tolerance in Angstrom.
            ``None`` or ``0`` keeps the exact graph-only behaviour (and emits
            a ``UserWarning`` that geometric verification is skipped).
        other_tolerance (float | None, optional): second tolerance;
            the effective value is ``min(tolerance, other_tolerance)``.
        verify_exact (bool, optional): whether to verify exact candidates
            with ITLEE before falling back to the element-only colour pass.
        relax_coordination (bool, optional): retry with element-only colours
            when the CN-coloured pass has no valid candidate.
        allow_reflection (bool, optional): allow improper rotations.
        return_metrics (bool, optional): return ``(mapping, rmsd)`` pairs
            instead of the legacy numpy match-mode array.  The mapping in
            each pair is a ``(n_pattern,)`` array of target indices.
        max_branches (int, optional): ITLEE search branch cap.  It is
            accepted for API symmetry; the current checker does not search.
        backend: Graph library for the subgraph search.
        induced: Require induced subgraphs. Defaults to True.
        target_colors: Optional per-target-vertex integer colours overriding
            ``pattern4match.node_colors`` for the CN-coloured pass (used by
            local subset matching so boundary atoms keep their full-system
            coordination colour).
        unique_sites: If True, keep the lowest-RMSD representative row per
            distinct unordered target-atom set (deduplicating pattern
            symmetries).
        normal_ref: Optional reference outward normal ``(3,)``.
        normal_cur: Optional target outward normal(s) ``(3,)`` or ``(M, 3)``.
        max_normal_angle: Maximum allowed angle (degrees) between
            ``normal_ref`` and ``R @ normal_cur`` to prevent planar flips.

    Returns:
        int | None | np.ndarray | list[tuple[np.ndarray, float]]:
            If only_count is True, the result is the integer.
            Otherwise, the result is None when no matching found.
                If matched, a (N_match, N_pattern) shape numpy.ndarray is
                returned by default, or (N_match, N_system) when
                ``return_match_target=True``.
            If ``return_metrics`` is True, a list of
            ``(mapping, rmsd)`` tuples is returned instead.
    """
    cls: type = BondGraph
    msg = "The `{:s}` must be a `BondGraph` instance."
    if not isinstance(pattern, cls):
        raise TypeError(msg.format("pattern"))
    if not isinstance(pattern4match, cls):
        raise TypeError(msg.format("pattern4match"))
    n_pattern = len(pattern.numbers)
    n_target = len(pattern4match.numbers)
    if n_target < n_pattern:
        raise ValueError(
            f"Pattern(N={n_pattern}) is too big !!! Target(N={n_target})."
        )

    def search(number_only: bool) -> np.ndarray:
        return _get_subisomorphisms(
            pattern,
            pattern4match,
            number_only,
            algorithm,
            backend,
            induced,
            target_colors=target_colors,
        )

    delta: float | None = None
    if tolerance is None:
        warnings.warn(
            "use_itlee=True with tolerance=None skips ITLEE geometric "
            "verification and performs graph matching only. Pass a positive "
            "tolerance to verify geometry.",
            UserWarning,
            stacklevel=2,
        )
    else:
        tol = float(tolerance)
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tolerance must be finite and non-negative.")
        if tol == 0:
            warnings.warn(
                "use_itlee=True with tolerance=0 skips ITLEE geometric "
                "verification and performs graph matching only. Pass a "
                "positive tolerance to verify geometry.",
                UserWarning,
                stacklevel=2,
            )
        else:
            if other_tolerance is not None:
                otol = float(other_tolerance)
                if not np.isfinite(otol) or otol <= 0:
                    raise ValueError(
                        "other_tolerance must be finite and positive."
                    )
                delta = min(tol, otol)
            else:
                delta = tol
            if delta <= 0:
                raise ValueError("tolerance must be positive.")

    if return_match_target not in (False, True, "sparse"):
        raise ValueError(
            "return_match_target must be False, True or 'sparse', "
            f"got {return_match_target!r}."
        )
    if delta is None:
        out = search(only_number_color)
        if len(out) == 0:
            return None
        rows = np.asarray(out, dtype=int).reshape(-1, n_pattern)
        if unique_sites:
            rows = deduplicate_match_sites(rows)
        if return_metrics:
            return [(row.copy(), float("nan")) for row in rows]
        if only_count:
            # Count on the (n_match, n_pattern) layout; the target layout
            # stores pattern indices, which `matchmode2nmatch` cannot count.
            return count_match_sites(rows)
        return _build_match_result(
            rows,
            n_target,
            n_pattern,
            return_match_target=return_match_target,
        )

    # (is_exact, colour by atomic number only)
    passes: list[tuple[bool, bool]] = [(True, only_number_color)]
    if (not only_number_color) and relax_coordination:
        passes.append((False, True))

    metrics: list[tuple[np.ndarray, float]] = []
    for is_exact, number_only in passes:
        out = search(number_only)
        if len(out) == 0:
            continue
        if (not is_exact) or verify_exact:
            metrics = _filter_matches_by_itlee(
                pattern,
                pattern4match,
                out,
                delta,
                allow_reflection=allow_reflection,
                keep_all=False,
                enforce_numbers=(target_colors is None or number_only),
                normal_ref=normal_ref,
                normal_cur=normal_cur,
                max_normal_angle=max_normal_angle,
            )
        elif return_metrics:
            # Pure output-format flag: report RMSD without filtering out
            # exact-CN matches when verify_exact=False.
            metrics = _filter_matches_by_itlee(
                pattern,
                pattern4match,
                out,
                delta,
                allow_reflection=allow_reflection,
                keep_all=True,
                enforce_numbers=(target_colors is None or number_only),
                normal_ref=normal_ref,
                normal_cur=normal_cur,
                max_normal_angle=max_normal_angle,
            )
        else:
            metrics = [
                (np.asarray(row, dtype=int), float("nan")) for row in out
            ]
        if len(metrics) > 0:
            break

    if len(metrics) == 0:
        return None
    if unique_sites:
        best_by_site: dict[tuple[int, ...], tuple[int, float]] = {}
        for idx, (mapping, rmsd_val) in enumerate(metrics):
            site_key = tuple(sorted(int(x) for x in mapping.tolist()))
            prev = best_by_site.get(site_key)
            if prev is None or (
                np.isfinite(rmsd_val)
                and (not np.isfinite(prev[1]) or rmsd_val < prev[1] - 1e-12)
            ):
                best_by_site[site_key] = (idx, float(rmsd_val))
        keep_indices = sorted(v[0] for v in best_by_site.values())
        metrics = [metrics[i] for i in keep_indices]
    if return_metrics:
        return metrics
    matches_arr = np.asarray(
        [mapping for mapping, _ in metrics], dtype=int
    ).reshape(-1, n_pattern)
    if only_count:
        return count_match_sites(matches_arr)
    return _build_match_result(
        matches_arr,
        n_target,
        n_pattern,
        return_match_target=return_match_target,
    )


def match_local_itlee(
    pattern: "SysGraph | Atoms",
    target: "SysGraph | Atoms",
    center: Sequence[float] | np.ndarray,
    *,
    radius: float | None = None,
    delta: float = 0.5,
    pattern_colors: ArrayLike | None = None,
    target_colors: ArrayLike | None = None,
    allow_reflection: bool = False,
    normal_ref: ArrayLike | None = None,
    normal_cur: ArrayLike | None = None,
    max_normal_angle: float | None = None,
    max_branches: int = 200_000,
    spatial_index: SpatialNeighborIndex | MICKDTree | None = None,
) -> tuple[np.ndarray, ITLIEEResult] | None:
    """Graph-independent PBC-aware local spatial ITLEE matching.

    Extracts all periodic images of ``target`` within ``radius`` of ``center``
    into one contiguous Cartesian cloud and finds an ITLEE-equivalent
    embedding of ``pattern`` without requiring bond perception or subgraph
    isomorphism.  Returns ``(target_indices, ITLIEEResult)`` or ``None``.
    """
    if not (np.isfinite(delta) and float(delta) > 0.0):
        raise ValueError(f"delta must be finite and positive, got {delta!r}.")
    normal_guard = _resolve_normal_guard(
        normal_ref, normal_cur, max_normal_angle
    )
    center_arr = np.asarray(center, dtype=float).reshape(-1)
    if center_arr.shape != (3,) or not np.all(np.isfinite(center_arr)):
        raise ValueError(
            f"center must be a finite 3D point, got shape {center_arr.shape}."
        )

    pat_pos = np.asarray(pattern.positions, dtype=float).reshape(-1, 3)
    pat_nums = np.asarray(pattern.numbers, dtype=np.int64).ravel()
    k = len(pat_nums)
    if k == 0:
        empty_res = _result_from_permutation(
            pat_pos,
            pat_pos,
            np.empty(0, dtype=int),
            float(delta),
            ambiguous=False,
            allow_reflection=allow_reflection,
            normal_guard=normal_guard,
        )
        if normal_guard is not None and not _normal_orientation_ok(
            empty_res.rotation, *normal_guard
        ):
            return None
        return np.empty(0, dtype=np.intp), empty_res

    pat_cols = (
        pat_nums
        if pattern_colors is None
        else np.asarray(pattern_colors, dtype=np.int64).ravel()
    )
    if len(pat_cols) != k:
        raise ValueError(
            f"pattern_colors has length {len(pat_cols)}, expected {k}."
        )

    tgt_pos = np.asarray(target.positions, dtype=float).reshape(-1, 3)
    tgt_nums = np.asarray(target.numbers, dtype=np.int64).ravel()
    n_tgt = len(tgt_nums)
    if n_tgt < k:
        return None
    tgt_cols = (
        tgt_nums
        if target_colors is None
        else np.asarray(target_colors, dtype=np.int64).ravel()
    )
    if len(tgt_cols) != n_tgt:
        raise ValueError(
            f"target_colors has length {len(tgt_cols)}, expected {n_tgt}."
        )

    # Unwrap periodic pattern around its centroid if needed.
    raw_pat_pbc = getattr(pattern, "pbc", None)
    raw_pat_cell = getattr(pattern, "cell", None)
    if raw_pat_pbc is not None and raw_pat_cell is not None:
        pat_pbc = np.asarray(raw_pat_pbc, dtype=bool).reshape(3)
        pat_cell = (
            np.asarray(raw_pat_cell.array, dtype=float)
            if hasattr(raw_pat_cell, "array")
            else np.asarray(raw_pat_cell, dtype=float)
        )
        if np.any(pat_pbc & np.any(pat_cell != 0.0, axis=1)) and k > 1:
            pat_pos = pat_pos[0] + displacements_mic(
                pat_pos - pat_pos[0], pat_cell, pat_pbc
            )

    pat_centroid = pat_pos.mean(axis=0)
    pat_rad = float(np.max(np.linalg.norm(pat_pos - pat_centroid, axis=1)))
    eff_radius = (
        pat_rad + float(delta) + 0.5 if radius is None else float(radius)
    )
    if not np.isfinite(eff_radius) or eff_radius <= 0.0:
        raise ValueError(f"radius must be finite > 0, got {radius!r}.")

    raw_pbc = getattr(target, "pbc", None)
    raw_cell = getattr(target, "cell", None)
    tgt_pbc = (
        np.zeros(3, dtype=bool)
        if raw_pbc is None
        else np.asarray(raw_pbc, dtype=bool).reshape(3)
    )
    if raw_cell is None:
        tgt_cell = np.zeros((3, 3), dtype=float)
    elif hasattr(raw_cell, "array"):
        tgt_cell = np.asarray(raw_cell.array, dtype=float)
    else:
        tgt_cell = np.asarray(raw_cell, dtype=float)
    is_per = bool(np.any(tgt_pbc & np.any(tgt_cell != 0.0, axis=1)))

    tree: MICKDTree | None = None
    if (
        isinstance(spatial_index, SpatialNeighborIndex)
        and spatial_index.cutoff >= eff_radius
    ):
        tree = spatial_index.tree
    elif (
        isinstance(spatial_index, MICKDTree)
        and spatial_index.cutoff >= eff_radius
    ):
        tree = spatial_index
    if tree is None:
        tree = MICKDTree(
            tgt_pos,
            cell=tgt_cell if is_per else None,
            pbc=tgt_pbc if is_per else False,
            cutoff=eff_radius,
        )

    _, j_orig, _, disp = tree.query_all_images(
        center_arr.reshape(1, 3), cutoff=eff_radius
    )
    m = len(j_orig)
    if m < k:
        return None
    local_pos = center_arr[None, :] + disp
    local_cols = tgt_cols[j_orig]

    # Verify target cloud has at least as many atoms of each colour as pattern.
    u_pc, c_pc = np.unique(pat_cols, return_counts=True)
    for col, cnt in zip(u_pc.tolist(), c_pc.tolist(), strict=True):
        if int(np.sum(local_cols == col)) < cnt:
            return None

    if m == k:
        res = itlee_equiv(
            pat_pos,
            local_pos,
            float(delta),
            ref_colors=pat_cols,
            cur_colors=local_cols,
            allow_reflection=allow_reflection,
            max_branches=max_branches,
            normal_ref=normal_ref,
            normal_cur=normal_cur,
            max_normal_angle=max_normal_angle,
        )
        if res is None:
            return None
        mapped_global = j_orig[np.asarray(res.permutation, dtype=np.intp)]
        if len(np.unique(mapped_global)) != k:
            return None
        return mapped_global, res

    if k == 1:
        cands = np.flatnonzero(local_cols == pat_cols[0])
        if cands.size == 0:
            return None
        best_c = int(cands[int(np.argmin(np.linalg.norm(disp[cands], axis=1)))])
        res1 = _result_from_permutation(
            pat_pos,
            local_pos[[best_c]],
            np.array([0], dtype=int),
            float(delta),
            ambiguous=False,
            allow_reflection=allow_reflection,
            normal_guard=normal_guard,
        )
        if normal_guard is not None and not _normal_orientation_ok(
            res1.rotation, *normal_guard
        ):
            return None
        return np.array([int(j_orig[best_c])], dtype=np.intp), res1

    if k == 2:
        d_ref01 = float(np.linalg.norm(pat_pos[1] - pat_pos[0]))
        tol2 = sqrt(2.0) * float(delta) + 1e-12
        c0 = np.flatnonzero(local_cols == pat_cols[0])
        c1 = np.flatnonzero(local_cols == pat_cols[1])
        best_pair: tuple[np.ndarray, ITLIEEResult] | None = None
        for i0 in c0.tolist():
            for i1 in c1.tolist():
                if int(j_orig[i0]) == int(j_orig[i1]):
                    continue
                d_cur01 = float(np.linalg.norm(local_pos[i1] - local_pos[i0]))
                if abs(d_cur01 - d_ref01) > tol2:
                    continue
                res2 = _result_from_permutation(
                    pat_pos,
                    local_pos[[i0, i1]],
                    np.array([0, 1], dtype=int),
                    float(delta),
                    ambiguous=False,
                    allow_reflection=allow_reflection,
                    normal_guard=normal_guard,
                )
                if (
                    res2.is_valid
                    and (
                        normal_guard is None
                        or _normal_orientation_ok(res2.rotation, *normal_guard)
                    )
                    and (best_pair is None or res2.rmsd < best_pair[1].rmsd)
                ):
                    best_pair = (
                        np.array(
                            [int(j_orig[i0]), int(j_orig[i1])],
                            dtype=np.intp,
                        ),
                        res2,
                    )
        return best_pair

    # k >= 3, m > k: 3-point triad alignment + rectangular Hungarian assignment.
    from scipy.optimize import linear_sum_assignment

    d_ref = np.linalg.norm(pat_pos[:, None, :] - pat_pos[None, :, :], axis=-1)
    d_loc = np.linalg.norm(
        local_pos[:, None, :] - local_pos[None, :, :], axis=-1
    )
    count_map = {
        col: int(cnt)
        for col, cnt in zip(u_pc.tolist(), c_pc.tolist(), strict=True)
    }
    a = _anchor_index(pat_pos, pat_cols)
    b_pool = [
        idx for idx in range(k) if idx != a and float(d_ref[a, idx]) > 1e-4
    ]
    if not b_pool:
        return None
    b = min(
        b_pool,
        key=lambda idx: (
            count_map[int(pat_cols[idx])],
            -float(d_ref[a, idx]),
            idx,
        ),
    )
    v_ab = pat_pos[b] - pat_pos[a]
    areas = np.linalg.norm(
        np.cross(v_ab[None, :], pat_pos - pat_pos[a]), axis=1
    )
    areas[a] = 0.0
    areas[b] = 0.0
    max_area = float(np.max(areas))
    tol = sqrt(2.0) * float(delta) + 1e-12
    d_ab = float(d_ref[a, b])
    color_blocks = [
        (np.flatnonzero(pat_cols == col), np.flatnonzero(local_cols == col))
        for col in u_pc
    ]
    a_cands = np.flatnonzero(local_cols == pat_cols[a])
    b_cmask = local_cols == pat_cols[b]

    if max_area < 1e-5:
        # Collinear pattern (e.g. CO2, C2H2, N2O): 2-point principal-axis
        # alignment + rectangular Hungarian assignment + Kabsch verification.
        n_ab = float(np.linalg.norm(v_ab))
        if n_ab < 1e-7:
            return None
        dir_ref = v_ab / n_ab
        best_lin: tuple[np.ndarray, ITLIEEResult] | None = None
        tried_lin = 0
        for a_c in a_cands.tolist():
            b_mask = b_cmask & (np.abs(d_loc[a_c] - d_ab) <= tol)
            b_mask[a_c] = False
            for b_c in np.flatnonzero(b_mask).tolist():
                tried_lin += 1
                if tried_lin > max_branches:
                    return best_lin
                v_cur = local_pos[b_c] - local_pos[a_c]
                n_cur_v = float(np.linalg.norm(v_cur))
                if n_cur_v < 1e-7:
                    continue
                rot_init = _shortest_arc_rotation(v_cur / n_cur_v, dir_ref)
                loc_aligned = (
                    local_pos - local_pos[a_c]
                ) @ rot_init.T + pat_pos[a]
                chosen_local = np.empty(k, dtype=np.intp)
                for r_idx, c_idx in color_blocks:
                    diff = (
                        pat_pos[r_idx][:, None, :]
                        - loc_aligned[c_idx][None, :, :]
                    )
                    cost = np.einsum("ijk,ijk->ij", diff, diff)
                    r_sol, c_sol = linear_sum_assignment(cost)
                    chosen_local[r_idx[r_sol]] = c_idx[c_sol]
                mapped_global = j_orig[chosen_local]
                if len(np.unique(mapped_global)) != k:
                    continue
                res = _result_from_permutation(
                    pat_pos,
                    local_pos[chosen_local],
                    np.arange(k, dtype=int),
                    float(delta),
                    ambiguous=False,
                    allow_reflection=allow_reflection,
                    normal_guard=normal_guard,
                )
                if (
                    res.is_valid
                    and (
                        normal_guard is None
                        or _normal_orientation_ok(res.rotation, *normal_guard)
                    )
                    and (best_lin is None or res.rmsd < best_lin[1].rmsd)
                ):
                    best_lin = (mapped_global.copy(), res)
                    if res.rmsd < 1e-6:
                        return best_lin
        return best_lin

    c_pool = np.flatnonzero(areas >= 0.25 * max_area).tolist()
    c = min(
        c_pool,
        key=lambda idx: (
            count_map[int(pat_cols[idx])],
            -float(areas[idx]),
            idx,
        ),
    )
    frame_ref = _triad_frame(pat_pos[a], pat_pos[b], pat_pos[c])
    if frame_ref is None:
        return None

    d_ac, d_bc = (
        float(d_ref[a, c]),
        float(d_ref[b, c]),
    )
    c_cmask = local_cols == pat_cols[c]
    signs = (1.0, -1.0) if allow_reflection else (1.0,)

    best: tuple[np.ndarray, ITLIEEResult] | None = None
    tried = 0
    for a_c in a_cands.tolist():
        b_mask = b_cmask & (np.abs(d_loc[a_c] - d_ab) <= tol)
        b_mask[a_c] = False
        b_list = np.flatnonzero(b_mask)
        if b_list.size == 0:
            continue
        c_mask_a = c_cmask & (np.abs(d_loc[a_c] - d_ac) <= tol)
        c_mask_a[a_c] = False
        if not np.any(c_mask_a):
            continue
        for b_c in b_list.tolist():
            c_mask = c_mask_a & (np.abs(d_loc[b_c] - d_bc) <= tol)
            c_mask[b_c] = False
            for c_c in np.flatnonzero(c_mask).tolist():
                tried += 1
                if tried > max_branches:
                    return best
                frame_cur = _triad_frame(
                    local_pos[a_c], local_pos[b_c], local_pos[c_c]
                )
                if frame_cur is None:
                    continue
                for sgn in signs:
                    f_cur = frame_cur.copy()
                    if sgn < 0.0:
                        f_cur[:, 2] *= -1.0
                    rot_init = frame_ref @ f_cur.T
                    if normal_guard is not None:
                        n_r, n_c, min_cos = normal_guard
                        if float(np.dot(n_r, rot_init @ n_c)) < min_cos - 0.5:
                            continue
                    loc_aligned = (
                        local_pos - local_pos[a_c]
                    ) @ rot_init.T + pat_pos[a]
                    chosen_local = np.empty(k, dtype=np.intp)
                    for r_idx, c_idx in color_blocks:
                        diff = (
                            pat_pos[r_idx][:, None, :]
                            - loc_aligned[c_idx][None, :, :]
                        )
                        cost = np.einsum("ijk,ijk->ij", diff, diff)
                        r_sol, c_sol = linear_sum_assignment(cost)
                        chosen_local[r_idx[r_sol]] = c_idx[c_sol]
                    mapped_global = j_orig[chosen_local]
                    if len(np.unique(mapped_global)) != k:
                        continue
                    res = _result_from_permutation(
                        pat_pos,
                        local_pos[chosen_local],
                        np.arange(k, dtype=int),
                        float(delta),
                        ambiguous=False,
                        allow_reflection=allow_reflection,
                        normal_guard=normal_guard,
                    )
                    if (
                        res.is_valid
                        and (
                            normal_guard is None
                            or _normal_orientation_ok(
                                res.rotation, *normal_guard
                            )
                        )
                        and (best is None or res.rmsd < best[1].rmsd)
                    ):
                        best = (mapped_global.copy(), res)
                        if res.rmsd < 1e-6:
                            return best
    return best
