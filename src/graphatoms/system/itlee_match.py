"""Subgraph matching filtered by ITLEE geometric equivalence."""

from typing import TYPE_CHECKING, Literal
import warnings

import numpy as np
from ase.geometry import find_mic
from scipy import sparse as sp

from graphatoms.geometry.itlee import itlee_check_rows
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
    from graphatoms.system.graph import SysGraph

__all__ = ["match_itlee"]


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


def _filter_matches_by_itlee(
    pattern: "SysGraph",
    target: "SysGraph",
    matches: list[list[int]] | np.ndarray,
    tolerance: float,
    *,
    allow_reflection: bool,
) -> list[tuple[np.ndarray, float]]:
    """Keep graph embeddings whose geometry passes the ITLEE criterion."""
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
    ref_positions = _unwrapped_positions(
        pattern, np.arange(n_pattern)[None], tree
    )[0]
    pat_nums = pattern.numbers[None]
    # Process large match tables in bounded chunks to avoid allocating one
    # giant (N_match, k, 3) float64 tensor during periodic unwrapping & SVD.
    results: list[tuple[np.ndarray, float]] = []
    n_rows = len(rows)
    for s in range(0, n_rows, _ITLEE_MATCH_CHUNK):
        e = min(s + _ITLEE_MATCH_CHUNK, n_rows)
        blk = rows[s:e]
        same_z = np.all(target.numbers[blk] == pat_nums, axis=1)
        if not np.any(same_z):
            continue
        if not np.all(same_z):
            blk = blk[same_z]
        cur_positions = _unwrapped_positions(target, blk, tree)
        valid, rmsd = itlee_check_rows(
            ref_positions,
            cur_positions,
            tolerance,
            allow_reflection=allow_reflection,
        )
        keep = np.flatnonzero(valid)
        for idx in keep.tolist():
            results.append((blk[idx].copy(), float(rmsd[idx])))
    return results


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
    cell, pbc = obj.ase_cell, obj.ase_pbc
    for parent, child in tree:
        delta, _ = find_mic(
            raw[:, child] - out[:, parent],
            cell,
            pbc=pbc,  # type: ignore[arg-type]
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
        if tol < 0:
            raise ValueError("tolerance must be non-negative.")
        if tol == 0:
            warnings.warn(
                "use_itlee=True with tolerance=0 skips ITLEE geometric "
                "verification and performs graph matching only. Pass a "
                "positive tolerance to verify geometry.",
                UserWarning,
                stacklevel=2,
            )
        else:
            delta = (
                tol
                if other_tolerance is None
                else min(tol, float(other_tolerance))
            )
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
        if only_count:
            # Count on the (n_match, n_pattern) layout; the target layout
            # stores pattern indices, which `matchmode2nmatch` cannot count.
            return count_match_sites(np.asarray(out, dtype=int))
        rows = np.asarray(out, dtype=int).reshape(-1, n_pattern)
        if unique_sites:
            rows = deduplicate_match_sites(rows)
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
        if (not is_exact) or verify_exact or return_metrics:
            metrics = _filter_matches_by_itlee(
                pattern,
                pattern4match,
                out,
                delta,
                allow_reflection=allow_reflection,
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
