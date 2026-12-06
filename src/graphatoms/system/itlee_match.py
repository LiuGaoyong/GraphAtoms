"""Subgraph matching filtered by ITLEE geometric equivalence."""

from typing import TYPE_CHECKING, Literal

import numpy as np
from ase.geometry import find_mic

from graphatoms.geometry.itlee import itlee_check_rows
from graphatoms.system.bonds import (
    BondGraph,
    matchmode2nmatch,
    subgraph_isomorphisms_between,
)
from graphatoms.system.subiso import Backend

if TYPE_CHECKING:
    from graphatoms.system.graph import SysGraph

__all__ = ["match_itlee"]


def _get_subisomorphisms(
    pattern: BondGraph,
    target: BondGraph,
    only_number_color: bool,
    algorithm: Literal["lad", "vf2"],
    backend: Backend,
    induced: bool,
) -> np.ndarray:
    """Return subgraph isomorphism mappings for the given colours."""
    return subgraph_isomorphisms_between(
        pattern,
        target,
        backend=backend,
        algorithm=algorithm,
        induced=induced,
        only_number_color=only_number_color,
    )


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
    cur_positions = _unwrapped_positions(target, rows, tree)
    # Rows come from a coloured subgraph search, but the colours may be the
    # relaxed (element-only) ones, so the element check is still needed.
    same_z = np.all(target.numbers[rows] == pattern.numbers[None], axis=1)
    valid, rmsd = itlee_check_rows(
        ref_positions,
        cur_positions,
        tolerance,
        allow_reflection=allow_reflection,
    )
    keep = np.flatnonzero(valid & same_z)
    return [(rows[i].copy(), float(rmsd[i])) for i in keep]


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
                tree.append((0 if p == v else int(p), int(v)))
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
    matches: list[np.ndarray],
    n_target: int,
    n_pattern: int,
    *,
    return_match_target: bool,
) -> np.ndarray:
    rows = np.asarray(matches, dtype=int)
    if rows.size == 0:
        return np.empty((0, n_target if return_match_target else n_pattern))
    rows = rows.reshape(-1, n_pattern)
    if not return_match_target:
        return rows
    result = -np.ones(shape=(len(rows), n_target), dtype=int)
    result[
        np.column_stack([np.arange(len(rows))] * n_pattern),
        rows,
    ] = np.arange(n_pattern, dtype=int)
    return result


def match_itlee(
    pattern: "SysGraph",  # small graph
    pattern4match: "SysGraph",  # big graph
    algorithm: Literal["lad", "vf2"] = "lad",
    return_match_target: bool = True,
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
) -> int | np.ndarray | list[tuple[np.ndarray, float]] | None:
    """Match two pattern by subisomorphisms algorithm.

    Args:
        pattern (SysGraph): the target pattern(small).
        pattern4match (SysGraph): the pattern(big) for matching.
        algorithm (Literal["lad", "vf2"], optional): the igraph algorithm;
            other backends always use VF2.  Defaults to "lad".
        backend: Graph library for the subgraph search.
        induced: Require induced subgraphs. Defaults to True.
        return_match_target (bool, optional): wether return matched
            indexes for target pattern. Defaults to True.
        only_number_color (bool, optional): wether only color
            by numbers. Defaults to False.
        only_count (bool, optional): wether only return matching number.
            Defaults to False.
        tolerance (float | None, optional): ITLEE L2 tolerance in Angstrom.
            ``None`` or ``0`` keeps the exact behaviour; negative values
            raise ``ValueError``.
        other_tolerance (float | None, optional): second tolerance; the
            effective value is ``min(tolerance, other_tolerance)``.
        verify_exact (bool, optional): verify exact candidates with ITLEE
            before falling back to the element-only colour pass.
        relax_coordination (bool, optional): retry with element-only
            colours when the CN-coloured pass has no valid candidate.
        allow_reflection (bool, optional): allow improper rotations.
        return_metrics (bool, optional): return ``(mapping, rmsd)`` pairs;
            the mapping is a ``(n_pattern,)`` array of target indices.
        max_branches (int, optional): ITLEE search branch cap.  It is
            accepted for API symmetry; the current checker does not search.

    Returns:
        int | None | np.ndarray | list[tuple[np.ndarray, float]]:
            If only_count is True, the result is the integer.
            Otherwise, the result is None when no matching found.
                If matched, a (N_match, N_pattern)
                shape numpy.ndarray will be outputed.
            If ``return_metrics`` is True, a list of ``(mapping, rmsd)``
            tuples is returned instead.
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
        )

    delta: float | None = None
    if tolerance is not None:
        if float(tolerance) < 0:
            raise ValueError("tolerance must be non-negative.")
        if float(tolerance) > 0:
            delta = (
                float(tolerance)
                if other_tolerance is None
                else min(float(tolerance), float(other_tolerance))
            )
            if delta <= 0:
                raise ValueError("tolerance must be positive.")

    if delta is None:
        out = search(only_number_color)
        if len(out) == 0:
            return None
        if only_count:
            # Count on the (n_match, n_pattern) layout; the target layout
            # stores pattern indices, which `matchmode2nmatch` cannot count.
            return matchmode2nmatch(np.asarray(out, dtype=int))
        return _build_match_result(
            [np.asarray(row, dtype=int) for row in out],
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
    if return_metrics:
        return metrics
    matches = [mapping for mapping, _ in metrics]
    if only_count:
        return matchmode2nmatch(np.asarray(matches, dtype=int))
    return _build_match_result(
        matches,
        n_target,
        n_pattern,
        return_match_target=return_match_target,
    )
