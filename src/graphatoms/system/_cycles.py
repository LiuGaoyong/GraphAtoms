"""Chordless cycle enumeration and induced edge-subgraph helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from igraph import Graph as IGraph

__all__ = ["_chordless_cycle_tuples", "_subgraph_edges", "chordless_cycles"]


def _chordless_cycle_tuples(
    igraph: IGraph,
    max_ncore: Literal[3, 4, 5, 6] = 3,
    batch: ArrayLike | list[int | bool] | int | None = None,
    batch_nbr_order: int = 3,
) -> list[tuple[int, ...]]:
    """Enumerate chordless cycles (C3..C6) as sorted vertex-id tuples.

    The search runs directly on the induced neighbourhood adjacency, using
    canonical cycle orientation (the minimum vertex is first and the second
    is smaller than the last) so every chordless cycle is found exactly once
    without LAD or full-graph isolated-vertex scans.
    """
    n = igraph.vcount()
    _batch = np.arange(n)
    if batch is None:
        batch_arr = _batch
    else:
        b_arr = np.asarray(batch)
        if b_arr.dtype in (bool, np.bool_):
            if b_arr.shape != (n,):
                raise ValueError(
                    f"Boolean `batch` must have length {n}, got {b_arr.shape}."
                )
            batch_arr = _batch[b_arr]
        elif np.isscalar(batch):
            batch_arr = np.asarray(b_arr, dtype=int).reshape(-1)
        else:
            batch_arr = np.asarray(batch, dtype=int).reshape(-1)
    if not np.all(np.isin(batch_arr, _batch)):
        raise ValueError("`batch` contains invalid atom indices.")
    if max_ncore not in (3, 4, 5, 6):
        raise ValueError(
            f"Invalid max_ncore value: {max_ncore}."
            " Only 3, 4, 5 and 6 are supported here."
        )
    if batch_arr.size == 0:
        return []

    if int(batch_nbr_order) == 0:
        nbr = np.unique(batch_arr)
    else:
        nbr_list = igraph.neighborhood(
            batch_arr, order=batch_nbr_order, mindist=0
        )
        nbr = np.unique(
            np.concatenate([np.asarray(i, dtype=int) for i in nbr_list])
        )
    k_sub = len(nbr)
    if k_sub == 0:
        return []

    sub = igraph.subgraph(nbr.tolist())
    adj: list[set[int]] = [set(a) for a in sub.get_adjlist()]
    nbr_tolist = nbr.tolist()
    cycles: list[tuple[int, ...]] = []

    # C3: triangles u < v < w with edges among all three.
    for u in range(k_sub):
        nu = adj[u]
        if len(nu) < 2:
            continue
        for v in nu:
            if v <= u:
                continue
            common = nu & adj[v]
            for w in common:
                if w > v:
                    cycles.append((nbr_tolist[u], nbr_tolist[v], nbr_tolist[w]))

    if max_ncore >= 4:

        def _search(
            path: list[int],
            path_set: set[int],
            start_v: int,
            length: int,
            u: int,
        ) -> None:
            cur = path[-1]
            depth = len(path)
            if depth == length:
                return
            for nxt in adj[cur]:
                if nxt <= u or nxt in path_set:
                    continue
                if depth == length - 1:
                    if nxt not in adj[u]:
                        continue
                    if any(prev in adj[nxt] for prev in path[1:-1]):
                        continue
                    if start_v > nxt:
                        continue
                    cyc = tuple(
                        sorted(
                            [nbr_tolist[p] for p in path] + [nbr_tolist[nxt]]
                        )
                    )
                    cycles.append(cyc)
                    continue
                if nxt in adj[u]:
                    continue
                if any(prev in adj[nxt] for prev in path[:-1]):
                    continue
                path.append(nxt)
                path_set.add(nxt)
                _search(path, path_set, start_v, length, u)
                path.pop()
                path_set.remove(nxt)

        for length in range(4, max_ncore + 1):
            for u in range(k_sub):
                nu = adj[u]
                if len(nu) < 2:
                    continue
                for v in nu:
                    if v <= u:
                        continue
                    _search([u, v], {u, v}, v, length, u)
    cycles.sort()
    return cycles


def chordless_cycles(
    igraph: IGraph,
    max_ncore: Literal[3, 4, 5, 6] = 3,
    batch: ArrayLike | list[int | bool] | int | None = None,
    batch_nbr_order: int = 3,
) -> np.ndarray:
    """Return chordless cycles mask array ``(n_site, n_atoms)``."""
    n = igraph.vcount()
    cycles = _chordless_cycle_tuples(
        igraph,
        max_ncore=max_ncore,
        batch=batch,
        batch_nbr_order=batch_nbr_order,
    )
    if not cycles:
        return np.zeros((0, n), dtype=bool)
    result = np.zeros((len(cycles), n), dtype=bool)
    for idx, cyc in enumerate(cycles):
        result[idx, list(cyc)] = True
    return result


def _subgraph_edges(
    igraph: IGraph,
    active: np.ndarray | list[int] | list[bool] | None = None,
) -> IGraph:
    """Return the edge subgraph with only active bonds included."""
    active_arr, n = np.asarray(active), igraph.vcount()
    if active_arr.dtype in (bool, np.bool_):
        active_arr = np.arange(n)[active_arr]
    active_arr = np.asarray(active_arr, dtype=int)
    if not np.all(np.isin(active_arr, np.arange(n))):
        raise ValueError("`active` contains invalid atom indices.")
    active_bonds = igraph.es.select(_within=active_arr)
    return igraph.subgraph_edges(active_bonds, delete_vertices=False)
