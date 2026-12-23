"""Surface site-core enumeration and symmetry-orbit reduction helpers."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Literal

import numpy as np

from graphatoms.system.bonds import _hash_text
from graphatoms.system.local_key import _CN_STRIDE, marked_core_key

if TYPE_CHECKING:
    from graphatoms.system.system import System

__all__ = [
    "_analysis_site_indices",
    "_analysis_site_with_orbits",
    "_collect_site_tuples",
    "_orbit_groups_bliss",
    "_sites_to_bool_matrix",
    "_validate_site_args",
    "analysis_site",
]


def _validate_site_args(
    sys: System,
    active: np.ndarray | None,
    max_ncore: int,
    *,
    require_outer: bool = True,
) -> np.ndarray:
    if sys.pair is None or (require_outer and sys.is_outer is None):
        raise ValueError("Please run analysis first on the System.")
    if not 0 <= max_ncore <= 6:
        raise ValueError(f"max_ncore must be in [0, 6], got {max_ncore}.")
    n = len(sys)
    if active is None:
        if sys.is_outer is None:
            return np.ones(n, dtype=bool)
        return np.asarray(sys.is_outer, dtype=bool)
    active_in = np.asarray(active, dtype=bool)
    if active_in.shape != (n,):
        raise ValueError(
            f"`active` has shape {active_in.shape}, expected ({n},)."
        )
    if require_outer and sys.is_outer is not None:
        return active_in & np.asarray(sys.is_outer, dtype=bool)
    return active_in


def _is_valid_geometric_cycle(
    cyc: tuple[int, ...],
    adj_sets: list[set[int]],
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
    slab_proj: np.ndarray | None,
    slab_span: float,
) -> bool:
    """Reject winding periodic, collinear, and slab-spanning vertical cycles."""
    k = len(cyc)
    if k < 3:
        return True
    # Filter vertical cycles spanning opposite faces of a thin 2-layer slab
    # (where all atoms are outer).
    if slab_proj is not None and slab_span > 1.0:
        z_vals = slab_proj[list(cyc)]
        if float(z_vals.max() - z_vals.min()) >= 0.75 * slab_span:
            return False

    # Reconstruct cyclic vertex order (every chordless cycle is 2-regular).
    cyc_set = set(cyc)
    order: list[int] = [cyc[0]]
    prev = -1
    cur = cyc[0]
    for _ in range(k - 1):
        nxt = -1
        for nb in adj_sets[cur]:
            if nb in cyc_set and nb != prev:
                nxt = nb
                break
        if nxt < 0:
            return False
        order.append(nxt)
        prev, cur = cur, nxt
    if order[0] not in adj_sets[order[-1]]:
        return False

    pts = np.empty((k, 3), dtype=float)
    pts[0] = positions[order[0]]
    if cell is not None and pbc is not None and bool(np.any(pbc)):
        from graphatoms.geometry.neighbors import displacements_mic

        vecs = np.empty((k, 3), dtype=float)
        for idx in range(k):
            u = order[idx]
            v = order[(idx + 1) % k]
            vecs[idx] = positions[v] - positions[u]
        mic_edges = displacements_mic(vecs, cell, pbc)
        # Check winding closure. On 2x2 cells a valid triangle can have an edge
        # sitting right on a +-0.5 fractional face; allow sign flip on edges
        # near half-cell only when all edges remain short and non-collinear.
        closure = mic_edges.sum(axis=0)
        if float(np.linalg.norm(closure)) > 0.25:
            # Verify whether flipping one half-cell edge closes the cycle
            # (e.g. a real 2x2 fcc111 hollow triangle vs a collinear 3x3 ring).
            closed = False
            for r in range(k):
                alt = mic_edges.copy()
                alt[r] = -alt[r]
                if float(np.linalg.norm(alt.sum(axis=0))) <= 0.25:
                    mic_edges = alt
                    closed = True
                    break
            if not closed:
                return False
        for idx in range(k - 1):
            pts[idx + 1] = pts[idx] + mic_edges[idx]
    else:
        for idx in range(1, k):
            pts[idx] = positions[order[idx]]

    # Reject collinear / zero-area degenerate cycles.
    centered = pts - pts.mean(axis=0)
    s = np.linalg.svd(centered, compute_uv=False)
    return bool(s.size >= 2 and float(s[1]) >= 0.25)


def _collect_site_tuples(
    sys: System,
    active: np.ndarray,
    max_ncore: int,
    *,
    require_outer: bool = True,
) -> list[tuple[int, ...]]:
    """Collect candidate site cores as sorted atom-index tuples."""
    is_active = np.asarray(active, dtype=bool)
    singles = np.flatnonzero(is_active)
    if singles.size == 0 or max_ncore == 0:
        return []
    sites: list[tuple[int, ...]] = [(int(i),) for i in singles]
    if max_ncore >= 2:
        pair = np.asarray(sys.pair, dtype=int).reshape(-1, 2)
        if pair.size:
            pairs = pair[is_active[pair[:, 0]] & is_active[pair[:, 1]]]
            sites.extend((int(u), int(v)) for u, v in pairs.tolist() if u < v)
    if max_ncore >= 3:
        from graphatoms.system.bonds import _chordless_cycle_tuples

        raw_cycles = _chordless_cycle_tuples(
            sys.get_igraph(),
            max_ncore=max_ncore,  # type: ignore[arg-type]
            batch=is_active,
            batch_nbr_order=0,
        )
        if raw_cycles:
            n = len(sys)
            adj_sets: list[set[int]] = [set() for _ in range(n)]
            for u, v in np.asarray(sys.pair, dtype=int).reshape(-1, 2).tolist():
                adj_sets[u].add(v)
                adj_sets[v].add(u)
            pos = np.asarray(sys.positions, dtype=float)
            is_per = bool(sys.is_periodic)
            cell = sys.ase_cell.array if is_per else None
            pbc = (
                np.asarray(sys.ase_pbc, dtype=bool).reshape(3)
                if is_per
                else None
            )
            # Detect thin all-outer 2D slabs to filter slab-spanning internal
            # vertical cycles between top and bottom faces.
            slab_proj: np.ndarray | None = None
            slab_span = 0.0
            if (
                require_outer
                and is_per
                and cell is not None
                and pbc is not None
                and int(np.sum(pbc)) == 2
                and sys.is_outer is not None
                and bool(np.all(sys.is_outer))
                and n >= 6
            ):
                from graphatoms.geometry._neighbors_builtin import (
                    _orthogonal_periodic_cell,
                )

                ortho = _orthogonal_periodic_cell(cell, pbc)
                np_axis = int(np.flatnonzero(~pbc)[0])
                u_perp = ortho[np_axis] / max(
                    float(np.linalg.norm(ortho[np_axis])), 1e-12
                )
                proj_arr = pos @ u_perp
                slab_proj = proj_arr
                slab_span = float(proj_arr.max() - proj_arr.min())
            for cyc in raw_cycles:
                if _is_valid_geometric_cycle(
                    cyc, adj_sets, pos, cell, pbc, slab_proj, slab_span
                ):
                    sites.append(cyc)
    return sites


def _orbit_groups_bliss(
    sys: System,
    unique_sites: list[tuple[int, ...]],
) -> list[list[int]]:
    """Group candidate tuples into orbits of the coloured automorphism group."""
    n = len(unique_sites)
    if n == 0:
        return []
    g = sys.get_igraph()
    cn = sys.CN_MATRIX
    base_colors = _CN_STRIDE * cn + np.asarray(sys.numbers, dtype=np.int64)
    _, dense_colors = np.unique(base_colors, return_inverse=True)
    gens = g.automorphism_group(color=dense_colors.astype(int).tolist())
    if not gens:
        return [[i] for i in range(n)]

    gens_arr = [np.asarray(p, dtype=np.int64) for p in gens]
    tuple_to_id: dict[tuple[int, ...], int] = {
        site: i for i, site in enumerate(unique_sites)
    }
    tuples: list[tuple[int, ...]] = list(unique_sites)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    queue: deque[int] = deque(range(n))
    processed: list[bool] = [False] * n
    while queue:
        i = queue.popleft()
        if processed[i]:
            continue
        processed[i] = True
        t = tuples[i]
        for p in gens_arr:
            mapped = tuple(sorted(int(p[a]) for a in t))
            j = tuple_to_id.get(mapped)
            if j is None:
                j = len(tuples)
                tuple_to_id[mapped] = j
                tuples.append(mapped)
                parent.append(j)
                processed.append(False)
                queue.append(j)
            union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _analysis_site_with_orbits(
    sys: System,
    active: np.ndarray | None = None,
    max_ncore: int = 3,
    *,
    reduce_method: Literal["wl", "bliss"] = "bliss",
    require_outer: bool = True,
) -> tuple[list[tuple[int, ...]], np.ndarray, list[list[tuple[int, ...]]]]:
    """Return ``(representatives, orbit_counts, orbit_groups)``."""
    active_arr = _validate_site_args(
        sys, active, max_ncore, require_outer=require_outer
    )
    sites = _collect_site_tuples(
        sys, active_arr, max_ncore, require_outer=require_outer
    )
    if not sites:
        return [], np.empty(0, dtype=np.int64), []

    if reduce_method == "wl":
        atom_hashes = sys.hashes
        indptr, indices = sys._neighbor_csr()
        grouped: dict[str, list[tuple[int, ...]]] = {}
        for site in sites:
            core_key = "-".join(sorted(atom_hashes[i] for i in site))
            if len(site) >= 2:
                # Include shared-neighbor multiplicities outside the core so
                # WL distinguishes topologically distinct multi-atom sites
                # composed of equivalent surface atoms (e.g. fcc vs hcp hollow).
                site_set = set(site)
                nbr_counts: dict[int, int] = {}
                for u in site:
                    for v in indices[
                        int(indptr[u]) : int(indptr[u + 1])
                    ].tolist():
                        if v not in site_set:
                            nbr_counts[v] = nbr_counts.get(v, 0) + 1
                shared = sorted(
                    f"{cnt}:{atom_hashes[v]}"
                    for v, cnt in nbr_counts.items()
                    if cnt >= 2
                )
                h = _hash_text(core_key + "\x00" + "|".join(shared))
            else:
                h = _hash_text(core_key)
            grouped.setdefault(h, []).append(site)
        sorted_keys = sorted(grouped)
        reps = [grouped[k][0] for k in sorted_keys]
        groups = [grouped[k] for k in sorted_keys]
        counts = np.asarray([len(g) for g in groups], dtype=np.int64)
        return reps, counts, groups
    if reduce_method == "bliss":
        seen: set[tuple[int, ...]] = set()
        unique_sites: list[tuple[int, ...]] = []
        for site in sites:
            if site not in seen:
                seen.add(site)
                unique_sites.append(site)
        orbits = _orbit_groups_bliss(sys, unique_sites)
        orb_entries = [
            (unique_sites[min(orb)], [unique_sites[i] for i in sorted(orb)])
            for orb in orbits
        ]
        if len(orb_entries) <= 256:
            keyed = [
                (marked_core_key(sys, rep), rep, grp)
                for rep, grp in orb_entries
            ]
            keyed.sort(key=lambda item: item[0])
            reps = [rep for _, rep, _ in keyed]
            groups = [grp for _, _, grp in keyed]
        else:
            orb_entries.sort(key=lambda item: item[0])
            reps = [rep for rep, _ in orb_entries]
            groups = [grp for _, grp in orb_entries]
        counts = np.asarray([len(g) for g in groups], dtype=np.int64)
        return reps, counts, groups
    raise ValueError(
        f"reduce_method must be 'wl' or 'bliss', got {reduce_method!r}."
    )


def _analysis_site_indices(
    sys: System,
    active: np.ndarray | None = None,
    max_ncore: int = 3,
    *,
    reduce_method: Literal["wl", "bliss"] = "bliss",
) -> list[tuple[int, ...]]:
    """Return unique site-core index tuples in deterministic sorted order."""
    reps, _, _ = _analysis_site_with_orbits(
        sys, active=active, max_ncore=max_ncore, reduce_method=reduce_method
    )
    return reps


def _sites_to_bool_matrix(
    chosen: list[tuple[int, ...]], natoms: int
) -> np.ndarray:
    if not chosen:
        return np.zeros((0, natoms), dtype=bool)
    result = np.zeros((len(chosen), natoms), dtype=bool)
    rows: list[int] = []
    cols: list[int] = []
    for row, site in enumerate(chosen):
        rows.extend([row] * len(site))
        cols.extend(site)
    result[rows, cols] = True
    return result


def analysis_site(
    sys: System,
    active: np.ndarray | None = None,
    max_ncore: int = 3,
    *,
    reduce_method: Literal["wl", "bliss"] = "bliss",
) -> np.ndarray:
    """A helper function for analysis of `graphatoms.system.System`."""
    chosen = _analysis_site_indices(
        sys,
        active=active,
        max_ncore=max_ncore,
        reduce_method=reduce_method,
    )
    return _sites_to_bool_matrix(chosen, len(sys))
