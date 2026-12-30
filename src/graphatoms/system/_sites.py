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


def _filter_buried_cavity_cycles(
    cycles: list[tuple[int, ...]],
    centroids: np.ndarray,
    normals: np.ndarray,
    all_positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
    *,
    probe_reach: float = 4.5,
    chunk_size: int = 2048,
) -> list[tuple[int, ...]]:
    """Drop cycles enclosed on both sides within ``probe_reach``."""
    m = len(cycles)
    if m == 0 or len(all_positions) < 12:
        return cycles
    from graphatoms.geometry.neighbors import MICKDTree

    is_per = cell is not None and pbc is not None and bool(np.any(pbc))
    tree = MICKDTree(
        all_positions,
        cell=cell if is_per else None,
        pbc=pbc if is_per else False,
        cutoff=float(probe_reach),
    )
    max_k = max(len(c) for c in cycles)
    kept: list[tuple[int, ...]] = []
    for start in range(0, m, chunk_size):
        stop = min(start + chunk_size, m)
        c_chunk = centroids[start:stop]
        n_chunk = normals[start:stop]
        b = stop - start
        cyc_arr = np.full((b, max_k), -1, dtype=np.intp)
        for loc, cyc in enumerate(cycles[start:stop]):
            cyc_arr[loc, : len(cyc)] = cyc

        q_idx, j_orig, dists, disp = tree.query_all_images(
            c_chunk, cutoff=float(probe_reach)
        )
        has_pos = np.zeros(b, dtype=bool)
        has_neg = np.zeros(b, dtype=bool)
        if q_idx.size:
            in_cyc = np.any(cyc_arr[q_idx] == j_orig[:, None], axis=1)
            valid = (~in_cyc) & (dists > 0.5) & (dists <= float(probe_reach))
            if np.any(valid):
                qv = q_idx[valid]
                dv = dists[valid]
                vv = disp[valid] / dv[:, None]
                proj = np.einsum("ij,ij->i", vv, n_chunk[qv])
                pos_hits = proj >= 0.70710678
                neg_hits = proj <= -0.70710678
                if np.any(pos_hits):
                    has_pos[qv[pos_hits]] = True
                if np.any(neg_hits):
                    has_neg[qv[neg_hits]] = True
        buried = has_pos & has_neg
        for loc, cyc in enumerate(cycles[start:stop]):
            if not buried[loc]:
                kept.append(cyc)
    return kept


def _valid_cycle_geometry(
    cyc: tuple[int, ...],
    adj_sets: list[set[int]],
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
    slab_proj: np.ndarray | None,
    slab_span: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate a cycle and return ``(centroid, normal)`` or ``None``."""
    k = len(cyc)
    if k < 3:
        return None
    # Filter vertical cycles spanning opposite faces of a thin 2-layer slab
    # (where all atoms are outer).
    if slab_proj is not None and slab_span > 1.0:
        z_vals = slab_proj[list(cyc)]
        if float(z_vals.max() - z_vals.min()) >= 0.75 * slab_span:
            return None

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
            return None
        order.append(nxt)
        prev, cur = cur, nxt
    if order[0] not in adj_sets[order[-1]]:
        return None

    pts = np.empty((k, 3), dtype=float)
    pts[0] = positions[order[0]]
    if cell is not None and pbc is not None and bool(np.any(pbc)):
        import itertools

        from graphatoms.geometry.neighbors import displacements_mic

        vecs = np.empty((k, 3), dtype=float)
        for idx in range(k):
            u = order[idx]
            v = order[(idx + 1) % k]
            vecs[idx] = positions[v] - positions[u]
        mic_edges = displacements_mic(vecs, cell, pbc)
        # Check winding closure. On small cells (e.g. 2x2 fcc(100) / fcc(111)),
        # one or more cycle edges may sit right on a +-0.5 Wigner-Seitz face
        # where an alternative periodic image has essentially identical length.
        # Only allow switching edges that genuinely sit near a Wigner-Seitz
        # boundary (|len(e + L) - len(e)| <= 0.15 A), never arbitrary non-half-
        # cell edges (which would falsely accept true periodic winding loops).
        closure = mic_edges.sum(axis=0)
        if float(np.linalg.norm(closure)) > 0.25:
            ranges = [(-1, 0, 1) if bool(pbc[a]) else (0,) for a in range(3)]
            nz_shifts = np.asarray(
                [s for s in itertools.product(*ranges) if any(s)],
                dtype=float,
            )
            lat_vecs = nz_shifts @ cell
            edge_alts: list[list[np.ndarray]] = []
            for r in range(k):
                e_r = mic_edges[r]
                len_r = float(np.linalg.norm(e_r))
                cands_r = [e_r]
                if lat_vecs.size:
                    shifted = e_r[None, :] + lat_vecs
                    s_lens = np.linalg.norm(shifted, axis=1)
                    tied = np.flatnonzero(np.abs(s_lens - len_r) <= 0.15)
                    for t_idx in tied.tolist():
                        cands_r.append(shifted[t_idx])
                edge_alts.append(cands_r)
            total_combos = 1
            for lst in edge_alts:
                total_combos *= len(lst)
            closed = False
            # Bound the image search (<= 256 combinations covers cycles of up
            # to 4 edges with <= 4 tied images each); larger ambiguous
            # cycles are rejected rather than enumerated.
            if 1 < total_combos <= 256:
                best_norm = float("inf")
                best_edges: np.ndarray | None = None
                for combo in itertools.product(*edge_alts):
                    alt = np.asarray(combo, dtype=float)
                    c_norm = float(np.linalg.norm(alt.sum(axis=0)))
                    if c_norm <= 0.25 and c_norm < best_norm:
                        best_norm = c_norm
                        best_edges = alt
                if best_edges is not None:
                    mic_edges = best_edges
                    closed = True
            if not closed:
                return None
        for idx in range(k - 1):
            pts[idx + 1] = pts[idx] + mic_edges[idx]
    else:
        for idx in range(1, k):
            pts[idx] = positions[order[idx]]

    # Reject collinear / zero-area degenerate cycles and extract normal.
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, s, vt = np.linalg.svd(centered, full_matrices=True)
    if not (s.size >= 2 and float(s[1]) >= 0.25):
        return None
    normal = vt[2]
    n_norm = float(np.linalg.norm(normal))
    if n_norm < 1e-8:
        return None
    return centroid, normal / n_norm


def _is_valid_geometric_cycle(
    cyc: tuple[int, ...],
    adj_sets: list[set[int]],
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
    slab_proj: np.ndarray | None,
    slab_span: float,
    *,
    mask_buried_cavity: bool = False,
) -> bool:
    """Reject winding, collinear, buried-cavity, and slab-spanning cycles."""
    if len(cyc) < 3:
        return True
    geom = _valid_cycle_geometry(
        cyc, adj_sets, positions, cell, pbc, slab_proj, slab_span
    )
    if geom is None:
        return False
    if not mask_buried_cavity:
        return True
    centroid, normal = geom
    kept = _filter_buried_cavity_cycles(
        [cyc],
        centroid.reshape(1, 3),
        normal.reshape(1, 3),
        positions,
        cell,
        pbc,
    )
    return bool(kept)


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
            valid_cycles: list[tuple[int, ...]] = []
            centroids_list: list[np.ndarray] = []
            normals_list: list[np.ndarray] = []
            for cyc in raw_cycles:
                geom = _valid_cycle_geometry(
                    cyc,
                    adj_sets,
                    pos,
                    cell,
                    pbc,
                    slab_proj,
                    slab_span,
                )
                if geom is not None:
                    valid_cycles.append(cyc)
                    centroids_list.append(geom[0])
                    normals_list.append(geom[1])
            if valid_cycles:
                if require_outer and n >= 12:
                    valid_cycles = _filter_buried_cavity_cycles(
                        valid_cycles,
                        np.vstack(centroids_list),
                        np.vstack(normals_list),
                        pos,
                        cell,
                        pbc,
                    )
                sites.extend(valid_cycles)
    return sites


def _site_bliss_colors(
    sys: System,
    *,
    respect_tags: bool = False,
    active: np.ndarray | None = None,
) -> list[int]:
    """Return dense BLISS vertex colors for site orbit/canonical ordering."""
    cn = sys.CN_MATRIX
    base_colors = _CN_STRIDE * cn + np.asarray(sys.numbers, dtype=np.int64)
    if respect_tags:
        tag_bits = np.zeros(len(sys), dtype=np.int64)
        for bit, field in enumerate(
            ("is_adsorbate", "is_outer", "is_core", "is_fix")
        ):
            arr = getattr(sys, field, None)
            if arr is not None:
                tag_bits |= np.asarray(arr, dtype=np.int64) << bit
        base_colors = (tag_bits << 32) | base_colors
    if active is not None:
        active_bits = np.asarray(active, dtype=np.int64)
        base_colors = (active_bits << 40) | base_colors
    _, dense_colors = np.unique(base_colors, return_inverse=True)
    return dense_colors.astype(int).tolist()


def _orbit_groups_bliss(
    sys: System,
    unique_sites: list[tuple[int, ...]],
    *,
    respect_tags: bool = False,
    active: np.ndarray | None = None,
) -> list[list[int]]:
    """Group candidate tuples into orbits of the coloured automorphism group."""
    n = len(unique_sites)
    if n == 0:
        return []
    g = sys._igraph_ref()
    color_list = _site_bliss_colors(
        sys, respect_tags=respect_tags, active=active
    )
    gens = g.automorphism_group(color=color_list)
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
    respect_tags: bool = False,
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
        if respect_tags:
            # Opt-in: fold per-atom tags into the WL initial colours so tagged
            # atoms never share a hash with untagged ones. The default path
            # keeps ``sys.hashes`` (v4.2.1 byte-compatible ordering).
            from graphatoms.system._local_bonds import _wl_hashes_and_ranks

            cn = sys.CN_MATRIX
            init_colors = _CN_STRIDE * cn + np.asarray(
                sys.numbers, dtype=np.int64
            )
            tag_bits = np.zeros(len(sys), dtype=np.int64)
            for bit, field in enumerate(
                ("is_adsorbate", "is_outer", "is_core", "is_fix")
            ):
                arr = getattr(sys, field, None)
                if arr is not None:
                    tag_bits |= np.asarray(arr, dtype=np.int64) << bit
            init_colors = (tag_bits << 32) | init_colors
            _, _, wl_ids = _wl_hashes_and_ranks(init_colors, sys.P, depth=3)
            atom_hashes = [f"{int(x):014x}" for x in wl_ids.tolist()]
        else:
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
        orbits = _orbit_groups_bliss(
            sys,
            unique_sites,
            respect_tags=respect_tags,
            active=active_arr if active is not None else None,
        )
        orb_entries = [
            (unique_sites[min(orb)], [unique_sites[i] for i in sorted(orb)])
            for orb in orbits
        ]
        # Orbit ordering is part of the public output; keep the historical
        # marked-core canonical ordering for byte-compatible results.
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
    respect_tags: bool = False,
) -> list[tuple[int, ...]]:
    """Return unique site-core index tuples in deterministic sorted order."""
    reps, _, _ = _analysis_site_with_orbits(
        sys,
        active=active,
        max_ncore=max_ncore,
        reduce_method=reduce_method,
        respect_tags=respect_tags,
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
    respect_tags: bool = False,
) -> np.ndarray:
    """A helper function for analysis of `graphatoms.system.System`."""
    chosen = _analysis_site_indices(
        sys,
        active=active,
        max_ncore=max_ncore,
        reduce_method=reduce_method,
        respect_tags=respect_tags,
    )
    return _sites_to_bool_matrix(chosen, len(sys))
