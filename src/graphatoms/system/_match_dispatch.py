"""Subgraph and ITLEE matching dispatch helpers for :class:`SysGraph`."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import sparse as sp

from graphatoms.geometry.neighbors import k_hop_neighbors
from graphatoms.system.bonds import (
    BondGraph,
    count_match_sites,
    deduplicate_match_sites,
    match_rows_to_sparse,
)
from graphatoms.system.itlee_match import match_itlee
from graphatoms.system.subiso import Backend, subgraph_isomorphisms

if TYPE_CHECKING:
    from graphatoms.system.graph import SysGraph


def _pattern_diameter_bound(pattern: BondGraph) -> int:
    """Return the exact hop diameter of a connected pattern (or ``n - 1``)."""
    n = pattern.natoms
    if n <= 1:
        return 0
    if pattern.nbonds == 0:
        return max(1, n - 1)
    indptr, indices = pattern._neighbor_csr()
    visited, hops0 = k_hop_neighbors([0], n, indptr, indices)
    if len(visited) < n:
        return n - 1
    diam = int(hops0.max())
    for u in range(1, n):
        _, hops_u = k_hop_neighbors([u], n, indptr, indices)
        ecc = int(hops_u.max())
        if ecc > diam:
            diam = ecc
    return max(1, diam)


def _restrict_target_sysgraph(
    target: SysGraph,
    indices: np.ndarray,
    *,
    sysgraph_cls: type[SysGraph],
) -> SysGraph:
    """Return the induced sub-SysGraph on ``indices`` for local matching."""
    idxs = np.asarray(indices, dtype=int)
    n_sel = len(idxs)
    sub_map = np.full(target.natoms, -1, dtype=np.int32)
    sub_map[idxs] = np.arange(n_sel, dtype=np.int32)
    sub_pair: np.ndarray | None = None
    if target.pair is not None and target.P.size:
        if n_sel * 4 < target.natoms:
            indptr, csr_idx = target._neighbor_csr()
            starts = indptr[idxs]
            ends = indptr[idxs + 1]
            deg = ends - starts
            if int(deg.sum()):
                local_u = np.repeat(np.arange(n_sel, dtype=np.int32), deg)
                global_u = idxs[local_u]
                global_v = np.concatenate(
                    [
                        csr_idx[int(s) : int(e)]
                        for s, e in zip(
                            starts.tolist(), ends.tolist(), strict=True
                        )
                        if e > s
                    ]
                )
                local_v = sub_map[global_v]
                keep = (global_v > global_u) & (local_v >= 0)
                if np.any(keep):
                    sub_pair = np.column_stack(
                        [local_u[keep], local_v[keep]]
                    ).astype(np.int32)
        else:
            pair = target.P
            u = sub_map[pair[:, 0]]
            v = sub_map[pair[:, 1]]
            keep = (u >= 0) & (v >= 0)
            if np.any(keep):
                sub_pair = np.column_stack([u[keep], v[keep]]).astype(np.int32)
    dct: dict[str, Any] = {
        "numbers": np.asarray(target.numbers, dtype=np.int32)[idxs],
        "positions": np.asarray(target.positions, dtype=np.float64)[idxs],
    }
    if sub_pair is not None and len(sub_pair):
        dct["pair"] = sub_pair
    if target.cell is not None and target.pbc is not None:
        dct["cell"] = target.cell
        dct["pbc"] = target.pbc
    return sysgraph_cls._build_validated(dct)


def _dedup_metric_sites(
    metrics: list[tuple[np.ndarray, float]],
) -> list[tuple[np.ndarray, float]]:
    """Keep the lowest-RMSD entry per distinct unordered target-atom set."""
    best: dict[tuple[int, ...], tuple[np.ndarray, float]] = {}
    for mapping, rmsd in metrics:
        key = tuple(sorted(np.asarray(mapping, dtype=int).tolist()))
        prev = best.get(key)
        if prev is None or rmsd < prev[1]:
            best[key] = (mapping, rmsd)
    return list(best.values())


def _format_match_result(
    rows: np.ndarray,
    *,
    natoms: int,
    n_pattern: int,
    only_count: bool,
    unique_sites: bool,
    return_match_target: bool | Literal["sparse"],
) -> int | np.ndarray | sp.csr_array | None:
    """Format compact match rows into count, compact, sparse, or dense view."""
    if len(rows) == 0:
        return None
    if only_count:
        return count_match_sites(rows)
    if unique_sites:
        rows = deduplicate_match_sites(rows)
    if return_match_target is False:
        return rows
    if return_match_target == "sparse":
        return match_rows_to_sparse(rows, natoms)
    warnings.warn(
        "return_match_target=True returns a dense (N_match, N_system) array "
        "that uses O(N_match * N_system) memory; pass "
        "return_match_target=False for compact rows or "
        "return_match_target='sparse' for a zero-padding CSR view.",
        DeprecationWarning,
        stacklevel=3,
    )
    out = -np.ones((len(rows), natoms), dtype=int)
    out[np.arange(len(rows))[:, None], rows] = np.arange(n_pattern, dtype=int)
    return out


def _validate_match_args(
    target: SysGraph,
    pattern: SysGraph,
    *,
    use_itlee: bool,
    tolerance: float | None,
    other_tolerance: float | None,
    return_metrics: bool,
    return_match_target: bool | Literal["sparse"],
) -> None:
    if return_match_target not in (False, True, "sparse"):
        raise ValueError(
            "return_match_target must be False, True, or 'sparse'; "
            f"got {return_match_target!r}."
        )
    if use_itlee:
        if target.check_induced_graph():
            raise ValueError(
                "The target must be a full system (its bonds must match "
                "its stored coordination)."
            )
        if pattern.coordination is None:
            raise ValueError(
                "The pattern must be a cut-out with stored coordination "
                "(e.g. from Cluster.select)."
            )
    else:
        ignored = [
            name
            for name, given in (
                ("tolerance", tolerance is not None),
                ("other_tolerance", other_tolerance is not None),
                ("return_metrics", return_metrics),
            )
            if given
        ]
        if ignored:
            raise ValueError(
                f"{', '.join(ignored)} only apply to geometric matching; "
                "pass use_itlee=True to use them."
            )
        if target.check_induced_graph():
            raise ValueError(
                "Only non-CN instance of BondGraph can call this method."
            )
        if pattern.coordination is None:
            raise ValueError("Only has-CN instance can be set as pattern.")


def _dispatch_get_match_mode(
    target: SysGraph,
    pattern: SysGraph,
    *,
    sysgraph_cls: type[SysGraph],
    algorithm: Literal["lad", "vf2", "auto"] = "lad",
    return_match_target: bool | Literal["sparse"] = False,
    only_number_color: bool = False,
    only_count: bool = False,
    use_itlee: bool = False,
    tolerance: float | None = None,
    other_tolerance: float | None = None,
    verify_exact: bool = True,
    relax_coordination: bool = True,
    allow_reflection: bool = False,
    return_metrics: bool = False,
    max_branches: int = 200_000,
    backend: Backend = "igraph",
    induced: bool = True,
    target_subset: ArrayLike | None = None,
    candidate_targets: ArrayLike | None = None,
    changed_atoms: ArrayLike | None = None,
    must_intersect: ArrayLike | None = None,
    nbr_hops: int = 2,
    unique_sites: bool = False,
) -> int | np.ndarray | sp.csr_array | list[tuple[np.ndarray, float]] | None:
    """Execute full or subset topological / ITLEE subgraph matching."""
    if target_subset is not None and candidate_targets is not None:
        raise ValueError(
            "Specify at most one of `target_subset` and `candidate_targets`."
        )
    explicit_subset = (
        candidate_targets if candidate_targets is not None else target_subset
    )
    if explicit_subset is not None and changed_atoms is not None:
        raise ValueError(
            "Specify at most one of `target_subset`/`candidate_targets` "
            "and `changed_atoms`."
        )
    must_mask: np.ndarray | None = None
    must_idxs: np.ndarray | None = None
    if must_intersect is not None:
        must_idxs = target.get_index(must_intersect, target.natoms)
        must_mask = np.zeros(target.natoms, dtype=bool)
        must_mask[must_idxs] = True

    subset_idxs: np.ndarray | None = None
    if changed_atoms is not None:
        if int(nbr_hops) < 0:
            raise ValueError(f"nbr_hops must be >= 0, got {nbr_hops}.")
        chg = target.get_index(changed_atoms, target.natoms)
        if chg.size == 0 or int(nbr_hops) == 0:
            subset_idxs = chg
        else:
            indptr, csr_idx = target._neighbor_csr()
            subset_idxs, _ = k_hop_neighbors(
                chg, int(nbr_hops), indptr, csr_idx
            )
    elif explicit_subset is not None:
        subset_idxs = target.get_index(explicit_subset, target.natoms)
    elif must_idxs is not None:
        if must_idxs.size == 0:
            subset_idxs = must_idxs
        elif pattern.is_connected:
            diam = _pattern_diameter_bound(pattern)
            indptr, csr_idx = target._neighbor_csr()
            subset_idxs, _ = k_hop_neighbors(must_idxs, diam, indptr, csr_idx)
        elif (
            use_itlee
            and tolerance is not None
            and float(tolerance) > 0.0
            and getattr(pattern, "positions", None) is not None
            and getattr(target, "positions", None) is not None
            and pattern.natoms >= 2
        ):
            # Disconnected co-adsorbate pattern under ITLEE: use PBC-aware
            # spatial radius around must_intersect instead of scanning the
            # full surface. Pure topological matching (use_itlee=False) keeps
            # the full target scope so distant components are not clipped.
            from graphatoms.geometry.neighbors import (
                MICKDTree,
                displacements_mic,
            )

            p_pos = np.asarray(pattern.positions, dtype=float)
            if pattern.is_periodic:
                p_pos = p_pos[0] + displacements_mic(
                    p_pos - p_pos[0], pattern.ase_cell.array, pattern.ase_pbc
                )
            p_span = float(
                np.max(
                    np.linalg.norm(
                        p_pos[:, None, :] - p_pos[None, :, :], axis=-1
                    )
                )
            )
            tol_pad = (
                float(tolerance)
                if (tolerance is not None and float(tolerance) > 0.0)
                else 0.0
            )
            sp_cut = p_span + tol_pad + 2.5
            is_per_t = bool(target.is_periodic)
            t_pos = np.asarray(target.positions, dtype=float)
            t_tree = MICKDTree(
                t_pos,
                cell=target.ase_cell.array if is_per_t else None,
                pbc=target.ase_pbc if is_per_t else False,
                cutoff=sp_cut,
            )
            _, hit_j, _ = t_tree.query_points(t_pos[must_idxs], cutoff=sp_cut)
            subset_idxs = np.unique(np.concatenate([must_idxs, hit_j]))

    if subset_idxs is not None:
        _validate_match_args(
            target,
            pattern,
            use_itlee=use_itlee,
            tolerance=tolerance,
            other_tolerance=other_tolerance,
            return_metrics=return_metrics,
            return_match_target=return_match_target,
        )
        if subset_idxs.size == 0 or subset_idxs.size < pattern.natoms:
            return None
        target_sub = _restrict_target_sysgraph(
            target, subset_idxs, sysgraph_cls=sysgraph_cls
        )
        row_dtype = np.int32 if target.natoms < (1 << 31) else np.int64
        idxs = np.asarray(subset_idxs, dtype=row_dtype)
        if use_itlee:
            sub_colors = target.node_colors[idxs]
            # When must_intersect + unique_sites are combined with a positive
            # tolerance, keep RMSD metrics through filtering so site
            # deduplication still selects the lowest-RMSD mapping per site.
            need_rmsd_dedup = (
                must_mask is not None
                and unique_sites
                and not return_metrics
                and not only_count
                and tolerance is not None
                and float(tolerance) > 0
            )
            res = match_itlee(
                pattern=pattern,
                pattern4match=target_sub,
                algorithm=algorithm,
                return_match_target=False,
                only_number_color=only_number_color,
                only_count=False if must_mask is not None else only_count,
                tolerance=tolerance,
                other_tolerance=other_tolerance,
                verify_exact=verify_exact,
                relax_coordination=relax_coordination,
                allow_reflection=allow_reflection,
                return_metrics=return_metrics or need_rmsd_dedup,
                max_branches=max_branches,
                backend=backend,
                induced=induced,
                target_colors=sub_colors,
                unique_sites=False if must_mask is not None else unique_sites,
            )
            if res is None or isinstance(res, int):
                return res
            if return_metrics or need_rmsd_dedup:
                assert isinstance(res, list)  # noqa: S101
                mapped_metrics = [
                    (idxs[np.asarray(mapping, dtype=int)], rmsd)
                    for mapping, rmsd in res
                ]
                if must_mask is not None:
                    mapped_metrics = [
                        (m, r)
                        for m, r in mapped_metrics
                        if bool(np.any(must_mask[m]))
                    ]
                    if not mapped_metrics:
                        return None
                    if unique_sites:
                        mapped_metrics = _dedup_metric_sites(mapped_metrics)
                if return_metrics:
                    return mapped_metrics
                rows_dedup = np.asarray(
                    [m for m, _ in mapped_metrics], dtype=int
                ).reshape(-1, pattern.natoms)
                return _format_match_result(
                    rows_dedup,
                    natoms=target.natoms,
                    n_pattern=pattern.natoms,
                    only_count=only_count,
                    unique_sites=False,
                    return_match_target=return_match_target,
                )
            rows_global = idxs[np.asarray(res, dtype=int)]
            if must_mask is not None:
                rows_global = rows_global[
                    np.any(must_mask[rows_global], axis=1)
                ]
            return _format_match_result(
                rows_global,
                natoms=target.natoms,
                n_pattern=pattern.natoms,
                only_count=only_count,
                unique_sites=unique_sites if must_mask is not None else False,
                return_match_target=return_match_target,
            )

        target_colors = (
            target.numbers[idxs]
            if only_number_color
            else target.node_colors[idxs]
        )
        pattern_colors = (
            pattern.numbers if only_number_color else pattern.node_colors
        )
        algo = (
            "vf2" if (backend != "igraph" and algorithm == "lad") else algorithm
        )
        kw: dict[str, Any] = {}
        if backend == "igraph":
            kw = {
                "target_graph": target_sub.get_igraph(),
                "pattern_graph": pattern.get_igraph(),
            }
        must_local_arr: np.ndarray | None = None
        if must_mask is not None:
            must_local_arr = np.flatnonzero(must_mask[idxs])
            if must_local_arr.size == 0:
                return None
        rows = subgraph_isomorphisms(
            target_sub.P,
            target_colors,
            pattern.P,
            pattern_colors,
            backend=backend,
            algorithm=algo,
            induced=induced,
            must_intersect=must_local_arr,
            **kw,
        )
        if len(rows) == 0:
            return None
        rows_global = idxs[rows]
        return _format_match_result(
            rows_global,
            natoms=target.natoms,
            n_pattern=pattern.natoms,
            only_count=only_count,
            unique_sites=unique_sites,
            return_match_target=return_match_target,
        )

    # Full-graph path
    if use_itlee:
        _validate_match_args(
            target,
            pattern,
            use_itlee=True,
            tolerance=tolerance,
            other_tolerance=other_tolerance,
            return_metrics=return_metrics,
            return_match_target=return_match_target,
        )
        need_rmsd_dedup_full = (
            must_mask is not None
            and unique_sites
            and not return_metrics
            and not only_count
            and tolerance is not None
            and float(tolerance) > 0
        )
        res_full = match_itlee(
            pattern=pattern,
            pattern4match=target,
            algorithm=algorithm,
            return_match_target=False
            if must_mask is not None
            else return_match_target,
            only_number_color=only_number_color,
            only_count=False if must_mask is not None else only_count,
            tolerance=tolerance,
            other_tolerance=other_tolerance,
            verify_exact=verify_exact,
            relax_coordination=relax_coordination,
            allow_reflection=allow_reflection,
            return_metrics=return_metrics or need_rmsd_dedup_full,
            max_branches=max_branches,
            backend=backend,
            induced=induced,
            unique_sites=False if must_mask is not None else unique_sites,
        )
        if must_mask is None or res_full is None or isinstance(res_full, int):
            return res_full
        if return_metrics or need_rmsd_dedup_full:
            assert isinstance(res_full, list)  # noqa: S101
            filtered = [
                (m, r)
                for m, r in res_full
                if bool(np.any(must_mask[np.asarray(m, dtype=int)]))
            ]
            if not filtered:
                return None
            if unique_sites:
                filtered = _dedup_metric_sites(filtered)
            if return_metrics:
                return filtered
            rows_dedup_full = np.asarray(
                [m for m, _ in filtered], dtype=int
            ).reshape(-1, pattern.natoms)
            return _format_match_result(
                rows_dedup_full,
                natoms=target.natoms,
                n_pattern=pattern.natoms,
                only_count=only_count,
                unique_sites=False,
                return_match_target=return_match_target,
            )
        rows_f = np.asarray(res_full)
        rows_f = rows_f[np.any(must_mask[rows_f], axis=1)]
        return _format_match_result(
            rows_f,
            natoms=target.natoms,
            n_pattern=pattern.natoms,
            only_count=only_count,
            unique_sites=unique_sites,
            return_match_target=return_match_target,
        )

    ignored = [
        name
        for name, given in (
            ("tolerance", tolerance is not None),
            ("other_tolerance", other_tolerance is not None),
            ("return_metrics", return_metrics),
        )
        if given
    ]
    if ignored:
        raise ValueError(
            f"{', '.join(ignored)} only apply to geometric matching; "
            "pass use_itlee=True to use them."
        )
    res_bg = BondGraph.get_match_mode(
        target,
        pattern=pattern,
        algorithm=algorithm,
        return_match_target=False
        if must_mask is not None
        else return_match_target,
        only_number_color=only_number_color,
        only_count=False if must_mask is not None else only_count,
        backend=backend,
        induced=induced,
        unique_sites=False if must_mask is not None else unique_sites,
    )
    if must_mask is None or res_bg is None or isinstance(res_bg, int):
        return res_bg
    rows_b = np.asarray(res_bg)
    rows_b = rows_b[np.any(must_mask[rows_b], axis=1)]
    return _format_match_result(
        rows_b,
        natoms=target.natoms,
        n_pattern=pattern.natoms,
        only_count=only_count,
        unique_sites=unique_sites,
        return_match_target=return_match_target,
    )
