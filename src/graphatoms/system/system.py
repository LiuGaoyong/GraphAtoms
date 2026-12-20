from collections import deque
from typing import Literal, Self, overload

import numpy as np
from pydantic import model_validator

from graphatoms.system.bonds import _hash_text
from graphatoms.system.graph import SysGraph
from graphatoms.system.local_key import _CN_STRIDE, marked_core_key


class System(SysGraph):
    """A full system: a ``SysGraph`` without stored coordination."""

    @model_validator(mode="after")
    def __some_keys_should_be_none(self) -> Self:
        msg = "The `{:s}` should be None for " + f"{self.__class__.__name__}."
        if self.coordination is not None:
            raise ValueError(msg.format("coordination"))
        return self

    @overload
    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: Literal[True],
    ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]: ...

    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: bool = False,
    ) -> (
        np.ndarray | tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]
    ):
        """Get the site core for the adsorption process.

        Args:
            max_ncore: Maximum number of atoms in a site core (0..6).
            exclude_adsorbate_atoms: Clear adsorbate atoms from returned masks.
            active: Optional boolean mask restricting candidate atoms
                (intersected with ``self.is_outer``). Defaults to
                ``self.is_outer``.
            reduce_method: ``"wl"`` (default) or ``"bliss"``.
            return_orbits: If True, return
                ``(unique_masks, orbit_counts, orbit_groups)``.
        """
        mask_arg = self.is_outer if active is None else active
        if not return_orbits:
            result = analysis_site(
                self,
                active=mask_arg,
                max_ncore=max_ncore,
                reduce_method=reduce_method,
            )
            if exclude_adsorbate_atoms and self.is_adsorbate is not None:
                not_adsorbate = np.logical_not(self.is_adsorbate)
                result = np.logical_and(result, not_adsorbate)
            return result
        reps, counts, groups = _analysis_site_with_orbits(
            self,
            active=mask_arg,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
        )
        result = _sites_to_bool_matrix(reps, len(self))
        if exclude_adsorbate_atoms and self.is_adsorbate is not None:
            not_adsorbate = np.logical_not(self.is_adsorbate)
            result = np.logical_and(result, not_adsorbate)
        return result, counts, groups

    @overload
    def get_site_core_idx(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def get_site_core_idx(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: Literal[True],
    ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]: ...

    def get_site_core_idx(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: bool = False,
    ) -> (
        np.ndarray | tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]
    ):
        """Return site cores as a compact padded ``int32 (S, W)`` array.

        Rows list sorted atom indices for each unique site core; shorter
        sites are padded with ``-1`` (width ``W = max(1, max_ncore)``).
        Unlike :meth:`get_site_core`, this never allocates a dense
        ``(S, N)`` boolean matrix, keeping memory O(S) for large systems.
        """
        mask_arg = self.is_outer if active is None else active
        sites, counts, groups = _analysis_site_with_orbits(
            self,
            active=mask_arg,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
        )
        width = max(1, int(max_ncore))
        if exclude_adsorbate_atoms and self.is_adsorbate is not None:
            is_ads = np.asarray(self.is_adsorbate, dtype=bool)
            sites = [tuple(a for a in site if not is_ads[a]) for site in sites]
        if not sites:
            out = np.empty((0, width), dtype=np.int32)
        else:
            out = np.full((len(sites), width), -1, dtype=np.int32)
            for row, site in enumerate(sites):
                if site:
                    out[row, : len(site)] = site
        if return_orbits:
            return out, counts, groups
        return out

    @overload
    def get_site_cores(
        self,
        max_ncore: int = 3,
        *,
        surface_only: bool = True,
        active: np.ndarray | None = None,
        exclude_adsorbate_atoms: bool = False,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: Literal[False] = False,
    ) -> dict[int, np.ndarray]: ...

    @overload
    def get_site_cores(
        self,
        max_ncore: int = 3,
        *,
        surface_only: bool = True,
        active: np.ndarray | None = None,
        exclude_adsorbate_atoms: bool = False,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: Literal[True],
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, list[list[tuple[int, ...]]]],
    ]: ...

    def get_site_cores(
        self,
        max_ncore: int = 3,
        *,
        surface_only: bool = True,
        active: np.ndarray | None = None,
        exclude_adsorbate_atoms: bool = False,
        reduce_method: Literal["wl", "bliss"] = "wl",
        return_orbits: bool = False,
    ) -> (
        dict[int, np.ndarray]
        | tuple[
            dict[int, np.ndarray],
            dict[int, np.ndarray],
            dict[int, list[list[tuple[int, ...]]]],
        ]
    ):
        """Return unique site cores grouped by size ``k`` as ``int32 (S_k, k)``.

        Never allocates a dense ``(S, N)`` boolean matrix.

        Args:
            max_ncore: Maximum number of core atoms (1..6).
            surface_only: If True (default), restrict candidates to
                ``self.is_outer`` (intersected with ``active`` if given).
                If False, allow all atoms (or all ``active`` atoms).
            active: Optional boolean mask over atoms.
            exclude_adsorbate_atoms: Drop adsorbate atoms from candidate mask.
            reduce_method: ``"wl"`` (default) or ``"bliss"``.
            return_orbits: If True, also return per-size ``orbit_counts`` and
                ``orbit_groups`` dictionaries.
        """
        if surface_only:
            base_mask = self.is_outer if active is None else active
        else:
            if active is None:
                base_mask = np.ones(len(self), dtype=bool)
            else:
                base_mask = np.asarray(active, dtype=bool)
        if exclude_adsorbate_atoms and self.is_adsorbate is not None:
            is_ads = np.asarray(self.is_adsorbate, dtype=bool)
            if base_mask is not None:
                base_mask = np.asarray(base_mask, dtype=bool) & (~is_ads)
        sites, counts, groups = _analysis_site_with_orbits(
            self,
            active=base_mask,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
            require_outer=surface_only,
        )
        grouped_sites: dict[int, list[tuple[int, ...]]] = {
            k: [] for k in range(1, int(max_ncore) + 1)
        }
        grouped_counts: dict[int, list[int]] = {
            k: [] for k in range(1, int(max_ncore) + 1)
        }
        grouped_groups: dict[int, list[list[tuple[int, ...]]]] = {
            k: [] for k in range(1, int(max_ncore) + 1)
        }
        for site, cnt, grp in zip(sites, counts.tolist(), groups, strict=True):
            k = len(site)
            if k in grouped_sites:
                grouped_sites[k].append(site)
                grouped_counts[k].append(cnt)
                grouped_groups[k].append(grp)
        cores_dict = {
            k: (
                np.asarray(v, dtype=np.int32).reshape(-1, k)
                if v
                else np.empty((0, k), dtype=np.int32)
            )
            for k, v in grouped_sites.items()
        }
        if not return_orbits:
            return cores_dict
        counts_dict = {
            k: np.asarray(v, dtype=np.int64) for k, v in grouped_counts.items()
        }
        return cores_dict, counts_dict, grouped_groups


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


def _collect_site_tuples(
    sys: System,
    active: np.ndarray,
    max_ncore: int,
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

        cycles = _chordless_cycle_tuples(
            sys.get_igraph(),
            max_ncore=max_ncore,  # type: ignore[arg-type]
            batch=is_active,
            batch_nbr_order=0,
        )
        sites.extend(cycles)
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
    gens = g.automorphism_group(color=base_colors.tolist())
    if not gens:
        return [[i] for i in range(n)]

    gens_arr = [np.asarray(p, dtype=np.int64) for p in gens]
    tuple_to_id: dict[tuple[int, ...], int] = {
        site: i for i, site in enumerate(unique_sites)
    }
    tuples: list[tuple[int, ...]] = list(unique_sites)
    is_candidate = [True] * n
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
                is_candidate.append(False)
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
    reduce_method: Literal["wl", "bliss"] = "wl",
    require_outer: bool = True,
) -> tuple[list[tuple[int, ...]], np.ndarray, list[list[tuple[int, ...]]]]:
    """Return ``(representatives, orbit_counts, orbit_groups)``."""
    active_arr = _validate_site_args(
        sys, active, max_ncore, require_outer=require_outer
    )
    sites = _collect_site_tuples(sys, active_arr, max_ncore)
    if not sites:
        return [], np.empty(0, dtype=np.int64), []

    if reduce_method == "wl":
        atom_hashes = sys.hashes
        # Sort atom hashes inside each site so heteronuclear equivalent sites
        # (e.g. (Pt_0, Cu_1) vs (Cu_2, Pt_3)) never split by index order.
        grouped: dict[str, list[tuple[int, ...]]] = {}
        for site in sites:
            h = _hash_text("-".join(sorted(atom_hashes[i] for i in site)))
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
    reduce_method: Literal["wl", "bliss"] = "wl",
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
        # Keep the old `np.asarray([])` result for "no active atom".
        return np.asarray([])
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
    reduce_method: Literal["wl", "bliss"] = "wl",
) -> np.ndarray:
    """A helper function for analysis of `graphatoms.system.System`."""
    chosen = _analysis_site_indices(
        sys,
        active=active,
        max_ncore=max_ncore,
        reduce_method=reduce_method,
    )
    return _sites_to_bool_matrix(chosen, len(sys))
