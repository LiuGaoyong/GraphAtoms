"""PBC-aware local Solvent Accessible Surface Area (SASA) utilities.

Computes exact atomic SASA inside a periodic minimum-image shell around focus
atoms using RDKit's C++ ``RWMol`` + ``rdFreeSASA`` with element van der Waals
radii (zero XYZ string formatting), eliminating O(N^2) work, periodic-boundary
artefacts, and catastrophic cancellation on large slabs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms

    from graphatoms.geometry.neighbors import MICKDTree, SpatialNeighborIndex
    from graphatoms.system.graph import SysGraph

__all__ = [
    "adsorption_contact_area",
    "local_sasa",
]


def _extract_sasa_arrays(
    obj: SysGraph | Atoms,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    numbers = np.asarray(obj.numbers, dtype=np.int64).ravel()
    positions = np.asarray(obj.positions, dtype=float).reshape(-1, 3)
    raw_pbc = getattr(obj, "pbc", None)
    raw_cell = getattr(obj, "cell", None)
    pbc = (
        np.zeros(3, dtype=bool)
        if raw_pbc is None
        else np.asarray(raw_pbc, dtype=bool).reshape(3)
    )
    if raw_cell is None:
        cell = np.zeros((3, 3), dtype=float)
    elif hasattr(raw_cell, "array"):
        cell = np.asarray(raw_cell.array, dtype=float)
    else:
        cell = np.asarray(raw_cell, dtype=float)
    return numbers, positions, cell, pbc


def _unwrap_focus_positions(
    positions: np.ndarray,
    focus_idx: np.ndarray,
    cell: np.ndarray,
    periodic: np.ndarray,
) -> np.ndarray:
    """Place ``focus_idx`` atoms into one contiguous MIC spanning-tree frame.

    Uses Prim's minimum-spanning tree over MIC pairwise distances so extended
    adsorbates spanning more than half a periodic cell vector are unwrapped
    along short intramolecular steps without tearing across the Wigner-Seitz
    boundary.
    """
    f_pos = positions[focus_idx].copy()
    m = len(f_pos)
    if m <= 1 or not np.any(periodic):
        return f_pos
    from graphatoms.geometry.neighbors import displacements_mic

    if m == 2:
        f_pos[1] = f_pos[0] + displacements_mic(
            f_pos[1] - f_pos[0], cell, periodic
        )
        return f_pos

    # Prim's minimum-spanning tree on MIC distances (exact, O(m^2) for small m
    # or greedy nearest-neighbor chain via MIC displacements).
    out = np.empty_like(f_pos)
    out[0] = f_pos[0]
    placed = np.zeros(m, dtype=bool)
    placed[0] = True
    # Track shortest MIC vector from any placed node to each unplaced node.
    vec0 = displacements_mic(f_pos - f_pos[0], cell, periodic)
    best_dist = np.linalg.norm(vec0, axis=1)
    best_parent = np.zeros(m, dtype=np.intp)
    best_vec = vec0
    best_dist[0] = np.inf

    for _ in range(m - 1):
        nxt = int(np.argmin(best_dist))
        p = int(best_parent[nxt])
        out[nxt] = out[p] + best_vec[nxt]
        placed[nxt] = True
        best_dist[nxt] = np.inf
        rem = np.flatnonzero(~placed)
        if rem.size == 0:
            break
        dv = displacements_mic(f_pos[rem] - f_pos[nxt], cell, periodic)
        dn = np.linalg.norm(dv, axis=1)
        better = dn < best_dist[rem]
        if np.any(better):
            upd = rem[better]
            best_dist[upd] = dn[better]
            best_parent[upd] = nxt
            best_vec[upd] = dv[better]
    return out


def _min_occlusion_cutoff(
    focus_radii: np.ndarray,
    all_radii: np.ndarray,
    probe_radius: float,
) -> float:
    """Exact distance above which two vdW+probe spheres cannot overlap."""
    if focus_radii.size == 0 or all_radii.size == 0:
        return 2.0 * float(probe_radius) + 1.0
    return (
        float(np.max(focus_radii))
        + float(np.max(all_radii))
        + 2.0 * float(probe_radius)
        + 0.05
    )


def local_sasa(
    sys: SysGraph | Atoms,
    focus_indices: np.ndarray | Sequence[int],
    *,
    probe_radius: float = 1.4,
    shell_cutoff: float | None = None,
    spatial_index: SpatialNeighborIndex | MICKDTree | None = None,
    radii: Sequence[float] | np.ndarray | None = None,
    n_points: int = 100,
) -> np.ndarray:
    """Compute per-atom SASA (in A^2) for ``focus_indices`` in a MIC shell.

    Includes all periodic images within the physical occlusion shell of any
    focus atom so small periodic cells (e.g. 1x1 or 2x2 slabs) match
    arbitrarily expanded supercells to ``< 1e-6 A^2`` while scaling as O(1)
    in total atom count.

    Args:
        sys: Structure (``SysGraph`` or ``ase.Atoms``).
        focus_indices: Atom indices whose atomic SASA values are returned.
            Duplicate indices are allowed and receive identical SASA values.
        probe_radius: FreeSASA probe radius in Angstrom (default ``1.4``).
        shell_cutoff: Optional radius in Angstrom for surrounding occluding
            atoms. When ``None`` (default) or smaller than the exact physical
            overlap distance ``max(r_focus) + max(r_all) + 2 * probe_radius``,
            the exact physical overlap distance is used so occluding neighbors
            are never silently truncated.
        spatial_index: Optional prebuilt :class:`SpatialNeighborIndex` or
            :class:`MICKDTree` with ``cutoff >= effective_cutoff``.
        radii: Optional per-atom van der Waals radii (length ``len(sys)``).
            Defaults to element van der Waals radii via
            :func:`graphatoms.utils.rdutils.get_sasa_radii`.
        n_points: Number of Shrake-Rupley quadrature points per atom sphere
            (default ``100``).

    Returns:
        1D ``float64`` array of length ``len(focus_indices)`` containing the
        atomic SASA of each requested atom in input order.
    """
    from scipy.spatial import KDTree as SciPyKDTree

    from graphatoms.geometry.neighbors import (
        MICKDTree,
        SpatialNeighborIndex,
        aabb_mic_candidates,
    )
    from graphatoms.utils import rdutils

    if probe_radius < 0.0 or not np.isfinite(probe_radius):
        raise ValueError(
            f"probe_radius must be finite >= 0, got {probe_radius!r}."
        )
    if shell_cutoff is not None and (
        shell_cutoff <= 0.0 or not np.isfinite(shell_cutoff)
    ):
        raise ValueError(
            f"shell_cutoff must be finite > 0, got {shell_cutoff!r}."
        )
    n_pts = int(n_points)
    if n_pts < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points!r}.")

    numbers, positions, cell, pbc = _extract_sasa_arrays(sys)
    n = len(numbers)
    focus_raw = np.asarray(focus_indices, dtype=np.intp).ravel()
    if focus_raw.size == 0:
        return np.empty(0, dtype=float)
    if int(focus_raw.min()) < 0 or int(focus_raw.max()) >= n:
        raise IndexError(
            f"focus_indices out of bounds for structure of size {n}."
        )

    # Deduplicate focus_indices so coincident copies never produce NaN in SASA.
    focus, inv_focus = np.unique(focus_raw, return_inverse=True)

    if radii is None:
        all_radii = np.asarray(rdutils.get_sasa_radii(numbers), dtype=float)
    else:
        all_radii = np.asarray(radii, dtype=float).ravel()
        if len(all_radii) != n:
            raise ValueError(
                f"radii has length {len(all_radii)}, expected {n}."
            )
        if np.any(~np.isfinite(all_radii)) or np.any(all_radii < 0.0):
            raise ValueError("radii must be finite and non-negative.")

    min_cut = _min_occlusion_cutoff(
        all_radii[focus], all_radii, float(probe_radius)
    )
    eff_cutoff = (
        min_cut if shell_cutoff is None else max(float(shell_cutoff), min_cut)
    )

    periodic = pbc & np.any(cell != 0.0, axis=1)
    is_per = bool(np.any(periodic))
    focus_pos = _unwrap_focus_positions(positions, focus, cell, periodic)

    tree: MICKDTree | None = None
    if (
        isinstance(spatial_index, SpatialNeighborIndex)
        and spatial_index.cutoff >= eff_cutoff
    ):
        tree = spatial_index.tree
    elif (
        isinstance(spatial_index, MICKDTree)
        and spatial_index.cutoff >= eff_cutoff
    ):
        tree = spatial_index
    cand_orig: np.ndarray | None = None
    if tree is None:
        if n > 256:
            cand_orig = aabb_mic_candidates(
                positions, focus_pos, cell, periodic, eff_cutoff
            )
            tree = MICKDTree(
                positions[cand_orig],
                cell=cell if is_per else None,
                pbc=periodic if is_per else False,
                cutoff=eff_cutoff,
            )
        else:
            tree = MICKDTree(
                positions,
                cell=cell if is_per else None,
                pbc=periodic if is_per else False,
                cutoff=eff_cutoff,
            )

    i_f, j_tree, dists, disp = tree.query_all_images(
        focus_pos, cutoff=eff_cutoff
    )
    j_orig = cand_orig[j_tree] if cand_orig is not None else j_tree

    # Assemble candidate sphere cloud: focus atoms first, followed by all
    # non-self image hits, then deduplicate coincident spheres in O(M log M)
    # via KDTree.query_pairs (replacing O(M^2) Python loops).
    n_focus = len(focus)
    if i_f.size:
        not_self = ~((j_orig == focus[i_f]) & (dists < 1e-6))
        if np.any(not_self):
            img_pos = focus_pos[i_f[not_self]] + disp[not_self]
            img_orig = j_orig[not_self]
            all_pos = np.vstack([focus_pos, img_pos])
            all_nums = np.concatenate([numbers[focus], numbers[img_orig]])
            all_rads = np.concatenate([all_radii[focus], all_radii[img_orig]])
        else:
            all_pos = focus_pos
            all_nums = numbers[focus]
            all_rads = all_radii[focus]
    else:
        all_pos = focus_pos
        all_nums = numbers[focus]
        all_rads = all_radii[focus]

    n_all = len(all_pos)
    parent = list(range(n_all))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if n_all > 1:
        dup_pairs = SciPyKDTree(all_pos).query_pairs(
            r=1e-5, output_type="ndarray"
        )
        for u, v in dup_pairs.tolist():
            ru, rv = _find(u), _find(v)
            if ru != rv:
                if ru < rv:
                    parent[rv] = ru
                else:
                    parent[ru] = rv

    root_to_dedup: dict[int, int] = {}
    dedup_nums: list[int] = []
    dedup_pos_idx: list[int] = []
    dedup_radii: list[float] = []
    focus_to_dedup = [0] * n_focus
    for k in range(n_all):
        r = _find(k)
        rad_k = float(all_rads[k])
        d_idx = root_to_dedup.get(r)
        if d_idx is None:
            d_idx = len(dedup_nums)
            root_to_dedup[r] = d_idx
            dedup_nums.append(int(all_nums[k]))
            dedup_pos_idx.append(k)
            dedup_radii.append(rad_k)
        elif rad_k > dedup_radii[d_idx]:
            dedup_radii[d_idx] = rad_k
        if k < n_focus:
            focus_to_dedup[k] = d_idx

    nums_arr = np.asarray(dedup_nums, dtype=int)
    pos_arr = all_pos[dedup_pos_idx]
    rdmol = rdutils._get_rdmol_without_bonds(nums_arr, pos_arr)
    sasa_all = rdutils.get_atomic_sasa(
        rdmol,
        probe_radius=float(probe_radius),
        radii=dedup_radii,
        n_points=n_pts,
        copy=False,
    )
    # Coincident focus atoms share the same geometric sphere; attribute zero
    # extra area if strictly inside a larger coincident sphere, otherwise
    # report the deduplicated finite sphere SASA.
    sasa_unique = np.asarray(
        [
            sasa_all[focus_to_dedup[k]]
            if float(all_rads[k]) >= dedup_radii[focus_to_dedup[k]] - 1e-12
            else 0.0
            for k in range(n_focus)
        ],
        dtype=float,
    )
    return sasa_unique[inv_focus]


@overload
def adsorption_contact_area(
    reactant: SysGraph | Atoms,
    product: SysGraph | Atoms,
    gas: SysGraph | Atoms,
    *,
    probe_radius: float = 1.4,
    shell_cutoff: float | None = None,
    adsorbate_indices: np.ndarray | Sequence[int] | None = None,
    radii: Sequence[float] | None = None,
    n_points: int = 100,
    move_tol: float = 1e-3,
    return_breakdown: Literal[False] = False,
) -> float: ...


@overload
def adsorption_contact_area(
    reactant: SysGraph | Atoms,
    product: SysGraph | Atoms,
    gas: SysGraph | Atoms,
    *,
    probe_radius: float = 1.4,
    shell_cutoff: float | None = None,
    adsorbate_indices: np.ndarray | Sequence[int] | None = None,
    radii: Sequence[float] | None = None,
    n_points: int = 100,
    move_tol: float = 1e-3,
    return_breakdown: Literal[True],
) -> tuple[float, dict[str, float]]: ...


def adsorption_contact_area(
    reactant: SysGraph | Atoms,
    product: SysGraph | Atoms,
    gas: SysGraph | Atoms,
    *,
    probe_radius: float = 1.4,
    shell_cutoff: float | None = None,
    adsorbate_indices: np.ndarray | Sequence[int] | None = None,
    radii: Sequence[float] | None = None,
    n_points: int = 100,
    move_tol: float = 1e-3,
    return_breakdown: bool = False,
) -> float | tuple[float, dict[str, float]]:
    """Compute PBC-aware contact area ``0.5 * (SASA(R) + SASA(G) - SASA(P))``.

    Evaluates SASA strictly inside the local MIC shell around the adsorbate
    and its contacting substrate atoms, so far-field substrate atoms cancel
    analytically and the result is invariant to supercell size and runs in
    O(1) time regardless of total atom count.

    Args:
        reactant: Clean (or pre-adsorption) substrate structure.
        product: Adsorbed complex (``reactant`` + ``gas``).
        gas: Isolated gas molecule.
        probe_radius: FreeSASA probe radius in Angstrom (default ``1.4``).
        shell_cutoff: Optional occlusion shell cutoff in Angstrom. Defaults
            to the exact physical overlap distance.
        adsorbate_indices: Optional indices of the newly adsorbed atoms in
            ``product``. Defaults to the trailing ``len(gas)`` atoms.
        radii: Optional per-atom van der Waals radii for ``product`` (length
            ``len(product)``); reactant and gas slices are derived from it.
        n_points: Number of Shrake-Rupley quadrature points per atom sphere
            (default ``100``).
        move_tol: Substrate displacement threshold (A) above which relaxed
            substrate atoms and their shells are included in the active patch
            (default ``1e-3``).
        return_breakdown: If ``True``, return ``(contact_area, breakdown)``
            where ``breakdown`` holds ``sasa_reactant``, ``sasa_gas``,
            ``sasa_product``, and ``contact_area``.

    Returns:
        Contact area in ``A^2`` (or ``(contact_area, breakdown)`` when
        ``return_breakdown=True``).
    """
    from graphatoms.geometry.neighbors import (
        aabb_mic_candidates,
        mic_pairs_within,
    )
    from graphatoms.utils import rdutils

    if probe_radius < 0.0 or not np.isfinite(probe_radius):
        raise ValueError(
            f"probe_radius must be finite >= 0, got {probe_radius!r}."
        )
    if shell_cutoff is not None and (
        shell_cutoff <= 0.0 or not np.isfinite(shell_cutoff)
    ):
        raise ValueError(
            f"shell_cutoff must be finite > 0, got {shell_cutoff!r}."
        )
    if not np.isfinite(move_tol) or float(move_tol) < 0.0:
        raise ValueError(f"move_tol must be finite >= 0, got {move_tol!r}.")
    n_pts = int(n_points)
    if n_pts < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points!r}.")

    n_r = len(reactant)
    n_p = len(product)
    n_g = len(gas)
    if n_g == 0:
        if return_breakdown:
            return 0.0, {
                "contact_area": 0.0,
                "sasa_reactant": 0.0,
                "sasa_gas": 0.0,
                "sasa_product": 0.0,
            }
        return 0.0
    if adsorbate_indices is None:
        if n_p != n_r + n_g:
            raise ValueError(
                f"Expected len(product) == len(reactant) + len(gas) "
                f"({n_r} + {n_g}), got {n_p}; pass adsorbate_indices."
            )
        ads_idx = np.arange(n_r, n_p, dtype=np.intp)
        sub_in_prod = np.arange(n_r, dtype=np.intp)
    else:
        ads_raw = np.asarray(adsorbate_indices, dtype=np.intp).ravel()
        if ads_raw.size and (
            int(ads_raw.min()) < 0 or int(ads_raw.max()) >= n_p
        ):
            raise IndexError(
                f"adsorbate_indices out of bounds for product of size {n_p}."
            )
        if np.unique(ads_raw).size != ads_raw.size:
            raise ValueError("adsorbate_indices must not contain duplicates.")
        # Preserve caller order so radii[ads_idx] stays aligned 1-to-1 with gas.
        ads_idx = ads_raw
        if ads_idx.size != n_g:
            raise ValueError(
                f"adsorbate_indices has {ads_idx.size} atoms, expected {n_g}."
            )
        mask_p = np.ones(n_p, dtype=bool)
        mask_p[ads_idx] = False
        sub_in_prod = np.flatnonzero(mask_p)
        if len(sub_in_prod) != n_r:
            raise ValueError(
                f"Non-adsorbate atoms in product ({len(sub_in_prod)}) do not "
                f"match len(reactant) ({n_r})."
            )

    nums_r, pos_r, cell_r, pbc_r = _extract_sasa_arrays(reactant)
    nums_p, pos_p, cell_p, pbc_p = _extract_sasa_arrays(product)
    nums_g, pos_g, cell_g, pbc_g = _extract_sasa_arrays(gas)
    periodic_p = pbc_p & np.any(cell_p != 0.0, axis=1)
    is_per = bool(np.any(periodic_p))

    if radii is None:
        prod_radii = np.asarray(rdutils.get_sasa_radii(nums_p), dtype=float)
        r_radii = None
        p_radii = None
        g_radii = None
    else:
        prod_radii = np.asarray(radii, dtype=float).ravel()
        if len(prod_radii) != n_p:
            raise ValueError(
                f"radii has length {len(prod_radii)}, expected {n_p}."
            )
        p_radii = prod_radii
        g_radii = prod_radii[ads_idx]
        r_radii = prod_radii[sub_in_prod]

    # Map product substrate atoms to reactant substrate atoms when reordered.
    sub_nums_p = nums_p[sub_in_prod]
    sub_pos_p = pos_p[sub_in_prod]
    r_to_p_aligned = np.array_equal(nums_r, sub_nums_p)
    sub_perm_r: np.ndarray | None = None
    if not r_to_p_aligned:
        if not np.array_equal(np.sort(nums_r), np.sort(sub_nums_p)):
            raise ValueError(
                "Reactant and product substrate compositions do not match."
            )
        from graphatoms.system._substrate_ref import SubstrateReference

        ref = SubstrateReference.from_substrate(reactant)
        sub_perm_r = ref.map_indices(sub_nums_p, sub_pos_p)
        if r_radii is not None:
            r_radii_mapped = np.empty_like(r_radii)
            r_radii_mapped[sub_perm_r] = r_radii
            r_radii = r_radii_mapped

    min_cut = _min_occlusion_cutoff(
        prod_radii[ads_idx], prod_radii, float(probe_radius)
    )
    eff_cutoff = (
        min_cut if shell_cutoff is None else max(float(shell_cutoff), min_cut)
    )

    # Identify substrate atoms within eff_cutoff of the adsorbate, PLUS any
    # substrate atoms whose coordinates relaxed noticeably between R and P
    # (and their eff_cutoff neighbors) so far-field cancellation stays exact.
    if len(sub_in_prod) > 256:
        cand_sub = aabb_mic_candidates(
            sub_pos_p, pos_p[ads_idx], cell_p, periodic_p, eff_cutoff
        )
        _, j_loc, _ = mic_pairs_within(
            pos_p[ads_idx],
            sub_pos_p[cand_sub],
            cell=cell_p if is_per else None,
            pbc=periodic_p if is_per else False,
            cutoff=eff_cutoff,
        )
        active_sub_local = np.unique(cand_sub[j_loc])
    else:
        _, j_sub, _ = mic_pairs_within(
            pos_p[ads_idx],
            sub_pos_p,
            cell=cell_p if is_per else None,
            pbc=periodic_p if is_per else False,
            cutoff=eff_cutoff,
        )
        active_sub_local = np.unique(j_sub)

    if n_r > 0:
        from graphatoms.geometry._neighbors_builtin import _torus_median_shift
        from graphatoms.geometry.neighbors import displacements_mic
        from graphatoms.system._substrate_ref import SubstrateReference

        r_matched_pos = pos_r[sub_perm_r] if sub_perm_r is not None else pos_r
        raw_diff = sub_pos_p - r_matched_pos
        if is_per:
            shift = _torus_median_shift(raw_diff, cell_p, periodic_p)
            d_rel = displacements_mic(raw_diff - shift, cell_p, periodic_p)
        else:
            shift = np.median(raw_diff, axis=0)
            d_rel = raw_diff - shift
            # If a non-periodic cluster underwent a rigid rotation, align via
            # Kabsch so rotated far-field atoms still cancel in O(1).
            if n_r >= 3 and float(
                np.median(np.linalg.norm(d_rel, axis=1))
            ) > float(move_tol):
                rc = r_matched_pos - r_matched_pos.mean(axis=0)
                pc = sub_pos_p - sub_pos_p.mean(axis=0)
                u_m, _, vt_m = np.linalg.svd(rc.T @ pc)
                rot = vt_m.T @ u_m.T
                if np.linalg.det(rot) < 0.0:
                    vt_m[-1, :] *= -1.0
                    rot = vt_m.T @ u_m.T
                d_rot = pc - rc @ rot.T
                if float(np.median(np.linalg.norm(d_rot, axis=1))) < float(
                    np.median(np.linalg.norm(d_rel, axis=1))
                ):
                    d_rel = d_rot

        # Detect same-element pure-metal substrate reordering where element
        # sequences match but atom indices were permuted.
        if (
            sub_perm_r is None
            and float(np.median(np.linalg.norm(d_rel, axis=1))) > 0.5
        ):
            try:
                ref_reord = SubstrateReference.from_substrate(reactant)
                cand_perm = ref_reord.map_indices(sub_nums_p, sub_pos_p)
                cand_r_pos = pos_r[cand_perm]
                cand_raw = sub_pos_p - cand_r_pos
                if is_per:
                    c_shift = _torus_median_shift(cand_raw, cell_p, periodic_p)
                    cand_d = displacements_mic(
                        cand_raw - c_shift, cell_p, periodic_p
                    )
                else:
                    cand_d = cand_raw - np.median(cand_raw, axis=0)
                if float(np.median(np.linalg.norm(cand_d, axis=1))) < 0.5 * (
                    float(np.median(np.linalg.norm(d_rel, axis=1)))
                ):
                    sub_perm_r = cand_perm
                    r_matched_pos = cand_r_pos
                    d_rel = cand_d
                    if r_radii is not None:
                        r_radii_mapped = np.empty_like(r_radii)
                        r_radii_mapped[sub_perm_r] = r_radii
                        r_radii = r_radii_mapped
            except (ValueError, RuntimeError, IndexError):
                pass

        moved = np.flatnonzero(np.linalg.norm(d_rel, axis=1) > float(move_tol))
        if moved.size:
            _, j_mov_p, _ = mic_pairs_within(
                sub_pos_p[moved],
                sub_pos_p,
                cell=cell_p if is_per else None,
                pbc=periodic_p if is_per else False,
                cutoff=eff_cutoff,
            )
            periodic_r = pbc_r & np.any(cell_r != 0.0, axis=1)
            _, j_mov_r, _ = mic_pairs_within(
                r_matched_pos[moved],
                r_matched_pos,
                cell=cell_r if np.any(periodic_r) else None,
                pbc=periodic_r if np.any(periodic_r) else False,
                cutoff=eff_cutoff,
            )
            active_sub_local = np.unique(
                np.concatenate([active_sub_local, moved, j_mov_p, j_mov_r])
            )

    site_p_idx = sub_in_prod[active_sub_local]
    site_r_idx = (
        sub_perm_r[active_sub_local]
        if sub_perm_r is not None
        else active_sub_local
    )

    sasa_r = (
        float(
            local_sasa(
                reactant,
                site_r_idx,
                probe_radius=probe_radius,
                shell_cutoff=eff_cutoff,
                radii=r_radii,
                n_points=n_pts,
            ).sum()
        )
        if site_r_idx.size
        else 0.0
    )
    prod_focus = np.concatenate([site_p_idx, ads_idx])
    sasa_p = float(
        local_sasa(
            product,
            prod_focus,
            probe_radius=probe_radius,
            shell_cutoff=eff_cutoff,
            radii=p_radii,
            n_points=n_pts,
        ).sum()
    )
    # Always evaluate isolated gas SASA without periodic self-image occlusion
    # (unwrapping first if the gas carries a periodic box).
    periodic_g = pbc_g & np.any(cell_g != 0.0, axis=1)
    if np.any(periodic_g):
        from ase import Atoms as AseAtoms

        iso_pos_g = _unwrap_focus_positions(
            pos_g, np.arange(n_g, dtype=np.intp), cell_g, periodic_g
        )
        iso_gas: SysGraph | Atoms = AseAtoms(
            numbers=nums_g, positions=iso_pos_g, pbc=False
        )
    else:
        iso_gas = gas
    sasa_g = float(
        local_sasa(
            iso_gas,
            np.arange(n_g, dtype=np.intp),
            probe_radius=probe_radius,
            shell_cutoff=eff_cutoff,
            radii=g_radii,
            n_points=n_pts,
        ).sum()
    )
    contact = 0.5 * (sasa_r + sasa_g - sasa_p)
    if return_breakdown:
        return contact, {
            "contact_area": contact,
            "sasa_reactant": sasa_r,
            "sasa_gas": sasa_g,
            "sasa_product": sasa_p,
        }
    return contact
