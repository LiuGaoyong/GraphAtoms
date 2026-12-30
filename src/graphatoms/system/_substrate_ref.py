"""Precomputed clean-substrate reference for local & rigid-substrate keys."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import sqrt
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from graphatoms.geometry._neighbors_builtin import _torus_median_shift
from graphatoms.system._local_bonds import (
    _DEFAULT_RAW_SIGNATURE,
    _bond_pairs_general,
    _bond_rule_signature,
    _extract_arrays,
    _mic_vectors,
    _wl_hashes_and_ranks,
)

if TYPE_CHECKING:
    from ase import Atoms

    from graphatoms.geometry.neighbors import MICKDTree
    from graphatoms.system.graph import SysGraph

__all__ = ["SubstrateReference"]

_PROPER_SIGN_FLIPS = (
    np.array([1.0, 1.0, 1.0]),
    np.array([1.0, -1.0, -1.0]),
    np.array([-1.0, 1.0, -1.0]),
    np.array([-1.0, -1.0, 1.0]),
)


def _freeze_opt_array(arr: np.ndarray | None) -> np.ndarray | None:
    if arr is None:
        return None
    out = np.array(arr, copy=True) if arr.flags.writeable else arr
    out.setflags(write=False)
    return out


def _align_nonperiodic_positions(
    ref_pos: np.ndarray,
    ref_nums: np.ndarray,
    cur_pos: np.ndarray,
    cur_nums: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Align a non-periodic substrate to ``ref_pos`` under rigid rotation.

    Returns ``(exact_mapping, aligned_positions)`` where ``exact_mapping`` is
    populated when ITLEE directly yields a clean bijection, and otherwise
    ``aligned_positions`` is the best proper-rotation principal-axes alignment
    for subsequent linear-sum assignment.
    """
    n_sub = len(ref_nums)
    if n_sub >= 3:
        try:
            from graphatoms.geometry.itlee import (
                _min_positive_pair_distance,
                itlee_equiv,
            )

            delta_align = max(0.5, 0.25 * sqrt(float(n_sub)))
            r_min_ref = _min_positive_pair_distance(ref_pos)
            if np.isfinite(r_min_ref) and r_min_ref > 0.0:
                delta_align = min(delta_align, 0.85 * r_min_ref)
            res = itlee_equiv(
                ref_pos,
                cur_pos,
                delta=delta_align,
                ref_colors=ref_nums,
                cur_colors=cur_nums,
                allow_reflection=False,
                max_branches=20_000,
            )
            if res is not None:
                mapping = np.empty(n_sub, dtype=np.int64)
                mapping[np.asarray(res.permutation, dtype=np.int64)] = (
                    np.arange(n_sub, dtype=np.int64)
                )
                return mapping, cur_pos
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass

    ref_mean = ref_pos.mean(axis=0)
    cur_mean = cur_pos.mean(axis=0)
    r_c = ref_pos - ref_mean
    c_c = cur_pos - cur_mean
    if n_sub < 3:
        return None, c_c + ref_mean

    _, _, vt_ref = np.linalg.svd(r_c, full_matrices=True)
    _, _, vt_cur = np.linalg.svd(c_c, full_matrices=True)
    if np.linalg.det(vt_ref) < 0.0:
        vt_ref = vt_ref.copy()
        vt_ref[-1] *= -1.0
    if np.linalg.det(vt_cur) < 0.0:
        vt_cur = vt_cur.copy()
        vt_cur[-1] *= -1.0

    uniq_z = np.unique(cur_nums)
    best_pos = c_c + ref_mean
    best_score = float("inf")
    for signs in _PROPER_SIGN_FLIPS:
        rot = vt_ref.T @ (signs[:, None] * vt_cur)
        cand = c_c @ rot.T + ref_mean
        score = 0.0
        for z_el in uniq_z:
            c_sub = cand[cur_nums == z_el]
            r_sub = ref_pos[ref_nums == z_el]
            diff = c_sub[:, None, :] - r_sub[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            score += float(np.mean(np.min(d2, axis=1)))
        if score < best_score:
            best_score = score
            best_pos = cand
    return None, best_pos


@dataclass(frozen=True)
class SubstrateReference:
    """Precomputed clean-substrate coordination, WL ranks and bond cache.

    Attributes:
        numbers: Read-only atomic numbers of the clean substrate ``(n_sub,)``.
        positions: Read-only Cartesian coordinates ``(n_sub, 3)``.
        cell: Read-only ``(3, 3)`` cell matrix or ``None`` if non-periodic.
        pbc: Read-only ``(3,)`` boolean periodicity flags.
        cn0: Clean-substrate coordination numbers ``q_a^(0)``.
        wl_rank: 1-based lexicographic rank ``w_a^(0)`` of 3-hop WL hashes.
        pairs0: Optional clean-substrate bond pairs ``int32 (E_0, 2)``.
        dist0: Optional clean-substrate bond lengths ``float32 (E_0,)``.
        bond_rule_signature: Canonical signature of the ``parse_bonds`` /
            ``pair_overrides`` used to build ``pairs0`` and ``dist0``.
    """

    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray | None
    pbc: np.ndarray
    cn0: np.ndarray
    wl_rank: np.ndarray
    pairs0: np.ndarray | None = None
    dist0: np.ndarray | None = None
    bond_rule_signature: tuple[Any, ...] | None = None
    wl_ids: np.ndarray | None = None
    _cache: dict[str, Any] = field(
        default_factory=dict, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        for attr in (
            "numbers",
            "positions",
            "cell",
            "pbc",
            "cn0",
            "wl_rank",
            "wl_ids",
            "pairs0",
            "dist0",
        ):
            val = getattr(self, attr)
            if isinstance(val, np.ndarray):
                object.__setattr__(self, attr, _freeze_opt_array(val))

    def __getstate__(self) -> dict[str, Any]:
        """Drop non-serializable derived KD-tree caches on pickle."""
        return {
            "numbers": self.numbers,
            "positions": self.positions,
            "cell": self.cell,
            "pbc": self.pbc,
            "cn0": self.cn0,
            "wl_rank": self.wl_rank,
            "wl_ids": self.wl_ids,
            "pairs0": self.pairs0,
            "dist0": self.dist0,
            "bond_rule_signature": self.bond_rule_signature,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            if isinstance(v, np.ndarray):
                v = _freeze_opt_array(v)
            object.__setattr__(self, k, v)
        if "bond_rule_signature" not in state:
            object.__setattr__(self, "bond_rule_signature", None)
        if "wl_ids" not in state:
            object.__setattr__(self, "wl_ids", None)
        object.__setattr__(self, "_cache", {})

    def to_array_bundle(self) -> dict[str, Any]:
        """Serialize into a pure-array / POD dictionary for shared memory."""
        return {
            "numbers": self.numbers,
            "positions": self.positions,
            "cell": self.cell,
            "pbc": self.pbc,
            "cn0": self.cn0,
            "wl_rank": self.wl_rank,
            "wl_ids": self.wl_ids,
            "pairs0": self.pairs0,
            "dist0": self.dist0,
            "bond_rule_signature": self.bond_rule_signature,
        }

    @classmethod
    def from_array_bundle(cls, bundle: Mapping[str, Any]) -> Self:
        """Reconstruct a :class:`SubstrateReference` from an array bundle."""
        required = ("numbers", "positions", "pbc", "cn0", "wl_rank")
        missing = [k for k in required if k not in bundle]
        if missing:
            raise KeyError(
                f"SubstrateReference array bundle missing keys: {missing}."
            )
        cell_raw = bundle.get("cell")
        wl_ids_raw = bundle.get("wl_ids")
        pairs0_raw = bundle.get("pairs0")
        dist0_raw = bundle.get("dist0")
        return cls(
            numbers=np.asarray(bundle["numbers"], dtype=np.int64),
            positions=np.asarray(bundle["positions"], dtype=float),
            cell=(
                None if cell_raw is None else np.asarray(cell_raw, dtype=float)
            ),
            pbc=np.asarray(bundle["pbc"], dtype=bool).reshape(3),
            cn0=np.asarray(bundle["cn0"], dtype=np.int64),
            wl_rank=np.asarray(bundle["wl_rank"], dtype=np.int64),
            wl_ids=(
                None
                if wl_ids_raw is None
                else np.asarray(wl_ids_raw, dtype=np.int64)
            ),
            pairs0=(
                None
                if pairs0_raw is None
                else np.asarray(pairs0_raw, dtype=np.int32).reshape(-1, 2)
            ),
            dist0=(
                None
                if dist0_raw is None
                else np.asarray(dist0_raw, dtype=np.float32).ravel()
            ),
            bond_rule_signature=bundle.get("bond_rule_signature"),
        )

    def matches_bond_rule(
        self,
        parse_bonds: Mapping[str, Any] | None = None,
        pair_overrides: Mapping[tuple[int, int], float] | None = None,
    ) -> bool:
        """Return True iff cached bonds match the requested bond rule."""
        req_sig = _bond_rule_signature(
            parse_bonds=parse_bonds, pair_overrides=pair_overrides
        )
        ref_sig = (
            _DEFAULT_RAW_SIGNATURE
            if self.bond_rule_signature is None
            else self.bond_rule_signature
        )
        return ref_sig == req_sig

    def matches_cell(
        self,
        cell: np.ndarray,
        pbc: np.ndarray,
        *,
        atol: float = 1e-6,
    ) -> bool:
        """Return True iff ``(cell, pbc)`` matches this reference's cell."""
        pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
        cell_arr = np.asarray(cell, dtype=float)
        periodic = bool(np.any(pbc_arr & np.any(cell_arr != 0.0, axis=1)))
        ref_periodic = self.cell is not None and bool(np.any(self.pbc))
        if not ref_periodic and not periodic:
            return True
        if ref_periodic != periodic or self.cell is None:
            return False
        if not np.array_equal(self.pbc, pbc_arr):
            return False
        return bool(np.allclose(self.cell, cell_arr, atol=atol, rtol=0.0))

    @classmethod
    def from_substrate(
        cls,
        substrate: Atoms | SysGraph,
        *,
        parse_bonds: Mapping[str, Any] | None = None,
        pair_overrides: Mapping[tuple[int, int], float] | None = None,
        wl_depth: int = 3,
    ) -> Self:
        """Build a ``SubstrateReference`` from a clean substrate structure."""
        numbers, positions, cell_arr, pbc = _extract_arrays(substrate)
        periodic = bool(np.any(pbc & np.any(cell_arr != 0.0, axis=1)))
        cell = cell_arr.copy() if periodic else None
        pairs, dists = _bond_pairs_general(
            numbers,
            positions,
            cell_arr,
            pbc,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            return_distances=True,
        )
        cn0, wl_rank, wl_ids = _wl_hashes_and_ranks(
            numbers, pairs, depth=wl_depth
        )
        sig = _bond_rule_signature(
            parse_bonds=parse_bonds, pair_overrides=pair_overrides
        )
        return cls(
            numbers=numbers.copy(),
            positions=positions.copy(),
            cell=cell,
            pbc=pbc.copy(),
            cn0=cn0,
            wl_rank=wl_rank,
            wl_ids=wl_ids,
            pairs0=pairs,
            dist0=dists,
            bond_rule_signature=sig,
        )

    def _get_cell_info(
        self,
    ) -> tuple[
        np.ndarray | None,
        np.ndarray | None,
        bool,
        np.ndarray | None,
        float,
        float,
    ]:
        cached = self._cache.get("cell_info")
        if cached is not None:
            return cached
        if self.cell is None or not bool(np.any(self.pbc)):
            res = (None, None, True, None, 0.0, 0.0)
        else:
            from graphatoms.geometry._neighbors_builtin import (
                _orthogonal_periodic_cell,
            )
            from graphatoms.geometry.neighbors import lattice_shifts

            try:
                full = _orthogonal_periodic_cell(self.cell, self.pbc)
                inv_full = np.linalg.inv(full)
                p_axes = full[self.pbc]
                gram = p_axes @ p_axes.T
                off_diag = gram - np.diag(np.diag(gram))
                is_ortho = bool(np.all(np.abs(off_diag) < 1e-9))
                if is_ortho and not bool(np.all(self.pbc)):
                    np_axes = full[~self.pbc]
                    is_ortho = bool(np.all(np.abs(p_axes @ np_axes.T) < 1e-9))
                recip_norms = np.linalg.norm(inv_full[:, self.pbc], axis=0)
                half_h_min = float(0.5 / np.max(recip_norms)) - 1e-7
                if is_ortho:
                    shift_vecs = None
                    shift_reach = 0.0
                else:
                    shift_reach = 8.0
                    shifts = lattice_shifts(full, self.pbc, shift_reach + 1e-6)
                    shift_vecs = shifts[np.any(shifts != 0.0, axis=1)] @ full
                res = (
                    full,
                    inv_full,
                    is_ortho,
                    shift_vecs,
                    shift_reach,
                    max(0.0, half_h_min),
                )
            except (ValueError, np.linalg.LinAlgError):
                res = (None, None, True, None, 0.0, 0.0)
        self._cache["cell_info"] = res
        return res

    def _get_kdtree(self, min_cutoff: float) -> MICKDTree:
        tree: MICKDTree | None = self._cache.get("tree")
        if tree is not None and tree.cutoff >= min_cutoff:
            return tree
        from graphatoms.geometry.neighbors import MICKDTree

        build_cut = max(float(min_cutoff), 5.0)
        tree = MICKDTree(
            self.positions,
            cell=self.cell,
            pbc=self.pbc if self.cell is not None else False,
            cutoff=build_cut,
        )
        self._cache["tree"] = tree
        return tree

    def _get_identity_safe_tol(self) -> float:
        """Return max displacement safe against same-element atom swaps."""
        cached = self._cache.get("id_safe_tol")
        if cached is not None:
            return float(cached)
        d_min = float("inf")
        if (
            self.pairs0 is not None
            and self.dist0 is not None
            and self.pairs0.size
        ):
            same_el = (
                self.numbers[self.pairs0[:, 0]]
                == self.numbers[self.pairs0[:, 1]]
            )
            if np.any(same_el):
                d_min = float(np.min(self.dist0[same_el]))
        if not np.isfinite(d_min) and len(self.numbers) >= 2:
            from graphatoms.geometry.neighbors import mic_self_pairs_within

            periodic = self.cell is not None and bool(np.any(self.pbc))
            i, j, d = mic_self_pairs_within(
                self.positions,
                cell=self.cell if periodic else None,
                pbc=self.pbc if periodic else False,
                cutoff=4.5,
            )
            if i.size:
                same_el = (i != j) & (self.numbers[i] == self.numbers[j])
                if np.any(same_el):
                    d_min = float(np.min(d[same_el]))
        # A displacement strictly below 0.4 * d_min_same cannot swap two
        # adjacent same-element atoms (which moves both by d_min_same).
        safe_tol = min(1.8, 0.4 * d_min) if np.isfinite(d_min) else 1.8
        self._cache["id_safe_tol"] = safe_tol
        return safe_tol

    def _map_indices_with_disp(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, float, bool]:
        """Return ``(mapping, max_disp, is_direct_order)``."""
        n_sub = len(self.numbers)
        nums = np.asarray(numbers, dtype=np.int64)
        pos = np.asarray(positions, dtype=float)
        if len(nums) != n_sub:
            raise ValueError(
                "Substrate composition does not match SubstrateReference."
            )
        if n_sub == 0:
            return np.empty(0, dtype=np.int64), 0.0, True

        periodic = self.cell is not None and bool(np.any(self.pbc))
        same_order = np.array_equal(nums, self.numbers)
        if not same_order and not np.array_equal(
            np.sort(nums), np.sort(self.numbers)
        ):
            raise ValueError(
                "Substrate composition does not match SubstrateReference."
            )

        safe_tol = self._get_identity_safe_tol()
        shift_direct_cand: np.ndarray | None = None
        if same_order:
            diff = pos - self.positions
            # Fast L_inf check avoids find_mic for rigid/relaxed frames.
            max_abs = float(np.max(np.abs(diff)))
            if max_abs < min(0.35, safe_tol / sqrt(3.0)):
                max_d = float(
                    np.sqrt(np.max(np.einsum("ij,ij->i", diff, diff)))
                )
                return np.arange(n_sub, dtype=np.int64), max_d, True
            if periodic:
                full, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
                    self._get_cell_info()
                )
                assert self.cell is not None  # noqa: S101
                _, diag0 = _mic_vectors(
                    diff,
                    self.cell,
                    self.pbc,
                    full=full,
                    inv_full=inv_full,
                    is_ortho=is_ortho,
                    shift_vecs=s_vecs,
                    shift_reach=s_reach,
                    half_h_min=hh_min,
                )
            else:
                diag0 = np.linalg.norm(diff, axis=1)
            max_d0 = float(np.max(diag0))
            if max_d0 < safe_tol:
                return np.arange(n_sub, dtype=np.int64), max_d0, True

            # Fast path 2: same atom ordering shifted by a global translation
            # (torus-median shift handles wrapped periodic frames in O(N)).
            if periodic:
                full, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
                    self._get_cell_info()
                )
                assert self.cell is not None  # noqa: S101
                shift_direct = -_torus_median_shift(
                    diff,
                    self.cell,
                    self.pbc,
                    full=full,
                    inv_full=inv_full,
                )
                diff1 = (pos + shift_direct) - self.positions
                _, diag1 = _mic_vectors(
                    diff1,
                    self.cell,
                    self.pbc,
                    full=full,
                    inv_full=inv_full,
                    is_ortho=is_ortho,
                    shift_vecs=s_vecs,
                    shift_reach=s_reach,
                    half_h_min=hh_min,
                )
            else:
                shift_direct = np.median(self.positions - pos, axis=0)
                diff1 = (pos + shift_direct) - self.positions
                diag1 = np.linalg.norm(diff1, axis=1)
            shift_direct_cand = shift_direct
            max_d1 = float(np.max(diag1))
            if max_d1 < safe_tol:
                return np.arange(n_sub, dtype=np.int64), float("inf"), False

        # Fallback: arbitrary numbering, rotations (non-periodic), or shifts.
        from scipy.optimize import linear_sum_assignment

        full: np.ndarray | None = None
        inv_full: np.ndarray | None = None
        is_ortho: bool | None = None
        s_vecs: np.ndarray | None = None
        s_reach = 0.0
        hh_min = 0.0
        if periodic:
            full, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
                self._get_cell_info()
            )

        def _pairwise_mic_dist(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
            na, nb = len(p_a), len(p_b)
            if na == 0 or nb == 0:
                return np.empty((na, nb), dtype=float)
            diff_ab = (p_b[None, :, :] - p_a[:, None, :]).reshape(-1, 3)
            if periodic:
                assert self.cell is not None  # noqa: S101
                _, d_flat = _mic_vectors(
                    diff_ab,
                    self.cell,
                    self.pbc,
                    full=full,
                    inv_full=inv_full,
                    is_ortho=is_ortho,
                    shift_vecs=s_vecs,
                    shift_reach=s_reach,
                    half_h_min=hh_min,
                )
            else:
                d_flat = np.linalg.norm(diff_ab, axis=1)
            return d_flat.reshape(na, nb)

        if not periodic:
            exact_map, aligned = _align_nonperiodic_positions(
                self.positions, self.numbers, pos, nums
            )
            if exact_map is not None:
                return exact_map, float("inf"), False
        else:
            # Operate in the orthogonalized lattice fractional frame so
            # rotated cells (e.g. vacuum along Cartesian x or y) align
            # non-periodic and periodic components along true lattice axes.
            non_pbc = ~self.pbc
            if full is not None and inv_full is not None:
                f_cur = pos @ inv_full
                f_ref = self.positions @ inv_full
                if np.any(non_pbc):
                    f_cur[:, non_pbc] += f_ref[:, non_pbc].mean(axis=0) - f_cur[
                        :, non_pbc
                    ].mean(axis=0)
                aligned = f_cur @ full
                np_idx = (
                    int(np.flatnonzero(non_pbc)[0]) if np.any(non_pbc) else 2
                )
                proj_cur = f_cur[:, np_idx] * float(
                    np.linalg.norm(full[np_idx])
                )
                proj_ref = f_ref[:, np_idx] * float(
                    np.linalg.norm(full[np_idx])
                )
            else:
                aligned = pos.copy()
                if np.any(non_pbc):
                    aligned[:, non_pbc] += self.positions[:, non_pbc].mean(
                        axis=0
                    ) - aligned[:, non_pbc].mean(axis=0)
                z_axis = (
                    int(np.flatnonzero(non_pbc)[0]) if np.any(non_pbc) else 2
                )
                proj_cur = aligned[:, z_axis]
                proj_ref = self.positions[:, z_axis]
            # Pick a low-displacement / bottom-layer anchor instead of the
            # top-most surface atom (which often reconstructs on adsorption).
            if np.any(non_pbc):
                z_min = float(np.min(proj_cur))
                bottom_pool = np.flatnonzero(proj_cur <= z_min + 0.5)
                if bottom_pool.size == 0:
                    bottom_pool = np.arange(n_sub, dtype=np.intp)
                u_z, cnt_z = np.unique(nums[bottom_pool], return_counts=True)
                rarest_z = u_z[int(np.argmin(cnt_z))]
                rarest_pool = bottom_pool[nums[bottom_pool] == rarest_z]
                anchor = int(rarest_pool[int(np.argmin(proj_cur[rarest_pool]))])
            else:
                u_z, cnt_z = np.unique(nums, return_counts=True)
                rarest_z = u_z[int(np.argmin(cnt_z))]
                rarest_pool = np.flatnonzero(nums == rarest_z)
                anchor = int(rarest_pool[0])
            z_anc = float(proj_cur[anchor])
            cand_ref = np.flatnonzero(
                (self.numbers == nums[anchor])
                & (
                    np.abs(proj_ref - z_anc) < 1.5
                    if np.any(non_pbc)
                    else np.ones(n_sub, dtype=bool)
                )
            )
            if len(cand_ref) == 0:
                cand_ref = np.flatnonzero(self.numbers == nums[anchor])
            if len(cand_ref) > 0:
                best_shift = np.zeros(3, dtype=float)
                best_score = float("inf")
                uniq_z = np.unique(nums)
                z_groups = [
                    (
                        np.flatnonzero(nums == z_el),
                        np.flatnonzero(self.numbers == z_el),
                    )
                    for z_el in uniq_z
                ]
                trial_shifts: list[np.ndarray] = []
                if shift_direct_cand is not None:
                    sd = shift_direct_cand.copy()
                    if np.any(non_pbc):
                        if full is not None and inv_full is not None:
                            f_sd = sd @ inv_full
                            f_sd = np.where(self.pbc, f_sd, 0.0)
                            sd = f_sd @ full
                        else:
                            sd = np.where(self.pbc, sd, 0.0)
                    trial_shifts.append(sd)
                for r_idx in cand_ref:
                    t_sh = self.positions[r_idx] - aligned[anchor]
                    if np.any(non_pbc):
                        if full is not None and inv_full is not None:
                            f_sh = t_sh @ inv_full
                            f_sh = np.where(self.pbc, f_sh, 0.0)
                            t_sh = f_sh @ full
                        else:
                            t_sh = np.where(self.pbc, t_sh, 0.0)
                    trial_shifts.append(t_sh)
                for trial_shift in trial_shifts:
                    shifted = aligned + trial_shift
                    score = 0.0
                    for s_idx, r_el_idx in z_groups:
                        d_sub = _pairwise_mic_dist(
                            shifted[s_idx], self.positions[r_el_idx]
                        )
                        min_d = np.minimum(np.min(d_sub, axis=1), 2.0)
                        score += float(np.sum(min_d * min_d))
                    if score < best_score - 1e-12:
                        best_score = score
                        best_shift = trial_shift
                aligned = aligned + best_shift

        mapping = np.empty(n_sub, dtype=np.int64)
        for z in np.unique(nums):
            sub_idx = np.flatnonzero(nums == z)
            ref_idx = np.flatnonzero(self.numbers == z)
            dist_mat = _pairwise_mic_dist(
                aligned[sub_idx], self.positions[ref_idx]
            )
            row_ind, col_ind = linear_sum_assignment(dist_mat * dist_mat)
            mapping[sub_idx[row_ind]] = ref_idx[col_ind]
        return mapping, float("inf"), False

    def map_indices(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
    ) -> np.ndarray:
        """Map each substrate atom onto its matching clean-substrate index."""
        mapping, _, _ = self._map_indices_with_disp(numbers, positions)
        return mapping
