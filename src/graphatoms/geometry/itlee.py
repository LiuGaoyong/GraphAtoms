r"""Invariant and Tolerant Local Environment Equivalence (ITLEE).

This module implements the geometric equivalence criterion proposed by
Williams (2024), *Off-lattice kinetic Monte Carlo methods and the Fe-H
system*, PhD thesis, University of Cambridge, Section 3.1.2, pp. 33-43.

Two equally sized, coloured point clouds ``P`` and ``Q`` are equivalent
when there exist an orthogonal matrix ``O`` and a permutation ``pi`` such
that

.. math::

    \\sum_i \\|p_i - O q_{\\pi(i)}\\|^2 \\le \\delta^2

with ``O O^T = I`` and matching colours.  The residual used here is the
Euclidean (L2) norm of the whole displacement vector, following Eq. (3.5)
of the thesis.  The corresponding RMSD is ``rmsd = l2 / sqrt(n)``.

The implementation is intentionally dependency-light (NumPy + SciPy) and
does not import :mod:`graphatoms.system`, so it can be used by both the
system layer and the runner layer without circular imports.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _pairwise_dist(points: np.ndarray) -> np.ndarray:
    """Lazily compute the pairwise Euclidean distance matrix."""
    from scipy.spatial.distance import cdist

    return cdist(points, points)


def _condensed_dist(points: np.ndarray) -> np.ndarray:
    """Lazily compute the condensed upper-triangle pairwise distances."""
    if len(points) < 2:
        return np.empty(0, dtype=float)
    from scipy.spatial.distance import pdist

    return pdist(points)


__all__ = [
    "ITLEEReference",
    "ITLEEResult",
    "ITLIEEResult",
    "delta_from_energy_error",
    "itlee_check_permutation",
    "itlee_check_rows",
    "itlee_equiv",
    "max_safe_delta",
]


@dataclass(frozen=True)
class ITLEEResult:
    """Result of an ITLEE comparison.

    Attributes:
        delta: The L2 tolerance used for the comparison.
        permutation: ``permutation[i]`` is the index in ``cur`` that is
            matched to index ``i`` in ``ref``.
        rotation: Orthogonal matrix ``O`` with ``ref ~= cur[perm] @ O.T + t``.
        translation: Translation vector ``t``.
        distances: Per-atom residual distances.
        l2: Euclidean norm of ``distances``.
        rmsd: Root-mean-square of ``distances``.
        max_distance: Maximum per-atom residual distance.
        n: Number of matched atoms.
        ambiguous: Whether ``delta >= r_min``.  In that case the mapping is
            still one-to-one by construction, but the tolerance is larger
            than the shortest interatomic distance and the result should be
            treated with care.
    """

    delta: float
    permutation: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    distances: np.ndarray
    l2: float
    rmsd: float
    max_distance: float
    n: int
    ambiguous: bool = False

    @property
    def is_valid(self) -> bool:
        """Whether the L2 residual is within the requested tolerance."""
        return self.l2 <= self.delta + 1e-12

    def transform(self, points: ArrayLike) -> np.ndarray:
        """Apply the fitted transform to the given points."""
        p = np.asarray(points, dtype=float)
        return p @ self.rotation.T + self.translation

    def permutation_matrix(self) -> np.ndarray:
        """Return the permutation as an ``(n, n)`` boolean matrix."""
        result = np.zeros((self.n, self.n), dtype=bool)
        result[np.arange(self.n), self.permutation] = True
        return result


# Backward-compatible spelling kept alongside canonical ITLEEResult.
ITLIEEResult = ITLEEResult


def _as_positions(points: ArrayLike, name: str = "points") -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3), got {p.shape}.")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return p


def _as_colors(
    colors: ArrayLike | None,
    n: int,
    name: str = "colors",
) -> np.ndarray:
    if colors is None:
        return np.zeros(n, dtype=int)
    c = np.asarray(colors)
    if c.ndim != 1 or len(c) != n:
        raise ValueError(f"{name} must have length {n}, got {c.shape}.")
    return c


def _same_color_multiset(ref: np.ndarray, cur: np.ndarray) -> bool:
    ref_unique, ref_counts = np.unique(ref, return_counts=True)
    cur_unique, cur_counts = np.unique(cur, return_counts=True)
    if len(ref_unique) != len(cur_unique):
        return False
    if not np.array_equal(ref_unique, cur_unique):
        return False
    return bool(np.array_equal(ref_counts, cur_counts))


def _min_positive_pair_distance(points: np.ndarray) -> float:
    if len(points) < 2:
        return float("inf")
    return _min_positive_pair_distance_from_condensed(_condensed_dist(points))


def _min_positive_pair_distance_from_condensed(pdist_vec: np.ndarray) -> float:
    """Minimum pairwise distance from a condensed ``pdist`` vector."""
    if pdist_vec.size == 0:
        return float("inf")
    result = float(np.min(pdist_vec))
    return result if result > 1e-12 else 0.0


def _min_positive_pair_distance_from_dist(d: np.ndarray) -> float:
    """Minimum off-diagonal distance from a precomputed distance matrix."""
    n = len(d)
    if n < 2:
        return float("inf")
    # Inspect upper-triangular rows without copying the full (n, n) matrix.
    best = float("inf")
    for i in range(n - 1):
        val = float(np.min(d[i, i + 1 :]))
        if val < best:
            best = val
    return best if best > 1e-12 else 0.0


def max_safe_delta(positions: ArrayLike) -> float:
    """Return the recommended upper bound ``(2/5) * r_min`` for ``delta``.

    Williams (2024) Eq. (3.19) requires ``delta <= (2/5) r_min`` to keep the
    number of candidate matches bounded.  The function returns ``inf`` when
    fewer than two atoms are provided.
    """
    p = _as_positions(positions)
    r_min = _min_positive_pair_distance(p)
    if not np.isfinite(r_min):
        return float("inf")
    return 0.4 * r_min


def delta_from_energy_error(lambda_max: float, energy_error: float) -> float:
    """Convert an energy-error bound to an ITLEE tolerance.

    From Williams (2024) Eq. (3.10), ``Delta U <= lambda_max * delta**2 / 2``,
    hence ``delta = sqrt(2 * Delta U / lambda_max)``.

    Args:
        lambda_max: Largest Hessian eigenvalue, in eV / Angstrom^2.
        energy_error: Acceptable energy error, in eV.

    Returns:
        The corresponding tolerance in Angstrom.
    """
    if not np.isfinite(lambda_max) or lambda_max <= 0:
        raise ValueError("lambda_max must be finite and positive.")
    if not np.isfinite(energy_error) or energy_error < 0:
        raise ValueError("energy_error must be finite and non-negative.")
    return sqrt(2.0 * float(energy_error) / float(lambda_max))


def _shortest_arc_rotation(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return a proper SO(3) rotation mapping unit ``v_from`` onto ``v_to``."""
    u = np.asarray(v_from, dtype=float)
    v = np.asarray(v_to, dtype=float)
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= 1e-12 or nv <= 1e-12:
        return np.eye(3)
    u = u / nu
    v = v / nv
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c >= 1.0 - 1e-12:
        return np.eye(3)
    if c <= -1.0 + 1e-12:
        basis = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(u[0])) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        axis = np.cross(u, basis)
        axis /= float(np.linalg.norm(axis))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = np.cross(u, v)
    k_mat = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=float,
    )
    return np.eye(3) + k_mat + (k_mat @ k_mat) / (1.0 + c)


def _axis_angle_rotation(
    axis: np.ndarray, cos_phi: float, sin_phi: float
) -> np.ndarray:
    """Return a proper SO(3) Rodrigues rotation around unit ``axis``."""
    a0, a1, a2 = float(axis[0]), float(axis[1]), float(axis[2])
    k_mat = np.array(
        [
            [0.0, -a2, a1],
            [a2, 0.0, -a0],
            [-a1, a0, 0.0],
        ],
        dtype=float,
    )
    return np.eye(3) + sin_phi * k_mat + (1.0 - cos_phi) * (k_mat @ k_mat)


def _procrustes(
    ref: np.ndarray,
    cur: np.ndarray,
    allow_reflection: bool = False,
    *,
    normal_guard: tuple[np.ndarray, np.ndarray, float] | None = None,
    delta: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ``ref ~= cur @ O.T + t`` and return ``(O, t, distances)``."""
    if len(ref) == 0:
        rot0 = (
            _shortest_arc_rotation(normal_guard[1], normal_guard[0])
            if normal_guard is not None
            else np.eye(3)
        )
        return rot0, np.zeros(3), np.zeros(0, dtype=float)

    ref_centroid = ref.mean(axis=0)
    cur_centroid = cur.mean(axis=0)
    ref_c = ref - ref_centroid
    cur_c = cur - cur_centroid

    cross = cur_c.T @ ref_c
    u, s, vt = np.linalg.svd(cross)
    s_tol = 1e-8 * max(1.0, float(s[0]))
    if len(ref) == 1 or float(s[0]) <= 1e-12:
        rotation = (
            _shortest_arc_rotation(normal_guard[1], normal_guard[0])
            if normal_guard is not None
            else np.eye(3)
        )
    else:
        rotation = vt.T @ u.T
        if not allow_reflection and np.linalg.det(rotation) < 0:
            vt_p = vt.copy()
            vt_p[-1, :] *= -1.0
            rotation = vt_p.T @ u.T
        if normal_guard is not None:
            n_ref, n_cur, _ = normal_guard
            if float(s[1]) <= s_tol:
                # Collinear (rank-1): spin freely around the principal axis
                # to maximize n_ref . (R @ n_cur) with identical residual.
                e_ref = vt[0, :]
                e_norm = float(np.linalg.norm(e_ref))
                if e_norm > 1e-12:
                    e_ref = e_ref / e_norm
                    v_cur = rotation @ n_cur
                    a = float(np.dot(n_ref, e_ref))
                    b = float(np.dot(v_cur, e_ref))
                    p_ref = n_ref - a * e_ref
                    p_cur = v_cur - b * e_ref
                    np_ref = float(np.linalg.norm(p_ref))
                    np_cur = float(np.linalg.norm(p_cur))
                    if np_ref > 1e-12 and np_cur > 1e-12:
                        u_ref = p_ref / np_ref
                        u_cur = p_cur / np_cur
                        cos_phi = float(
                            np.clip(np.dot(u_cur, u_ref), -1.0, 1.0)
                        )
                        sin_phi = float(np.dot(e_ref, np.cross(u_cur, u_ref)))
                        rotation = (
                            _axis_angle_rotation(e_ref, cos_phi, sin_phi)
                            @ rotation
                        )
            elif allow_reflection and not _normal_orientation_ok(
                rotation, *normal_guard
            ):
                # Planar (rank-2) or near-planar (rank-3) under O(3): check
                # the opposite-handed solution obtained by flipping vt[-1].
                vt_alt = vt.copy()
                vt_alt[-1, :] *= -1.0
                rot_alt = vt_alt.T @ u.T
                if _normal_orientation_ok(rot_alt, *normal_guard):
                    if float(s[2]) <= s_tol:
                        rotation = rot_alt
                    elif delta is not None:
                        alt_l2 = float(
                            np.linalg.norm(ref_c - cur_c @ rot_alt.T)
                        )
                        if alt_l2 <= float(delta) + 1e-12:
                            rotation = rot_alt
    translation = ref_centroid - rotation @ cur_centroid
    residual = ref - (cur @ rotation.T + translation)
    distances = np.linalg.norm(residual, axis=1)
    return rotation, translation, distances


def _result_from_permutation(
    ref: np.ndarray,
    cur: np.ndarray,
    permutation: np.ndarray,
    delta: float,
    *,
    ambiguous: bool,
    allow_reflection: bool,
    normal_guard: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> ITLIEEResult:
    rotation, translation, distances = _procrustes(
        ref,
        cur[permutation],
        allow_reflection=allow_reflection,
        normal_guard=normal_guard,
        delta=delta,
    )
    l2 = float(np.linalg.norm(distances))
    rmsd = float(np.sqrt(np.mean(distances**2))) if len(distances) else 0.0
    max_distance = float(np.max(distances)) if len(distances) else 0.0
    return ITLIEEResult(
        delta=float(delta),
        permutation=np.asarray(permutation, dtype=int),
        rotation=rotation,
        translation=translation,
        distances=distances,
        l2=l2,
        rmsd=rmsd,
        max_distance=max_distance,
        n=len(ref),
        ambiguous=ambiguous,
    )


def _fingerprint_from_condensed(
    pdist_vec: np.ndarray,
    colors: np.ndarray,
    n: int,
) -> dict[tuple[Any, Any], np.ndarray]:
    """Return sorted inner distances grouped by colour pairs from ``pdist``."""
    result: dict[tuple[Any, Any], np.ndarray] = {}
    unique = list(np.unique(colors))
    if len(unique) == 1:
        c0 = unique[0]
        result[(c0, c0)] = np.sort(pdist_vec)
        return result
    # Map condensed index for pair (a, b) with a < b:
    #   idx(a, b) = n * a - a * (a + 1) // 2 + (b - a - 1)
    color_idx = [np.flatnonzero(colors == c) for c in unique]
    for i, c1 in enumerate(unique):
        idx1 = color_idx[i]
        for j in range(i, len(unique)):
            c2 = unique[j]
            idx2 = color_idx[j]
            if i == j:
                r, c = np.triu_indices(len(idx1), k=1)
                a = idx1[r]
                b = idx1[c]
            else:
                a_grid = np.broadcast_to(
                    idx1[:, None], (len(idx1), len(idx2))
                ).ravel()
                b_grid = np.broadcast_to(
                    idx2[None, :], (len(idx1), len(idx2))
                ).ravel()
                a = np.minimum(a_grid, b_grid)
                b = np.maximum(a_grid, b_grid)
            if a.size == 0:
                result[(c1, c2)] = np.empty(0, dtype=float)
            else:
                flat = n * a - (a * (a + 1)) // 2 + (b - a - 1)
                result[(c1, c2)] = np.sort(pdist_vec[flat])
    return result


def _fingerprint_from_dist(
    d: np.ndarray,
    colors: np.ndarray,
) -> dict[tuple[Any, Any], np.ndarray]:
    """Return sorted inner distances grouped by colour pairs from ``d``."""
    result: dict[tuple[Any, Any], np.ndarray] = {}
    unique = list(np.unique(colors))
    for i, c1 in enumerate(unique):
        idx1 = np.flatnonzero(colors == c1)
        for c2 in unique[i:]:
            idx2 = np.flatnonzero(colors == c2)
            if c1 == c2:
                rows, cols = np.triu_indices(len(idx1), k=1)
                values = d[np.ix_(idx1, idx2)][rows, cols]
            else:
                values = d[np.ix_(idx1, idx2)].ravel()
            result[(c1, c2)] = np.sort(values)
    return result


def _fingerprint(
    positions: np.ndarray,
    colors: np.ndarray,
) -> dict[tuple[Any, Any], np.ndarray]:
    """Return sorted inner distances grouped by colour pairs."""
    return _fingerprint_from_condensed(
        _condensed_dist(positions), colors, len(positions)
    )


def _fingerprint_ok_from_fp(
    fp_ref: dict[tuple[Any, Any], np.ndarray],
    fp_cur: dict[tuple[Any, Any], np.ndarray],
    delta: float,
) -> bool:
    """Cheap necessary condition based on precomputed sorted distances."""
    if set(fp_ref) != set(fp_cur):
        return False
    threshold = sqrt(2.0) * delta + 1e-12
    for key, values_ref in fp_ref.items():
        values_cur = fp_cur[key]
        if len(values_ref) != len(values_cur):
            return False
        if len(values_ref) == 0:
            continue
        # Both arrays are already sorted in `_fingerprint_from_dist`.
        diff = np.abs(values_ref - values_cur).max()
        if float(diff) > threshold:
            return False
    return True


def _fingerprint_ok(
    ref: np.ndarray,
    cur: np.ndarray,
    ref_colors: np.ndarray,
    cur_colors: np.ndarray,
    delta: float,
    *,
    fp_ref: dict[tuple[Any, Any], np.ndarray] | None = None,
    fp_cur: dict[tuple[Any, Any], np.ndarray] | None = None,
) -> bool:
    """Cheap necessary condition based on sorted inner distances."""
    if fp_ref is None:
        fp_ref = _fingerprint(ref, ref_colors)
    if fp_cur is None:
        fp_cur = _fingerprint(cur, cur_colors)
    return _fingerprint_ok_from_fp(fp_ref, fp_cur, delta)


def _procrustes_l2(
    ref: np.ndarray,
    cur: np.ndarray,
    allow_reflection: bool = False,
) -> float:
    """Return the exact Procrustes L2 residual ``||ref_c - cur_c R^T||``.

    Evaluates the direct Frobenius residual after fitting ``R`` via SVD rather
    than ``||ref_c||^2 + ||cur_c||^2 - 2 sum(s)`` to avoid catastrophic
    cancellation when ``ref`` and ``cur`` are nearly identical.
    """
    if len(ref) == 0:
        return 0.0
    ref_c = ref - ref.mean(axis=0)
    cur_c = cur - cur.mean(axis=0)
    cross = cur_c.T @ ref_c
    u, _, vt = np.linalg.svd(cross)
    rotation = vt.T @ u.T
    if not allow_reflection and np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    return float(np.linalg.norm(ref_c - cur_c @ rotation.T))


def _anchor_index(ref: np.ndarray, ref_colors: np.ndarray) -> int:
    """Choose a deterministic, symmetry-breaking anchor atom."""
    unique, counts = np.unique(ref_colors, return_counts=True)
    rarest = unique[int(np.argmin(counts))]
    candidates = np.flatnonzero(ref_colors == rarest)
    if len(candidates) == 1:
        return int(candidates[0])
    centroid = ref.mean(axis=0)
    distances = np.linalg.norm(ref[candidates] - centroid, axis=1)
    return int(candidates[int(np.argmax(distances))])


def _normalize_normal(vec: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3D vector, got {arr.shape}.")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError(f"{name} must be non-zero.")
    return arr / norm


def _resolve_normal_guard(
    normal_ref: ArrayLike | None,
    normal_cur: ArrayLike | None,
    max_normal_angle: float | None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    if normal_ref is None and normal_cur is None:
        return None
    if normal_ref is None or normal_cur is None:
        raise ValueError(
            "Both normal_ref and normal_cur must be provided together."
        )
    angle = 90.0 if max_normal_angle is None else float(max_normal_angle)
    if not np.isfinite(angle) or not (0.0 <= angle <= 180.0):
        raise ValueError(
            f"max_normal_angle must be in [0, 180], got {max_normal_angle!r}."
        )
    return (
        _normalize_normal(normal_ref, "normal_ref"),
        _normalize_normal(normal_cur, "normal_cur"),
        float(np.cos(np.deg2rad(angle))),
    )


def _normal_orientation_ok(
    rotation: np.ndarray,
    n_ref: np.ndarray,
    n_cur: np.ndarray,
    min_cos: float,
) -> bool:
    return float(np.dot(n_ref, rotation @ n_cur)) >= min_cos - 1e-12


def _triad_frame(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray
) -> np.ndarray | None:
    v1 = p1 - p0
    n1 = float(np.linalg.norm(v1))
    if n1 < 1e-7:
        return None
    e1 = v1 / n1
    v2 = p2 - p0
    e3_raw = np.cross(e1, v2)
    n3 = float(np.linalg.norm(e3_raw))
    if n3 < 1e-6:
        return None
    e3 = e3_raw / n3
    e2 = np.cross(e3, e1)
    return np.column_stack([e1, e2, e3])


def _triad_hungarian_presolve(
    ref: np.ndarray,
    cur: np.ndarray,
    ref_colors: np.ndarray,
    cur_colors: np.ndarray,
    delta: float,
    *,
    allow_reflection: bool,
    d_ref: np.ndarray,
    d_cur: np.ndarray,
    normal_guard: tuple[np.ndarray, np.ndarray, float] | None = None,
    max_triads: int = 4096,
) -> np.ndarray | None:
    """Fast O(n^3) 3-point rigid-frame + Hungarian + Kabsch pre-solver.

    Eliminates combinatorial DFS blow-up on high-symmetry clusters (e.g.
    icosahedral Pt55) by aligning a well-conditioned non-collinear reference
    triad ``(a, b, c)`` to distance-compatible candidate triads and solving
    the remaining assignment per colour block via ``linear_sum_assignment``.
    """
    n = len(ref)
    if n < 3:
        return None
    from scipy.optimize import linear_sum_assignment

    uniq_c, counts_c = np.unique(ref_colors, return_counts=True)
    count_map = {
        c: int(cnt)
        for c, cnt in zip(uniq_c.tolist(), counts_c.tolist(), strict=True)
    }

    a = _anchor_index(ref, ref_colors)
    b_cands = [k for k in range(n) if k != a and float(d_ref[a, k]) > 1e-4]
    if not b_cands:
        return None
    b = min(
        b_cands,
        key=lambda k: (count_map[ref_colors[k]], -float(d_ref[a, k]), k),
    )

    v_ab = ref[b] - ref[a]
    cross_all = np.cross(v_ab[None, :], ref - ref[a])
    areas = np.linalg.norm(cross_all, axis=1)
    areas[a] = 0.0
    areas[b] = 0.0
    max_area = float(np.max(areas))
    if max_area < 1e-5:
        return None
    c_pool = np.flatnonzero(areas >= 0.25 * max_area).tolist()
    c = min(
        c_pool, key=lambda k: (count_map[ref_colors[k]], -float(areas[k]), k)
    )

    frame_ref = _triad_frame(ref[a], ref[b], ref[c])
    if frame_ref is None:
        return None

    threshold = sqrt(2.0) * delta + 1e-12
    d_ab = float(d_ref[a, b])
    d_ac = float(d_ref[a, c])
    d_bc = float(d_ref[b, c])

    color_blocks = [
        (np.flatnonzero(ref_colors == col), np.flatnonzero(cur_colors == col))
        for col in uniq_c
    ]
    a_cands = np.flatnonzero(cur_colors == ref_colors[a])
    b_color_mask = cur_colors == ref_colors[b]
    c_color_mask = cur_colors == ref_colors[c]
    signs = (1.0, -1.0) if allow_reflection else (1.0,)

    tried = 0
    for a_c in a_cands.tolist():
        b_mask = b_color_mask & (np.abs(d_cur[a_c] - d_ab) <= threshold)
        b_mask[a_c] = False
        b_list = np.flatnonzero(b_mask)
        if b_list.size == 0:
            continue
        c_mask_a = c_color_mask & (np.abs(d_cur[a_c] - d_ac) <= threshold)
        c_mask_a[a_c] = False
        if not np.any(c_mask_a):
            continue
        for b_c in b_list.tolist():
            c_mask = c_mask_a & (np.abs(d_cur[b_c] - d_bc) <= threshold)
            c_mask[b_c] = False
            c_list = np.flatnonzero(c_mask)
            if c_list.size == 0:
                continue
            for c_c in c_list.tolist():
                tried += 1
                if tried > max_triads:
                    return None
                frame_cur = _triad_frame(cur[a_c], cur[b_c], cur[c_c])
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
                    cur_aligned = (cur - cur[a_c]) @ rot_init.T + ref[a]
                    perm = np.empty(n, dtype=int)
                    for r_idx, c_idx in color_blocks:
                        if len(r_idx) == 1:
                            perm[r_idx[0]] = int(c_idx[0])
                            continue
                        diff = (
                            ref[r_idx][:, None, :]
                            - cur_aligned[c_idx][None, :, :]
                        )
                        cost = np.einsum("ijk,ijk->ij", diff, diff)
                        r_sol, c_sol = linear_sum_assignment(cost)
                        perm[r_idx[r_sol]] = c_idx[c_sol]
                    res = _result_from_permutation(
                        ref,
                        cur,
                        perm,
                        delta,
                        ambiguous=False,
                        allow_reflection=allow_reflection,
                        normal_guard=normal_guard,
                    )
                    if res.is_valid and (
                        normal_guard is None
                        or _normal_orientation_ok(res.rotation, *normal_guard)
                    ):
                        return perm
    return None


def _match_permutation(
    ref: np.ndarray,
    cur: np.ndarray,
    ref_colors: np.ndarray,
    cur_colors: np.ndarray,
    delta: float,
    *,
    allow_reflection: bool,
    max_branches: int,
    d_ref: np.ndarray | None = None,
    d_cur: np.ndarray | None = None,
    normal_guard: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> np.ndarray | None:
    """Search for a valid permutation using anchors and inner distances."""
    n = len(ref)
    if n != len(cur):
        return None
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        if normal_guard is not None:
            rot1 = _shortest_arc_rotation(normal_guard[1], normal_guard[0])
            if not _normal_orientation_ok(rot1, *normal_guard):
                return None
        return np.array([0], dtype=int)

    if d_ref is None:
        d_ref = _pairwise_dist(ref)
    if d_cur is None:
        d_cur = _pairwise_dist(cur)

    # Try O(n^3) 3-point triad + Hungarian + Kabsch pre-solver before DFS.
    if n >= 3:
        presolved = _triad_hungarian_presolve(
            ref,
            cur,
            ref_colors,
            cur_colors,
            delta,
            allow_reflection=allow_reflection,
            d_ref=d_ref,
            d_cur=d_cur,
            normal_guard=normal_guard,
        )
        if presolved is not None:
            return presolved

    threshold = sqrt(2.0) * delta + 1e-12
    anchor = _anchor_index(ref, ref_colors)

    # Candidate anchors in the current cloud.
    anchor_candidates = np.flatnonzero(cur_colors == ref_colors[anchor])
    if len(anchor_candidates) == 0:
        return None

    branches = [0]
    exhausted = [False]

    assigned_ref_buf = np.empty(n, dtype=np.intp)
    assigned_cur_buf = np.empty(n, dtype=np.intp)

    def search(
        init_ref: int,
        init_cur: int,
        used: np.ndarray,
        candidates: list[list[int]],
        order: list[int],
        depth: int,
    ) -> np.ndarray | None:
        """Depth-first search with an explicit stack and preallocated buffers.

        Visits candidates in exactly the order of the former recursive
        version, so the first valid permutation is the same, but the depth
        is no longer limited by Python's recursion limit and the inner loop
        indexes with NumPy slices instead of converting Python lists.
        """
        cursor = [0] * (len(order) + 1)
        assigned_ref_buf[0] = init_ref
        assigned_cur_buf[0] = init_cur
        assigned_len = 1

        def pop() -> None:
            nonlocal assigned_len
            assigned_len -= 1
            used[assigned_cur_buf[assigned_len]] = False

        d = depth
        while True:
            if exhausted[0]:
                return None
            if d == len(order):
                permutation = np.empty(n, dtype=int)
                permutation[assigned_ref_buf[:assigned_len]] = assigned_cur_buf[
                    :assigned_len
                ]
                result = _result_from_permutation(
                    ref,
                    cur,
                    permutation,
                    delta,
                    ambiguous=False,
                    allow_reflection=allow_reflection,
                    normal_guard=normal_guard,
                )
                if result.is_valid and (
                    normal_guard is None
                    or _normal_orientation_ok(result.rotation, *normal_guard)
                ):
                    return permutation
                d -= 1
                pop()
                continue

            i = order[d]
            cands = candidates[d]
            ref_slice = assigned_ref_buf[:assigned_len]
            cur_slice = assigned_cur_buf[:assigned_len]
            d_ref_i = d_ref[i, ref_slice]
            advanced = False
            while cursor[d] < len(cands):
                j = cands[cursor[d]]
                cursor[d] += 1
                if used[j]:
                    continue
                if np.any(np.abs(d_ref_i - d_cur[j, cur_slice]) > threshold):
                    continue

                branches[0] += 1
                if branches[0] > max_branches:
                    exhausted[0] = True
                    return None

                assigned_ref_buf[assigned_len] = i
                assigned_cur_buf[assigned_len] = j
                assigned_len += 1
                used[j] = True
                # Partial Procrustes pruning once we have four points.
                if assigned_len >= 4:
                    partial_l2 = _procrustes_l2(
                        ref[assigned_ref_buf[:assigned_len]],
                        cur[assigned_cur_buf[:assigned_len]],
                        allow_reflection=allow_reflection,
                    )
                    if partial_l2 > delta + 1e-12:
                        assigned_len -= 1
                        used[j] = False
                        continue
                advanced = True
                break
            if advanced:
                d += 1
                cursor[d] = 0
            elif d == depth:
                return None
            else:
                d -= 1
                pop()

    for anchor_cur in anchor_candidates:
        candidates: list[list[int]] = []
        for i in range(n):
            if i == anchor:
                candidates.append([int(anchor_cur)])
                continue
            mask = (cur_colors == ref_colors[i]) & (
                np.abs(d_cur[anchor_cur] - d_ref[anchor, i]) <= threshold
            )
            cand = np.flatnonzero(mask).tolist()
            if not cand:
                break
            candidates.append(cand)
        if len(candidates) != n:
            continue
        order = [anchor]
        order.extend(
            sorted(
                (k for k in range(n) if k != anchor),
                key=lambda k: (len(candidates[k]), k),
            )
        )
        # Precompute candidates in search order.
        ordered_candidates = [candidates[k] for k in order]
        used = np.zeros(n, dtype=bool)
        used[anchor_cur] = True
        result = search(
            anchor,
            int(anchor_cur),
            used,
            ordered_candidates,
            order,
            1,
        )
        if result is not None:
            return result
        if exhausted[0]:
            break

    if exhausted[0]:
        warnings.warn(
            "ITLEE search exceeded max_branches; returning no match.",
            RuntimeWarning,
            stacklevel=2,
        )
    return None


class ITLEEReference:
    """Cached ITLEE invariants for a reference point cloud.

    Stores the condensed upper-triangle ``pdist`` vector (half the memory of a
    dense ``(n, n)`` matrix) and expands :attr:`d` lazily only when accessed
    or when a candidate passes the sorted colour-pair distance fingerprint and
    enters permutation search.
    """

    __slots__ = (
        "_d_cache",
        "_pdist",
        "colors",
        "fingerprint",
        "n",
        "positions",
        "r_min",
    )

    def __init__(
        self,
        positions: ArrayLike,
        colors: ArrayLike | None = None,
    ) -> None:
        pos_copy = np.array(
            _as_positions(positions, "ref_positions"), dtype=float, copy=True
        )
        pos_copy.setflags(write=False)
        self.positions = pos_copy
        self.n = len(self.positions)
        col_copy = np.array(_as_colors(colors, self.n, "ref_colors"), copy=True)
        col_copy.setflags(write=False)
        self.colors = col_copy
        self._pdist = _condensed_dist(self.positions)
        self._d_cache: np.ndarray | None = None
        self.fingerprint = _fingerprint_from_condensed(
            self._pdist, self.colors, self.n
        )
        self.r_min = _min_positive_pair_distance_from_condensed(self._pdist)

    @property
    def d(self) -> np.ndarray:
        """Full ``(n, n)`` pairwise distance matrix, expanded lazily."""
        if self._d_cache is None:
            if self.n == 0:
                self._d_cache = np.empty((0, 0), dtype=float)
            elif self.n == 1:
                self._d_cache = np.zeros((1, 1), dtype=float)
            else:
                from scipy.spatial.distance import squareform

                self._d_cache = squareform(self._pdist)
        return self._d_cache

    def equiv(
        self,
        cur_positions: ArrayLike,
        delta: float,
        *,
        cur_colors: ArrayLike | None = None,
        allow_reflection: bool = False,
        max_branches: int = 200_000,
        normal_ref: ArrayLike | None = None,
        normal_cur: ArrayLike | None = None,
        max_normal_angle: float | None = None,
    ) -> ITLIEEResult | None:
        """Return the first ITLEE-equivalent mapping to ``cur_positions``."""
        cur = _as_positions(cur_positions, "cur_positions")
        if self.n != len(cur):
            return None
        if not (np.isfinite(delta) and delta > 0):
            raise ValueError("delta must be finite and positive.")
        normal_guard = _resolve_normal_guard(
            normal_ref, normal_cur, max_normal_angle
        )
        cur_colors_arr = _as_colors(cur_colors, len(cur), "cur_colors")
        if not _same_color_multiset(self.colors, cur_colors_arr):
            return None
        if self.n == 0:
            res0 = _result_from_permutation(
                self.positions,
                cur,
                np.array([], dtype=int),
                delta,
                ambiguous=False,
                allow_reflection=allow_reflection,
                normal_guard=normal_guard,
            )
            if normal_guard is not None and not _normal_orientation_ok(
                res0.rotation, *normal_guard
            ):
                return None
            return res0
        pdist_cur = _condensed_dist(cur)
        fp_cur = _fingerprint_from_condensed(pdist_cur, cur_colors_arr, self.n)
        if not _fingerprint_ok_from_fp(self.fingerprint, fp_cur, float(delta)):
            return None
        if self.n == 1:
            d_cur = np.zeros((1, 1), dtype=float)
        else:
            from scipy.spatial.distance import squareform

            d_cur = squareform(pdist_cur)
        permutation = _match_permutation(
            self.positions,
            cur,
            self.colors,
            cur_colors_arr,
            delta,
            allow_reflection=allow_reflection,
            max_branches=max_branches,
            d_ref=self.d,
            d_cur=d_cur,
            normal_guard=normal_guard,
        )
        if permutation is None:
            return None
        r_min = min(
            self.r_min,
            _min_positive_pair_distance_from_condensed(pdist_cur),
        )
        ambiguous = bool(np.isfinite(r_min) and delta >= r_min)
        if ambiguous:
            warnings.warn(
                f"delta={delta:.3f} >= r_min={r_min:.3f}; "
                "the ITLEE result is ambiguous.",
                RuntimeWarning,
                stacklevel=2,
            )
        return _result_from_permutation(
            self.positions,
            cur,
            permutation,
            delta,
            ambiguous=ambiguous,
            allow_reflection=allow_reflection,
            normal_guard=normal_guard,
        )


def itlee_check_permutation(
    ref_positions: ArrayLike,
    cur_positions: ArrayLike,
    permutation: ArrayLike,
    delta: float,
    *,
    ref_colors: ArrayLike | None = None,
    cur_colors: ArrayLike | None = None,
    allow_reflection: bool = False,
    normal_ref: ArrayLike | None = None,
    normal_cur: ArrayLike | None = None,
    max_normal_angle: float | None = None,
) -> ITLIEEResult | None:
    """Validate a known one-to-one mapping with the ITLEE L2 criterion.

    Args:
        ref_positions: Reference point cloud, shape ``(n, 3)``.
        cur_positions: Current point cloud, shape ``(n, 3)``.
        permutation: For each reference atom ``i``, the matching current
            index ``permutation[i]``.
        delta: L2 tolerance (Angstrom).
        ref_colors: Optional colors of the reference cloud.
        cur_colors: Optional colors of the current cloud.
        allow_reflection: Allow improper rotations (O(3) instead of SO(3)).
        normal_ref: Optional outward surface normal of the reference site.
        normal_cur: Optional outward surface normal of the current site.
        max_normal_angle: Maximum allowed angle (degrees, default ``90.0``
            when normals are given) between ``normal_ref`` and
            ``R @ normal_cur`` to prevent 180-degree planar flips.

    Returns:
        An :class:`ITLIEEResult` when the mapping is valid, otherwise
        ``None``.  Only mappings with an L2 residual within ``delta`` are
        returned.
    """
    ref = _as_positions(ref_positions, "ref_positions")
    cur = _as_positions(cur_positions, "cur_positions")
    if len(ref) != len(cur):
        return None
    if not (np.isfinite(delta) and delta > 0):
        raise ValueError("delta must be finite and positive.")
    normal_guard = _resolve_normal_guard(
        normal_ref, normal_cur, max_normal_angle
    )
    perm = np.asarray(permutation, dtype=int).reshape(-1)
    if len(perm) != len(ref):
        raise ValueError("permutation must have the same length as ref.")
    if len(np.unique(perm)) != len(perm):
        return None
    if np.any(perm < 0) or np.any(perm >= len(cur)):
        return None

    ref_colors_arr = _as_colors(ref_colors, len(ref), "ref_colors")
    cur_colors_arr = _as_colors(cur_colors, len(cur), "cur_colors")
    if not np.array_equal(ref_colors_arr, cur_colors_arr[perm]):
        return None

    r_min = min(
        _min_positive_pair_distance(ref),
        _min_positive_pair_distance(cur),
    )
    ambiguous = bool(np.isfinite(r_min) and delta >= r_min)
    if ambiguous:
        warnings.warn(
            f"delta={delta:.3f} >= r_min={r_min:.3f}; "
            "the ITLEE result is ambiguous.",
            RuntimeWarning,
            stacklevel=2,
        )
    result = _result_from_permutation(
        ref,
        cur,
        perm,
        delta,
        ambiguous=ambiguous,
        allow_reflection=allow_reflection,
        normal_guard=normal_guard,
    )
    if not result.is_valid:
        return None
    if normal_guard is not None and not _normal_orientation_ok(
        result.rotation, *normal_guard
    ):
        return None
    return result


def _itlee_rows_batch(
    ref_c: np.ndarray,
    cur_blk: np.ndarray,
    delta: float,
    allow_reflection: bool,
    n_ref: np.ndarray | None = None,
    n_cur_blk: np.ndarray | None = None,
    min_cos: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(valid, rmsd)`` for a batch of aligned candidate clouds."""
    cur_mean = cur_blk.mean(axis=1, keepdims=True)
    cur_c = cur_blk - cur_mean
    cross = np.einsum("mki,kj->mij", cur_c, ref_c)
    u, s, vt = np.linalg.svd(cross)
    rotation = np.swapaxes(vt, 1, 2) @ np.swapaxes(u, 1, 2)
    if not allow_reflection:
        flip = np.linalg.det(rotation) < 0
        if np.any(flip):
            vt_p = vt.copy()
            vt_p[flip, -1, :] *= -1.0
            rotation[flip] = np.swapaxes(vt_p[flip], 1, 2) @ np.swapaxes(
                u[flip], 1, 2
            )
    fitted = np.einsum("mki,mji->mkj", cur_c, rotation)
    distances = np.linalg.norm(ref_c[None] - fitted, axis=-1)
    l2 = np.linalg.norm(distances, axis=1)
    rmsd = np.sqrt(np.mean(distances**2, axis=1))
    valid_dist = l2 <= delta + 1e-12
    if n_ref is not None and n_cur_blk is not None and min_cos is not None:
        rotated_n = np.einsum("mij,mj->mi", rotation, n_cur_blk)
        dots = rotated_n @ n_ref
        ok_n = dots >= min_cos - 1e-12
        retry_idx = np.flatnonzero(valid_dist & (~ok_n))
        for idx in retry_idx.tolist():
            s_row = s[idx]
            s_tol = 1e-8 * max(1.0, float(s_row[0]))
            if cur_blk.shape[1] <= 1 or float(s_row[0]) <= 1e-12:
                # Rank-0: shortest-arc rotation aligns normals exactly.
                ok_n[idx] = min_cos - 1e-12 <= 1.0
            elif float(s_row[1]) <= s_tol:
                # Rank-1 (collinear): closed-form maximum axial alignment.
                e_ref = vt[idx, 0, :]
                e_norm = float(np.linalg.norm(e_ref))
                if e_norm > 1e-12:
                    e_ref = e_ref / e_norm
                    v_cur = rotation[idx] @ n_cur_blk[idx]
                    a = float(np.dot(n_ref, e_ref))
                    b = float(np.dot(v_cur, e_ref))
                    np_ref = float(np.linalg.norm(n_ref - a * e_ref))
                    np_cur = float(np.linalg.norm(v_cur - b * e_ref))
                    c_max = a * b + np_ref * np_cur
                    ok_n[idx] = c_max >= min_cos - 1e-12
            elif allow_reflection:
                # Planar (rank-2) or near-planar (rank-3) under O(3).
                vt_alt = vt[idx].copy()
                vt_alt[-1, :] *= -1.0
                rot_alt = vt_alt.T @ u[idx].T
                if float(np.dot(n_ref, rot_alt @ n_cur_blk[idx])) >= (
                    min_cos - 1e-12
                ):
                    if float(s_row[2]) <= s_tol:
                        ok_n[idx] = True
                    else:
                        d_alt = np.linalg.norm(
                            ref_c - cur_c[idx] @ rot_alt.T, axis=1
                        )
                        if float(np.linalg.norm(d_alt)) <= delta + 1e-12:
                            ok_n[idx] = True
                            rmsd[idx] = float(np.sqrt(np.mean(d_alt**2)))
        return valid_dist & ok_n, rmsd
    return valid_dist, rmsd


def _itlee_rows_rmin_chunk(cur_blk: np.ndarray) -> np.ndarray:
    """Minimum positive pair distance per row in bounded memory.

    For small clouds (``k <= 32``) a memory-capped 4D batch is fast; for
    larger clouds ``scipy.spatial.distance.pdist`` runs row-by-row in C with
    O(k^2 / 2) scratch instead of allocating a ``(chunk, k, k, 3)`` tensor
    (e.g. 703 MB -> <2 MB at ``m=512, k=150``).
    """
    m, k = cur_blk.shape[:2]
    if k < 2:
        return np.full(m, np.inf)
    if k > 32:
        from scipy.spatial.distance import pdist

        out = np.empty(m, dtype=float)
        for r in range(m):
            val = float(pdist(cur_blk[r]).min())
            out[r] = val if val > 1e-12 else 0.0
        return out
    # Cap temporary (sub, k, k, 3) float64 tensor to ~8 MiB.
    sub = max(1, (8 << 20) // (k * k * 24))
    if m <= sub:
        diff = cur_blk[:, :, None, :] - cur_blk[:, None, :, :]
        d = np.linalg.norm(diff, axis=-1)
        d[:, np.arange(k), np.arange(k)] = np.inf
        r_cur = d.reshape(m, -1).min(axis=1)
        return np.where(r_cur > 1e-12, r_cur, 0.0)
    out = np.empty(m, dtype=float)
    diag = np.arange(k)
    for s in range(0, m, sub):
        e = min(s + sub, m)
        blk = cur_blk[s:e]
        diff = blk[:, :, None, :] - blk[:, None, :, :]
        d = np.linalg.norm(diff, axis=-1)
        d[:, diag, diag] = np.inf
        r_cur = d.reshape(e - s, -1).min(axis=1)
        out[s:e] = np.where(r_cur > 1e-12, r_cur, 0.0)
    return out


def itlee_check_rows(
    ref_positions: ArrayLike,
    cur_positions: ArrayLike,
    delta: float,
    *,
    allow_reflection: bool = False,
    workers: int = 1,
    normal_ref: ArrayLike | None = None,
    normal_cur: ArrayLike | None = None,
    max_normal_angle: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised :func:`itlee_check_permutation` for many aligned clouds.

    Row ``r`` of ``cur_positions`` is compared with ``ref_positions`` under
    the identity mapping, exactly as ``itlee_check_permutation(ref,
    cur[r], arange(k), delta)`` would do (colours must be checked by the
    caller).  All rows are fitted in one batched SVD (or chunked across
    threads when ``workers > 1``).

    Args:
        ref_positions: Reference cloud, shape ``(k, 3)``.
        cur_positions: Candidate clouds, shape ``(m, k, 3)``.
        delta: L2 tolerance (Angstrom).
        allow_reflection: Allow improper rotations.
        workers: Worker threads for chunked evaluation (``1`` = serial,
            ``<= 0`` = all CPUs).
        normal_ref: Optional reference outward normal ``(3,)``.
        normal_cur: Optional candidate normal(s), shape ``(3,)`` or ``(m, 3)``.
        max_normal_angle: Maximum allowed angle (degrees, default ``90.0``
            when normals are given) between ``normal_ref`` and
            ``R @ normal_cur``.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``valid`` (bool, ``(m,)``) and
        ``rmsd`` (float, ``(m,)``).
    """
    ref = _as_positions(ref_positions, "ref_positions")
    cur = np.asarray(cur_positions, dtype=float)
    if cur.ndim != 3 or cur.shape[1:] != ref.shape:
        raise ValueError(
            f"cur_positions must have shape (m, {len(ref)}, 3), "
            f"got {cur.shape}."
        )
    if not np.all(np.isfinite(cur)):
        raise ValueError("cur_positions contains NaN or infinite values.")
    if not (np.isfinite(delta) and delta > 0):
        raise ValueError("delta must be finite and positive.")
    m, k = cur.shape[:2]
    n_ref_vec: np.ndarray | None = None
    n_cur_mat: np.ndarray | None = None
    min_cos_val: float | None = None
    if normal_ref is not None or normal_cur is not None:
        if normal_ref is None or normal_cur is None:
            raise ValueError(
                "Both normal_ref and normal_cur must be provided together."
            )
        angle = 90.0 if max_normal_angle is None else float(max_normal_angle)
        if not np.isfinite(angle) or not (0.0 <= angle <= 180.0):
            raise ValueError(
                "max_normal_angle must be in [0, 180], "
                f"got {max_normal_angle!r}."
            )
        n_ref_vec = _normalize_normal(normal_ref, "normal_ref")
        nc_raw = np.asarray(normal_cur, dtype=float)
        if nc_raw.ndim == 1:
            nc_u = _normalize_normal(nc_raw, "normal_cur")
            n_cur_mat = np.broadcast_to(nc_u[None, :], (m, 3)).copy()
        elif nc_raw.shape == (m, 3):
            norms = np.linalg.norm(nc_raw, axis=1, keepdims=True)
            if not np.all(np.isfinite(nc_raw)) or np.any(norms <= 1e-12):
                raise ValueError("normal_cur rows must be finite and non-zero.")
            n_cur_mat = nc_raw / norms
        else:
            raise ValueError(
                f"normal_cur must have shape (3,) or ({m}, 3), "
                f"got {nc_raw.shape}."
            )
        min_cos_val = float(np.cos(np.deg2rad(angle)))

    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    if k == 0:
        if (
            n_ref_vec is not None
            and n_cur_mat is not None
            and min_cos_val is not None
        ):
            ok0 = np.full(m, min_cos_val - 1e-12 <= 1.0, dtype=bool)
            return ok0, np.zeros(m)
        return np.ones(m, dtype=bool), np.zeros(m)

    # Compute batched Procrustes alignment first, then check the ambiguity
    # warning (delta >= r_min) lazily via the exact triangle inequality:
    # r_cur >= r_ref - 2 * sqrt(k) * rmsd, skipping the O(m * k^2) pairwise
    # distance scan for all rows guaranteed to satisfy r_cur > delta.
    r_ref = _min_positive_pair_distance(ref)
    ref_c = ref - ref.mean(axis=0)
    batch_chunk = 1024
    ranges = [(st, min(st + batch_chunk, m)) for st in range(0, m, batch_chunk)]
    if len(ranges) == 1:
        valid, rmsd = _itlee_rows_batch(
            ref_c,
            cur,
            delta,
            allow_reflection,
            n_ref_vec,
            n_cur_mat,
            min_cos_val,
        )
    elif workers != 1:
        from graphatoms.parallel._exec import _thread_executor

        n_workers = None if int(workers) <= 0 else int(workers)
        with _thread_executor(nworkers=n_workers, thread_limit=1) as executor:
            results = executor.map(
                lambda rg: _itlee_rows_batch(
                    ref_c,
                    cur[rg[0] : rg[1]],
                    delta,
                    allow_reflection,
                    n_ref_vec,
                    None if n_cur_mat is None else n_cur_mat[rg[0] : rg[1]],
                    min_cos_val,
                ),
                ranges,
            )
        valid = np.concatenate([r[0] for r in results])
        rmsd = np.concatenate([r[1] for r in results])
    else:
        results = [
            _itlee_rows_batch(
                ref_c,
                cur[st:sp_],
                delta,
                allow_reflection,
                n_ref_vec,
                None if n_cur_mat is None else n_cur_mat[st:sp_],
                min_cos_val,
            )
            for st, sp_ in ranges
        ]
        valid = np.concatenate([r[0] for r in results])
        rmsd = np.concatenate([r[1] for r in results])

    if np.isfinite(r_ref) and delta >= r_ref:
        warnings.warn(
            f"delta={delta:.3f} >= r_min={float(r_ref):.3f}; "
            "the ITLEE result is ambiguous.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif k >= 2:
        if np.isfinite(r_ref):
            gap = float(r_ref) - float(delta)
            suspect_mask = (2.0 * sqrt(float(k)) * rmsd) >= gap - 1e-12
            suspect_idx = np.flatnonzero(suspect_mask)
        else:
            suspect_idx = np.arange(m, dtype=np.intp)
        if suspect_idx.size > 0:
            rmin_chunk = 512
            min_r_cur = float("inf")
            for s0 in range(0, len(suspect_idx), rmin_chunk):
                blk_idx = suspect_idx[s0 : s0 + rmin_chunk]
                r_blk = _itlee_rows_rmin_chunk(cur[blk_idx])
                cur_min = float(np.min(r_blk))
                if cur_min < min_r_cur:
                    min_r_cur = cur_min
            eff_r_min = min(float(r_ref), min_r_cur)
            if np.isfinite(eff_r_min) and delta >= eff_r_min:
                warnings.warn(
                    f"delta={delta:.3f} >= r_min={eff_r_min:.3f}; "
                    "the ITLEE result is ambiguous.",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return valid, rmsd


def itlee_equiv(
    ref_positions: ArrayLike,
    cur_positions: ArrayLike,
    delta: float,
    *,
    ref_colors: ArrayLike | None = None,
    cur_colors: ArrayLike | None = None,
    allow_reflection: bool = False,
    max_branches: int = 200_000,
    normal_ref: ArrayLike | None = None,
    normal_cur: ArrayLike | None = None,
    max_normal_angle: float | None = None,
) -> ITLIEEResult | None:
    """Return the first ITLEE-equivalent mapping between two point clouds.

    The two clouds must have the same number of atoms and the same colour
    multiset.  The search uses a sorted-inner-distance fingerprint as a
    necessary prefilter, then 3-point rigid-frame + Hungarian pre-solving,
    anchor/distance-guided backtracking and orthogonal Procrustes.

    Args:
        ref_positions: Reference point cloud, shape ``(n, 3)``.
        cur_positions: Current point cloud, shape ``(n, 3)``.
        delta: L2 tolerance (Angstrom), following Williams (2024) Eq. (3.5).
        ref_colors: Optional colors of the reference cloud.
        cur_colors: Optional colors of the current cloud.
        allow_reflection: Allow improper rotations (O(3)).
        max_branches: Maximum number of search branches before failing
            closed.
        normal_ref: Optional reference outward normal ``(3,)``.
        normal_cur: Optional current outward normal ``(3,)``.
        max_normal_angle: Maximum allowed angle (degrees, default ``90.0``
            when normals are given) between ``normal_ref`` and
            ``R @ normal_cur`` to prevent 180-degree planar flips.

    Returns:
        An :class:`ITLIEEResult` or ``None``.
    """
    ref = _as_positions(ref_positions, "ref_positions")
    cur = _as_positions(cur_positions, "cur_positions")
    if len(ref) != len(cur):
        return None
    if not (np.isfinite(delta) and delta > 0):
        raise ValueError("delta must be finite and positive.")
    normal_guard = _resolve_normal_guard(
        normal_ref, normal_cur, max_normal_angle
    )

    ref_colors_arr = _as_colors(ref_colors, len(ref), "ref_colors")
    cur_colors_arr = _as_colors(cur_colors, len(cur), "cur_colors")
    if not _same_color_multiset(ref_colors_arr, cur_colors_arr):
        return None

    if len(ref) == 0:
        res0 = _result_from_permutation(
            ref,
            cur,
            np.array([], dtype=int),
            delta,
            ambiguous=False,
            allow_reflection=allow_reflection,
            normal_guard=normal_guard,
        )
        if normal_guard is not None and not _normal_orientation_ok(
            res0.rotation, *normal_guard
        ):
            return None
        return res0

    reference = ITLEEReference(ref, ref_colors_arr)
    return reference.equiv(
        cur,
        delta,
        cur_colors=cur_colors_arr,
        allow_reflection=allow_reflection,
        max_branches=max_branches,
        normal_ref=normal_ref,
        normal_cur=normal_cur,
        max_normal_angle=max_normal_angle,
    )
