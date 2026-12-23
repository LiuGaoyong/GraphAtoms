"""Zero-copy PBC-aware adsorption site frames and initial pose generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools
from typing import TYPE_CHECKING, Literal
import warnings

import numpy as np
from ase.data import covalent_radii as COV_R

from graphatoms.geometry.sample import antipodal_fibonacci_lattice

if TYPE_CHECKING:
    from graphatoms.geometry.neighbors import MICKDTree, SpatialNeighborIndex
    from graphatoms.system.gas import Gas
    from graphatoms.system.graph import SysGraph

__all__ = [
    "SiteFrame",
    "compute_site_frame",
    "generate_adsorption_poses",
]


@dataclass(frozen=True, slots=True)
class SiteFrame:
    """Right-handed orthonormal local coordinate frame at an adsorption site.

    Attributes:
        center: MIC-unwrapped centroid of the site core atoms ``(3,)``.
        normal: Unit outward surface normal ``(3,)`` pointing into the open
            hemisphere.
        tangent1: First unit tangent vector orthogonal to ``normal`` ``(3,)``.
        tangent2: Second unit tangent vector ``cross(normal, tangent1)``
            ``(3,)``.
        core_radius: Maximum distance from ``center`` to the core atoms (in A).
    """

    center: np.ndarray
    normal: np.ndarray
    tangent1: np.ndarray
    tangent2: np.ndarray
    core_radius: float = 0.0


def _orthonormal_tangents(
    normal: np.ndarray, hint: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Build a right-handed ``(t1, t2)`` basis orthogonal to ``normal``."""
    n_vec = normal / np.linalg.norm(normal)
    t1: np.ndarray | None = None
    if hint is not None:
        proj = hint - float(np.dot(hint, n_vec)) * n_vec
        norm_p = float(np.linalg.norm(proj))
        if norm_p > 1e-6:
            t1 = proj / norm_p
    if t1 is None:
        ref = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(n_vec[0])) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        t1 = np.cross(n_vec, ref)
        t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(n_vec, t1)
    t2 = t2 / np.linalg.norm(t2)
    return t1, t2


def _rotation_aligning(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix mapping unit ``src`` to ``dst``."""
    a = np.asarray(src, dtype=float)
    b = np.asarray(dst, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3, dtype=float)
    a = a / na
    b = b / nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=float)
    if c < -1.0 + 1e-10:
        # 180-degree rotation around any axis perpendicular to a.
        from scipy.spatial.transform import Rotation as Rot

        axis, _ = _orthonormal_tangents(a)
        return Rot.from_rotvec(np.pi * axis).as_matrix()
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    k = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )
    return np.eye(3, dtype=float) + k + (k @ k) * ((1.0 - c) / (s * s))


def _compact_unwrap_core(
    core_pos: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray:
    """Unwrap site-core atoms into the most compact periodic image cluster.

    Independent per-atom ``displacements_mic`` relative to ``core[0]`` flips
    across the Wigner-Seitz boundary (fractional ``+-0.5``) on small 2x2
    slabs under 1e-6 A perturbations. Searching near-tied periodic images
    around ``core[0]`` and picking the minimum-diameter configuration keeps
    ``center`` and ``core_radius`` smooth and physically exact.
    """
    from graphatoms.geometry.neighbors import MICKDTree, displacements_mic

    ref = core_pos[0]
    m = len(core_pos)
    naive = ref + displacements_mic(core_pos - ref, cell, pbc)
    if m <= 2 or m > 8:
        return naive
    # Gather near-tied periodic images for each atom k >= 1 relative to ref.
    d_naive = np.linalg.norm(naive[1:] - ref, axis=1)
    search_cut = float(np.max(d_naive)) + 0.35
    tree = MICKDTree(core_pos[1:], cell=cell, pbc=pbc, cutoff=search_cut)
    _, tgt, dists, disp = tree.query_all_images(
        ref.reshape(1, 3), cutoff=search_cut
    )
    cand_lists: list[list[np.ndarray]] = []
    for k in range(m - 1):
        mask = tgt == k
        if not np.any(mask):
            cand_lists.append([naive[k + 1]])
            continue
        dk = dists[mask]
        d_min = float(np.min(dk))
        near = mask & (dists <= d_min + 0.25)
        imgs = [ref + dv for dv in disp[near]]
        # Cap per-atom candidates to keep Cartesian product tiny.
        if len(imgs) > 4:
            order = np.argsort(dists[near])[:4]
            imgs = [imgs[int(i)] for i in order]
        cand_lists.append(imgs)
    if all(len(c) == 1 for c in cand_lists):
        return np.vstack(
            [ref.reshape(1, 3), *[c[0].reshape(1, 3) for c in cand_lists]]
        )

    best_pts = naive
    best_score = (float("inf"), float("inf"))
    for combo in itertools.product(*cand_lists):
        pts = np.vstack([ref.reshape(1, 3), *[p.reshape(1, 3) for p in combo]])
        diff = pts[:, None, :] - pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        score = (float(np.max(d2)), float(np.sum(d2)))
        if score < best_score:
            best_score = score
            best_pts = pts
    return best_pts


def compute_site_frame(
    sys: SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    *,
    spatial_index: SpatialNeighborIndex | MICKDTree | None = None,
    cutoff: float = 6.0,
    n_samples: int = 256,
) -> SiteFrame:
    """Compute a PBC-safe local coordinate frame for an adsorption site.

    MIC-unwraps ``core_indices`` around the first core atom and estimates the
    outward open-cone normal using a Fibonacci spherical lattice against all
    neighbouring atoms within ``cutoff``.  Numerically safe for 1-core top,
    2-core bridge, 3-core hollow, 4/6-fold hollow, steps and nanoparticles.
    """
    warnings.warn(
        "graphatoms.geometry.compute_site_frame is deprecated; use "
        "adsorption.geometry.compute_site_frame instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    core = np.unique(np.asarray(core_indices, dtype=np.intp).ravel())
    if core.size == 0:
        raise ValueError("core_indices must be non-empty.")
    if int(core[0]) < 0 or int(core[-1]) >= sys.natoms:
        raise IndexError(
            f"core_indices out of bounds for system of size {sys.natoms}."
        )
    if cutoff <= 0.0 or not np.isfinite(cutoff):
        raise ValueError(f"cutoff must be positive, got {cutoff!r}.")

    positions = np.asarray(sys.positions, dtype=float)
    numbers = np.asarray(sys.numbers, dtype=np.int64)
    is_per = bool(sys.is_periodic)
    cell = sys.ase_cell.array if is_per else np.zeros((3, 3), dtype=float)
    pbc = (
        np.asarray(sys.ase_pbc, dtype=bool).reshape(3)
        if is_per
        else np.zeros(3, dtype=bool)
    )

    # MIC-unwrap core atoms into the most compact periodic image cluster so
    # 2x2 slabs at fractional +-0.5 never flip across the Wigner-Seitz face.
    from graphatoms.geometry.neighbors import MICKDTree, SpatialNeighborIndex

    core_pos = positions[core].copy()
    if len(core) > 1 and is_per:
        core_pos = _compact_unwrap_core(core_pos, cell, pbc)

    center = core_pos.mean(axis=0)
    core_radius = (
        float(np.max(np.linalg.norm(core_pos - center, axis=1)))
        if len(core) > 1
        else 0.0
    )

    tree: MICKDTree | None = None
    if (
        isinstance(spatial_index, SpatialNeighborIndex)
        and spatial_index.cutoff >= cutoff
    ):
        tree = spatial_index.tree
    elif (
        isinstance(spatial_index, MICKDTree) and spatial_index.cutoff >= cutoff
    ):
        tree = spatial_index
    if tree is None:
        tree = MICKDTree(
            positions,
            cell=cell if is_per else None,
            pbc=pbc if is_per else False,
            cutoff=float(cutoff),
        )

    _, j_orig, dists, disp = tree.query_all_images(
        center.reshape(1, 3), cutoff=float(cutoff)
    )
    keep = dists > 1e-4
    if np.any(keep):
        v = disp[keep]
        d = dists[keep]
        j_keep = j_orig[keep]
        r_nbr = COV_R[numbers[j_keep]]
        v_hat = v / d[:, None]
        sin_alpha = np.minimum(0.9999, r_nbr / np.maximum(d, 1e-6))
        # When core atoms sit closer to the site centroid than their covalent
        # radius (e.g. a C-C bridge on graphene), capping their obstacle cone
        # prevents an artificial ~90-degree blind belt from masking surrounding
        # surface atoms while still excluding directions along the core bond.
        if len(core) >= 2:
            is_core_hit = np.isin(j_keep, core) & (d <= core_radius + 0.05)
            over_core = is_core_hit & (r_nbr > 0.85 * d)
            if np.any(over_core):
                sin_alpha = np.where(
                    over_core, np.minimum(sin_alpha, 0.5), sin_alpha
                )
        alpha = np.arcsin(sin_alpha)

        dirs = antipodal_fibonacci_lattice(max(64, int(n_samples)))
        # Clearance angle from each candidate to nearest obstacle cone.
        dots = np.clip(dirs @ v_hat.T, -1.0, 1.0)
        ang = np.arccos(dots) - alpha[None, :]
        clearance = np.min(ang, axis=1)
        best_val = float(np.max(clearance))
        # Restrict averaging to one connected spherical cap around best_dir so
        # symmetric 2D sheets (graphene, 1-layer slabs) never average +z and
        # -z caps into an in-plane vector; break exact +-z ties toward +z.
        best_candidates = np.flatnonzero(clearance >= best_val - 1e-6)
        best_idx = int(
            best_candidates[np.argmax(dirs[best_candidates, 2])]
            if best_candidates.size > 1
            else np.argmax(clearance)
        )
        best_dir = dirs[best_idx]
        top = (clearance >= best_val - 0.08) & ((dirs @ best_dir) > 0.5)
        mean_dir = dirs[top].mean(axis=0)
        norm_m = float(np.linalg.norm(mean_dir))
        normal = mean_dir / norm_m if norm_m > 1e-06 else best_dir.copy()
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=float)

    hint = core_pos[1] - core_pos[0] if len(core) >= 2 else None
    t1, t2 = _orthonormal_tangents(normal, hint=hint)
    return SiteFrame(
        center=center,
        normal=normal,
        tangent1=t1,
        tangent2=t2,
        core_radius=core_radius,
    )


def _gas_molecular_axes(
    pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return principal axes ``(e1, e2, e3)`` and singular values ``s``."""
    centered = pos - pos.mean(axis=0)
    if len(pos) <= 1:
        return (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.zeros(3),
        )
    _, s, vt = np.linalg.svd(centered, full_matrices=True)
    e1, e2, e3 = vt[0], vt[1], vt[2]
    if float(np.dot(np.cross(e1, e2), e3)) < 0.0:
        e3 = -e3
    s_pad = np.zeros(3, dtype=float)
    s_pad[: len(s)] = s
    return e1, e2, e3, s_pad


def generate_adsorption_poses(
    sys: SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    gas: Gas,
    *,
    max_poses: int | None = None,
    spatial_index: SpatialNeighborIndex | None = None,
    anchor_mode: Literal["auto", "com"] | Sequence[int] = "auto",
    height_scale: float = 1.0,
    clash_scale: float = 0.75,
    n_azimuth: int = 6,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Generate collision-free adsorbate coordinates ``(K, n_gas, 3)``.

    Never copies the full substrate ``Atoms`` or ``SysGraph``.  Positions are
    constructed in the local :class:`SiteFrame` and filtered for steric clashes
    through :class:`SpatialNeighborIndex`.

    Args:
        sys: Target substrate ``SysGraph``.
        core_indices: Atom indices forming the adsorption site core.
        gas: Adsorbate :class:`Gas` molecule.
        max_poses: Optional cap on the number of returned poses.
        spatial_index: Optional prebuilt :class:`SpatialNeighborIndex` for
            ``sys``.
        anchor_mode: Passed to :meth:`Gas.get_anchor_candidates`.
        height_scale: Multiplier on the covalent bond height (default ``1.0``).
        clash_scale: Steric-clash threshold fraction of covalent radii sum
            (default ``0.75``).
        n_azimuth: Azimuthal rotations around the site normal for
            asymmetric/multi-atom orientations (default ``6``).
        rng: Optional ``np.random.Generator`` or integer seed for deterministic
            subsampling when ``max_poses`` is smaller than candidate count.

    Returns:
        ``(K, n_gas, 3)`` ``float64`` array of collision-free adsorbate
        coordinates.
    """
    warnings.warn(
        "graphatoms.geometry.generate_adsorption_poses is deprecated; use "
        "adsorption.generate.generate_adsorption_poses instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    n_gas = gas.natoms
    if n_gas == 0:
        return np.empty((0, 0, 3), dtype=float)
    if max_poses is not None and int(max_poses) <= 0:
        return np.empty((0, n_gas, 3), dtype=float)

    from scipy.spatial.transform import Rotation as Rot

    from graphatoms.geometry.neighbors import SpatialNeighborIndex

    core = np.unique(np.asarray(core_indices, dtype=np.intp).ravel())
    if spatial_index is None:
        spatial_index = SpatialNeighborIndex.from_sysgraph(sys, max_cutoff=6.0)
    frame = compute_site_frame(sys, core, spatial_index=spatial_index)

    core_r_mean = float(np.mean(COV_R[sys.numbers[core]]))
    g_nums = np.asarray(gas.numbers, dtype=np.int64)
    g_pos = np.asarray(gas._unwrapped_positions, dtype=float)
    g_com = g_pos.mean(axis=0)
    e1, _, e3, _ = _gas_molecular_axes(g_pos)
    is_linear = gas.geometry_type == "linear"
    max_oop = float(np.max(np.abs((g_pos - g_com) @ e3))) if n_gas >= 3 else 0.0
    is_planar = n_gas >= 3 and not is_linear and max_oop <= 0.10

    anchors = gas.get_anchor_candidates(mode=anchor_mode)
    az_steps = max(1, int(n_azimuth))
    az_angles = np.linspace(0.0, 2.0 * np.pi, az_steps, endpoint=False)

    def _safe_height(r_ads: float) -> float:
        r_bond = (core_r_mean + r_ads) * float(height_scale)
        h_min = max(0.8, 0.5 * r_bond)
        h_sq = r_bond * r_bond - frame.core_radius * frame.core_radius
        return float(np.sqrt(max(h_min * h_min, h_sq)))

    candidates: list[np.ndarray] = []
    for anc in anchors:
        if len(anc) == 0:
            # COM / molecular-plane placement (side-on linear / flat planar).
            r_ads = float(np.mean(COV_R[g_nums]))
            h = _safe_height(r_ads)
            local = g_pos - g_com
            if is_linear or is_planar:
                # Align normal axis e3 with site normal so molecule lies flat.
                rot0 = _rotation_aligning(e3, frame.normal)
                base = local @ rot0.T
            else:
                # Align smallest-spread principal axis e3 with site normal so
                # orientation is independent of input lab-frame rotation.
                rot0 = _rotation_aligning(e3, frame.normal)
                base = local @ rot0.T
            angles = [0.0] if n_gas == 1 else az_angles.tolist()
            for theta in angles:
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                pose = base @ rz.T + (frame.center + h * frame.normal)
                candidates.append(pose)
        elif len(anc) == 1:
            idx = anc[0]
            r_ads = float(COV_R[g_nums[idx]])
            h = _safe_height(r_ads)
            local = g_pos - g_pos[idx]
            if n_gas == 1:
                candidates.append(
                    (frame.center + h * frame.normal).reshape(1, 3)
                )
                continue
            # Outward molecular vector pointing away from anchor into the rest
            # of the molecule (so anchor points down toward the surface).
            others = np.delete(local, idx, axis=0)
            outward = others.mean(axis=0)
            if float(np.linalg.norm(outward)) < 1e-6:
                outward = e3 if (is_linear or is_planar) else e1
            rot0 = _rotation_aligning(outward, frame.normal)
            base = local @ rot0.T
            # Skip azimuth sweep only when a linear molecule is actually
            # upright (molecular axis parallel to site normal); center-anchored
            # linear species such as CO2-C lie flat and need azimuthal scans.
            axis_aligned = (
                is_linear and abs(float(np.dot(rot0 @ e1, frame.normal))) > 0.99
            )
            angles = [0.0] if axis_aligned else az_angles.tolist()
            for theta in angles:
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                pose = base @ rz.T + (frame.center + h * frame.normal)
                candidates.append(pose)
        else:
            # Bidentate / multidentate placement using all anchor atoms:
            # center on anchor centroid and align the anchor plane normal with
            # the surface normal (so len(anc) >= 3 anchors lie coplanar).
            anc_idx = list(anc)
            anc_pos = g_pos[anc_idx]
            mid = anc_pos.mean(axis=0)
            local = g_pos - mid
            if len(anc_idx) == 2:
                bond_vec = anc_pos[1] - anc_pos[0]
                if float(np.linalg.norm(bond_vec)) < 1e-6:
                    continue
                mx = bond_vec / np.linalg.norm(bond_vec)
                out_raw = local.mean(axis=0)
                out_proj = out_raw - float(np.dot(out_raw, mx)) * mx
                if float(np.linalg.norm(out_proj)) < 1e-6:
                    out_proj = e3 - float(np.dot(e3, mx)) * mx
                if float(np.linalg.norm(out_proj)) < 1e-6:
                    out_proj, _ = _orthonormal_tangents(mx)
                mz = out_proj / np.linalg.norm(out_proj)
            else:
                anc_centered = anc_pos - mid
                _, _, vt_anc = np.linalg.svd(anc_centered, full_matrices=True)
                mz = vt_anc[2]
                out_vec = local.mean(axis=0)
                if float(np.dot(out_vec, mz)) < -1e-6 or (
                    abs(float(np.dot(out_vec, mz))) <= 1e-6
                    and float(np.dot(e3, mz)) < 0.0
                ):
                    mz = -mz
                mx_raw = (
                    anc_centered[0] - float(np.dot(anc_centered[0], mz)) * mz
                )
                if float(np.linalg.norm(mx_raw)) < 1e-6:
                    mx, _ = _orthonormal_tangents(mz)
                else:
                    mx = mx_raw / np.linalg.norm(mx_raw)
            my = np.cross(mz, mx)
            m_basis = np.column_stack([mx, my, mz])
            r_ads = float(np.mean(COV_R[g_nums[anc_idx]]))
            h = _safe_height(r_ads)
            for theta in az_angles.tolist():
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                t1 = rz @ frame.tangent1
                t2 = rz @ frame.tangent2
                s_basis = np.column_stack([t1, t2, frame.normal])
                rot_mat = s_basis @ m_basis.T
                pose = local @ rot_mat.T + (frame.center + h * frame.normal)
                candidates.append(pose)

    # Filter substrate clashes, periodic self-image clashes, and symmetric
    # duplicate poses.
    is_per = bool(sys.is_periodic)
    cell_arr = sys.ase_cell.array if is_per else np.zeros((3, 3), dtype=float)
    pbc_arr = (
        np.asarray(sys.ase_pbc, dtype=bool).reshape(3)
        if is_per
        else np.zeros(3, dtype=bool)
    )
    g_rad = COV_R[g_nums]
    max_self_cut = 2.0 * float(np.max(g_rad)) * float(clash_scale)

    def _has_periodic_self_clash(pose: np.ndarray) -> bool:
        if not is_per or max_self_cut <= 0.0:
            return False
        from graphatoms.geometry.neighbors import MICKDTree

        ptree = MICKDTree(pose, cell=cell_arr, pbc=pbc_arr, cutoff=max_self_cut)
        si, sj, sd, sdisp = ptree.query_all_images(pose, cutoff=max_self_cut)
        if si.size == 0:
            return False
        # Exclude zero-shift intramolecular pairs (disp == pose[j] - pose[i]).
        direct = pose[sj] - pose[si]
        is_image = np.linalg.norm(sdisp - direct, axis=1) > 1e-4
        if not np.any(is_image):
            return False
        thresh = (g_rad[si[is_image]] + g_rad[sj[is_image]]) * float(
            clash_scale
        )
        return bool(np.any(sd[is_image] < thresh))

    # Symmetry-aware pose key: sort coordinates within each element species.
    elem_groups = [
        np.flatnonzero(g_nums == z) for z in np.unique(g_nums).tolist()
    ]

    def _pose_canonical(pose: np.ndarray) -> np.ndarray:
        parts = []
        for idx_g in elem_groups:
            pts = pose[idx_g]
            if len(pts) > 1:
                order = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))
                pts = pts[order]
            parts.append(pts)
        return np.vstack(parts)

    valid: list[np.ndarray] = []
    valid_canon: list[np.ndarray] = []
    for pose in candidates:
        if spatial_index.has_steric_clash(
            pose, g_nums, scale=float(clash_scale)
        ):
            continue
        if _has_periodic_self_clash(pose):
            continue
        canon = _pose_canonical(pose)
        if any(
            float(np.max(np.abs(canon - prev))) < 1e-3 for prev in valid_canon
        ):
            continue
        valid.append(pose)
        valid_canon.append(canon)

    if not valid:
        return np.empty((0, n_gas, 3), dtype=float)

    if max_poses is not None and len(valid) > int(max_poses):
        gen = (
            rng
            if isinstance(rng, np.random.Generator)
            else np.random.default_rng(rng)
        )
        pick = np.sort(
            gen.choice(len(valid), size=int(max_poses), replace=False)
        )
        valid = [valid[int(i)] for i in pick.tolist()]

    return np.asarray(valid, dtype=float)
