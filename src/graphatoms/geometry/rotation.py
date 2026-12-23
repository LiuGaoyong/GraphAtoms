import numpy as np
from numpy import typing as npt
from scipy.spatial.transform import Rotation as Rot

__all__ = ["kabsch", "rotate"]


def rotate(
    points: npt.ArrayLike,
    rotation: Rot | None = None,
    center: npt.ArrayLike | None = None,
    *,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Rotate 3D points by the provided rotation around a given center.

    Default rotation center is the geometry center of the given points.

    Args:
        points (npt.ArrayLike): The 3D points to rotate.
        rotation (Rot, optional): The rotation. Defaults to None, which
            draws a new uniformly random rotation on every call.
        center (npt.ArrayLike, optional): The center of the rotation.
            Defaults to None which means that rotation will take
            place around the geometry center of input points.
        rng (np.random.Generator | int, optional): Random generator or integer
            seed used when ``rotation`` is None for reproducible rotations.

    Returns:
        np.ndarray: The points after rotation.
    """
    if rotation is None:
        if rng is None:
            rotation = Rot.random()
        else:
            gen = (
                rng
                if isinstance(rng, np.random.Generator)
                else np.random.default_rng(rng)
            )
            # Normalized 4D isotropic Gaussian gives exact Haar-uniform SO(3).
            q = gen.normal(size=4)
            while float(np.dot(q, q)) < 1e-12:
                q = gen.normal(size=4)
            rotation = Rot.from_quat(q / np.linalg.norm(q))
    if not isinstance(rotation, Rot):
        raise TypeError(
            "Rotation must be an instance of scipy.spatial.transform.Rotation."
        )

    points_arr = np.asarray(points, dtype=float)
    if points_arr.ndim != 2 or points_arr.shape[-1] != 3:
        raise ValueError("Points must be an array of 3D points.")

    if center is not None:
        center_arr = np.asarray(center, dtype=float)
        if center_arr.ndim != 1 or center_arr.shape[0] != 3:
            raise ValueError("Center must be a 3D vector.")
    elif len(points_arr) == 0:
        return points_arr.copy()
    else:
        center_arr = points_arr.mean(axis=0)

    if len(points_arr) == 0:
        return points_arr.copy()

    return rotation.apply(points_arr - center_arr) + center_arr


def kabsch(
    A: npt.ArrayLike,
    B: npt.ArrayLike,
) -> tuple[Rot, np.ndarray, float]:
    """Find optimal proper rotation and translation aligning ``B`` onto ``A``.

    Solves ``min_{R in SO(3)} ||A - (rotate(B, R) + t)||_F`` and returns
    ``(R, t, rmsd)`` where:

    - ``A ~= rotate(B, R) + t`` (with ``rotate`` centered on ``mean(B)``),
    - ``t = mean(A) - mean(B)`` (for the origin-based convention
      ``A = R.apply(B) + t_origin``, use ``mean(A) - R.apply(mean(B))``),
    - ``rmsd = sqrt(mean_i ||a_i - (R (b_i - mean(B)) + mean(A))||^2)`` in
      the same length units as ``A`` and ``B`` (``0.0`` for empty arrays).

    Args:
        A: Target coordinates of shape ``(N, 3)``.
        B: Source coordinates of shape ``(N, 3)``.

    Returns:
        Tuple ``(rotation, translation, rmsd)``.
    """
    A_arr, B_arr = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A_arr.ndim != 2 or B_arr.ndim != 2:
        raise ValueError("Arrays must be 2D arrays.")
    if A_arr.shape[-1] != 3 or B_arr.shape[-1] != 3:
        raise ValueError("Array elements must be 3D vectors.")
    if A_arr.shape != B_arr.shape:
        raise ValueError(
            f"Input point clouds must have the same shape; "
            f"got {A_arr.shape} and {B_arr.shape}."
        )
    if len(A_arr) == 0:
        return Rot.identity(), np.zeros(3, dtype=float), 0.0

    centroid_A = np.mean(A_arr, axis=0)
    centroid_B = np.mean(B_arr, axis=0)
    A_c = A_arr - centroid_A
    B_c = B_arr - centroid_B

    # Solve min ||A_c - B_c R^T||_F over proper rotations R in SO(3) via SVD
    # directly, avoiding SciPy's align_vectors warning/catch_warnings path.
    u, _, vt = np.linalg.svd(B_c.T @ A_c)
    rot_mat = vt.T @ u.T
    if np.linalg.det(rot_mat) < 0:
        vt[-1, :] *= -1.0
        rot_mat = vt.T @ u.T
    rotation = Rot.from_matrix(rot_mat)
    residual = A_c - B_c @ rot_mat.T
    rmsd = float(np.sqrt(np.mean(np.einsum("ij,ij->i", residual, residual))))
    return rotation, centroid_A - centroid_B, rmsd
