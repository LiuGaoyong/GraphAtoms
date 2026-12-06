from warnings import catch_warnings, filterwarnings

import numpy as np
from numpy import typing as npt
from scipy.spatial.transform import Rotation as Rot


def rotate(
    points: npt.ArrayLike,
    rotation: Rot | None = None,
    center: npt.ArrayLike | None = None,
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

    Returns:
        np.ndarray: The points after rotation.
    """
    if rotation is None:
        rotation = Rot.random()
    if not isinstance(rotation, Rot):
        raise TypeError(
            "Rotation must be an instance of scipy.spatial.transform.Rotation."
        )

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("Points must be an array of 3D points.")

    if center is None:
        center = points.mean(axis=0)
    else:
        center = np.asarray(center, dtype=float)
    if center.ndim != 1 or center.shape[0] != 3:
        raise ValueError("Center must be a 3D vector.")

    return rotation.apply(points - center) + center


def kabsch(
    A: npt.ArrayLike,
    B: npt.ArrayLike,
) -> tuple[Rot, np.ndarray, float]:
    """Find rotation matrix and translation vector for convert A into B.

    This method solves and returns the R & t in
        A = rotate(B, R) + t
        where A & B are Nx3 matrices for point coordinates,
            R is the scipy Rotation object, and
            t is the 3D translation vector.

    Note:
        ``rotate`` rotates around the centroid of B, so ``t`` is the
        centroid shift ``mean(A) - mean(B)``. It is *not* the ``t`` of the
        origin-based convention ``A = R.apply(B) + t``; for that one use
        ``mean(A) - R.apply(mean(B))``.

    See details:
        https://nghiaho.com/?page_id=671
        https://github.com/nghiaho12/rigid_transform_3D
        https://blog.csdn.net/u012836279/article/details/80203170
        https://blog.csdn.net/u012836279/article/details/80351462
    Advanced Methods:
        https://github.com/mammasmias/IterativeRotationsAssignments
        https://pubs.acs.org/doi/10.1021/acs.jcim.2c01187

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            The first item is rotation matrix which is the instance
                instance of scipy.spatial.transform.Rotation.
            The second item is translation vector.
            The third item is the RMSD value.
    """
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("Arrays must be of 2D arrays.")
    if A.shape[-1] != 3 or B.shape[-1] != 3:
        raise ValueError("Array elements must be 3D vectors.")
    assert isinstance(A, np.ndarray) and isinstance(B, np.ndarray)  # noqa: S101 - type narrowing

    # find mean/centroid
    centroid_A: np.ndarray = np.mean(A, axis=0)
    centroid_B: np.ndarray = np.mean(B, axis=0)

    # subtract mean
    # NOTE: doing A -= centroid_A will modifiy input!
    A, B = A - centroid_A, B - centroid_B
    assert np.all(np.abs(np.mean(A, axis=0)) < 1e-5)  # noqa: S101 - internal invariant
    assert np.all(np.abs(np.mean(B, axis=0)) < 1e-5)  # noqa: S101 - internal invariant

    with catch_warnings():
        filterwarnings("ignore", category=UserWarning)
        result = Rot.align_vectors(A, B, weights=None, return_sensitivity=False)
    rotation, rmsd = result[0], float(result[1])
    return rotation, centroid_A - centroid_B, rmsd
