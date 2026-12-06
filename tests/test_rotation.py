import numpy as np
import pytest
from ase.build import molecule
from scipy.spatial.transform import Rotation as Rot

from graphatoms.geometry.rotation import kabsch, rotate


def test_rotate_center() -> None:
    points = molecule("C6H6").positions + np.random.random(3)
    center = points.mean(axis=0)
    rotation = Rot.random()

    rotated = rotate(points, rotation, center=[0, 0, 0])
    assert pytest.approx(rotated.mean(axis=0)) != center
    rotated = rotate(points, rotation, center)
    assert pytest.approx(rotated.mean(axis=0)) == center
    # Default center is the geometry center of the points.
    rotated = rotate(points, rotation)
    assert pytest.approx(rotated.mean(axis=0)) == center


def test_rotate_default_is_fresh_random() -> None:
    points = molecule("C6H6").positions
    a, b = rotate(points), rotate(points)
    assert not np.allclose(a, b)


def test_rotate_rejects_non_rotation() -> None:
    with pytest.raises(TypeError):
        rotate(np.zeros((2, 3)), np.eye(3))  # type: ignore[arg-type]


def test_kabsch_roundtrip() -> None:
    B = molecule("C6H6").positions + np.random.random(3)
    R, T = Rot.random(), np.random.random(3)
    A = rotate(B, R) + T

    R0, T0, rmsd = kabsch(A, B)
    assert isinstance(R0, Rot)
    assert pytest.approx(R0.as_matrix()) == R.as_matrix()
    assert pytest.approx(T0) == T
    assert rmsd <= 1e-5
    assert pytest.approx(rotate(B, R0) + T0) == A
    # Origin-based convention, documented in the kabsch docstring.
    t_origin = A.mean(axis=0) - R0.apply(B.mean(axis=0))
    assert pytest.approx(R0.apply(B) + t_origin) == A
