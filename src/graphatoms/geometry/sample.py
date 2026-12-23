from functools import lru_cache

import numpy as np

__all__ = [
    "antipodal_fibonacci_lattice",
    "fibonacci_lattice",
    "inverse_3d_sphere_surface_sampling",
]


@lru_cache(maxsize=16)
def _fibonacci_lattice_cached(n: int) -> np.ndarray:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}.")
    if n == 0:
        empty = np.empty((0, 3), dtype=float)
        empty.setflags(write=False)
        return empty
    arange = np.arange(n)
    a = 2 * arange + 1
    theta = np.arccos(1 - a / n)
    psi = (1 + np.sqrt(5)) / 2 * a * np.pi
    result = np.column_stack(
        [
            np.sin(theta) * np.cos(psi),
            np.sin(theta) * np.sin(psi),
            np.cos(theta),
        ]
    )
    result.setflags(write=False)
    return result


def fibonacci_lattice(n: int) -> np.ndarray:
    """Return ``n`` quasi-uniform unit vectors on the sphere (Fibonacci grid).

    https://pubs.acs.org/doi/suppl/10.1021/acscatal.3c04964/suppl_file/cs3c04964_si_001.pdf
    """
    return _fibonacci_lattice_cached(int(n))


@lru_cache(maxsize=16)
def _antipodal_fibonacci_cached(n: int) -> np.ndarray:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}.")
    if n == 0:
        empty = np.empty((0, 3), dtype=float)
        empty.setflags(write=False)
        return empty
    half = (n + 1) // 2
    # Place `half` Fibonacci points in the upper hemisphere (z in (0, 1]) and
    # pair them with their exact antipodes -u so the quadrature is strictly
    # inversion-symmetric (u in S <=> -u in S).
    idx = np.arange(half, dtype=float)
    z = 1.0 - (idx + 0.5) / half
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    phi = golden_angle * idx
    upper = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    result = np.vstack([upper, -upper])
    result.setflags(write=False)
    return result


def antipodal_fibonacci_lattice(n: int) -> np.ndarray:
    """Return an inversion-symmetric (antipodal) Fibonacci sphere grid.

    For every unit vector ``u`` in the returned grid, ``-u`` is also present
    (length ``2 * ceil(n / 2)``), preserving inversion symmetry on
    centrosymmetric crystals such as diamond Si.
    """
    return _antipodal_fibonacci_cached(int(n))


def inverse_3d_sphere_surface_sampling(
    n: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Sample ``2 * n`` independent uniform unit vectors on the 3D sphere.

    Reference:
        https://en.wikipedia.org/wiki/Inverse_transform_sampling
        http://corysimon.github.io/articles/uniformdistn-on-sphere/

    Args:
        n: Half the number of points to sample (must be ``>= 0``).
        rng: Random generator or integer seed. Defaults to a fresh
            ``np.random.default_rng()`` so calls are thread-safe and never
            touch global random state.

    Returns:
        ``(2 * n, 3)`` ``float64`` array of i.i.d. uniform unit vectors on
        the unit sphere :math:`S^2`.
    """
    n_int = int(n)
    if n_int < 0:
        raise ValueError(f"n must be non-negative, got {n}.")
    if n_int == 0:
        return np.empty((0, 3), dtype=float)
    if rng is None:
        gen = np.random.default_rng()
    elif isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)
    total = 2 * n_int
    cos_theta = gen.uniform(-1.0, 1.0, size=total)
    phi = gen.uniform(0.0, 2.0 * np.pi, size=total)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))
    return np.column_stack(
        [np.cos(phi) * sin_theta, np.sin(phi) * sin_theta, cos_theta]
    )
