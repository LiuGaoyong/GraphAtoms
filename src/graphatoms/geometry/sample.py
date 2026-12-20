import numpy as np
from functools import lru_cache


@lru_cache(maxsize=16)
def _fibonacci_lattice_cached(n: int) -> np.ndarray:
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
    """The Fibonacci Lattice grid.

    https://pubs.acs.org/doi/suppl/10.1021/acscatal.3c04964/suppl_file/cs3c04964_si_001.pdf
    """
    return _fibonacci_lattice_cached(int(n))


def inverse_3d_sphere_surface_sampling(
    n: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """The 3D Sphere Surface Sampling Based on Inverse Transform.

    Reference:
        https://en.wikipedia.org/wiki/Inverse_transform_sampling
        http://corysimon.github.io/articles/uniformdistn-on-sphere/
        https://niepp.github.io/2021/12/09/uniform-sampling-on-sphere.html

    Args:
        n (int): the number of points for sampling.
        rng (np.random.Generator | int, optional): Random generator or integer
            seed. Defaults to a fresh ``np.random.default_rng()`` so calls are
            thread-safe and never touch global random state.

    Returns:
        np.ndarray: (2n, 3) shape float numpy.ndarray for half sphere
    """
    if rng is None:
        gen = np.random.default_rng()
    elif isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)
    u = gen.uniform(0, 1, size=n)
    v = gen.uniform(0, 1, size=n)
    # inversion method
    phi = v * 2 * np.pi
    cos_theta = 1 - u
    sin_theta = np.sqrt(1 - cos_theta * cos_theta)
    x = np.cos(phi) * sin_theta
    y = np.sin(phi) * sin_theta
    z0, z1 = cos_theta, -cos_theta
    half0 = np.column_stack([x, y, z0])
    half1 = np.column_stack([x, y, z1])
    return np.vstack([half0, half1])
