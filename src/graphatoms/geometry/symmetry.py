"""Crystal symmetry through spglib."""

import warnings
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from graphatoms.geometry.compare import _HasAse, as_atoms

if TYPE_CHECKING:
    import spglib

__all__ = [
    "get_equivalent_atoms",
    "get_point_group_equivalent_atoms",
    "get_symmetry_dataset",
]


def _cell(
    atoms: Atoms,
    *,
    warn_stacklevel: int = 3,
    symprec: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(atoms) == 0:
        raise ValueError("spglib needs at least one atom.")
    cell_arr = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool).reshape(3)
    periodic = pbc & cell_arr.any(axis=1)

    if not pbc.all():
        warnings.warn(
            "spglib treats the cell as fully periodic; for slabs and "
            "clusters the vacuum box limits the symmetry it can find.",
            stacklevel=warn_stacklevel,
        )

    if periodic.any() and not periodic.all():
        # For mixed-PBC slabs/wires (including tilted or zero non-periodic c),
        # orthogonalize non-periodic axes and keep their lengths distinct from
        # periodic lattice lengths so spglib never invents spurious 3D cubic
        # rotations mixing vacuum and periodic directions.
        if np.linalg.matrix_rank(cell_arr[periodic]) < int(periodic.sum()):
            raise ValueError("spglib needs linearly independent periodic axes.")
        from graphatoms.geometry._neighbors_builtin import (
            _ensure_orthogonal_pbc_cell,
        )

        p_vecs = cell_arr[periodic]
        avoid: list[float] = [float(np.linalg.norm(v)) for v in p_vecs]
        if len(p_vecs) == 2:
            avoid.append(float(np.linalg.norm(p_vecs[0] + p_vecs[1])))
            avoid.append(float(np.linalg.norm(p_vecs[0] - p_vecs[1])))
        ortho, shift = _ensure_orthogonal_pbc_cell(
            cell_arr,
            periodic,
            atoms.positions,
            min_vacuum=20.0,
            avoid_lengths=avoid,
            avoid_tol=max(10.0 * float(symprec), 0.5),
            shift_to_box=True,
        )
        work = atoms.copy()
        if np.any(shift != 0.0):
            work.positions = np.asarray(work.positions, dtype=float) + shift
        work.set_cell(ortho, scale_atoms=False)
        return (
            ortho,
            work.get_scaled_positions(wrap=True),
            np.asarray(work.numbers, dtype=int),
        )

    if not periodic.any():
        # Non-periodic molecule/cluster: place inside an ample cubic vacuum box
        # even if the Atoms carries a small bounding cell, so spglib never
        # wraps the molecule across periodic images while preserving full
        # 3D point-group symmetry (including tetrahedral/octahedral groups).
        from graphatoms.geometry._neighbors_builtin import (
            _ensure_orthogonal_pbc_cell,
        )

        ortho, shift = _ensure_orthogonal_pbc_cell(
            np.zeros((3, 3), dtype=float),
            np.zeros(3, dtype=bool),
            atoms.positions,
            min_vacuum=20.0,
            shift_to_box=True,
            cubic_nonperiodic=True,
        )
        work = atoms.copy()
        work.positions = np.asarray(work.positions, dtype=float) + shift
        work.set_cell(ortho, scale_atoms=False)
        return (
            ortho,
            work.get_scaled_positions(wrap=True),
            np.asarray(work.numbers, dtype=int),
        )

    if atoms.cell.rank < 3:
        raise ValueError("spglib needs a full 3D cell.")
    return (
        cell_arr,
        atoms.get_scaled_positions(wrap=True),
        np.asarray(atoms.numbers, dtype=int),
    )


def get_symmetry_dataset(
    obj: Atoms | _HasAse,
    *,
    symprec: float = 1e-3,
    angle_tolerance: float = -1.0,
) -> "spglib.SpglibDataset":
    """Return the spglib symmetry dataset.

    The dataset holds, among others, ``number`` and ``international``
    (space group), ``rotations``/``translations`` (operations) and
    ``equivalent_atoms``.

    Args:
        obj: Structure with a 3D cell (or 1D/2D periodic slab whose
            non-periodic axes are automatically orthogonalized).
        symprec: Distance tolerance in Angstrom.
        angle_tolerance: Angle tolerance in degrees; ``-1`` lets spglib
            choose.

    Raises:
        ValueError: if spglib cannot determine the symmetry.
    """
    import spglib

    dataset = spglib.get_symmetry_dataset(
        _cell(as_atoms(obj), warn_stacklevel=3, symprec=symprec),  # type: ignore[arg-type]
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    if dataset is None:
        raise ValueError(f"spglib failed: {spglib.get_error_message()}")
    return dataset


def get_equivalent_atoms(
    obj: Atoms | _HasAse,
    *,
    symprec: float = 1e-3,
    angle_tolerance: float = -1.0,
) -> np.ndarray:
    """Return a symmetry class label per atom.

    Atoms with equal labels are mapped onto each other by a space group
    operation.  Labels are compact integers ``0..n_classes-1`` ordered by
    the first atom of each class.
    """
    import spglib

    dataset = spglib.get_symmetry_dataset(
        _cell(as_atoms(obj), warn_stacklevel=3, symprec=symprec),  # type: ignore[arg-type]
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    if dataset is None:
        raise ValueError(f"spglib failed: {spglib.get_error_message()}")
    eq = np.asarray(dataset.equivalent_atoms)
    _, first, inv = np.unique(eq, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[inv]


def get_point_group_equivalent_atoms(
    obj: Atoms | _HasAse,
    *,
    symprec: float = 1e-2,
    eigen_tolerance: float = 1e-2,
    allow_reflection: bool = True,
) -> np.ndarray:
    r"""Return point-group symmetry class labels for a non-periodic cluster.

    Handles non-crystallographic symmetries (such as icosahedral :math:`I_h`
    and decahedral :math:`D_{5h}` nanoparticles) that ``spglib`` cannot
    represent on a periodic lattice.  Labels are compact integers
    ``0..n_classes-1`` ordered by the first atom index of each orbit.

    Args:
        obj: Non-periodic structure (``Atoms`` or ``SysGraph``).
        symprec: Cartesian distance tolerance in Angstrom (default ``1e-2``).
        eigen_tolerance: Inertia-tensor eigenvalue tolerance forwarded to
            ``pymatgen.symmetry.analyzer.PointGroupAnalyzer``.
        allow_reflection: If ``False``, retain only proper rotations
            (:math:`\det R > 0`).

    Returns:
        1D ``int64`` array of length ``len(obj)`` mapping each atom to its
        symmetry orbit label.
    """
    atoms = as_atoms(obj)
    n = len(atoms)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)
    tol = float(symprec)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"symprec must be finite > 0, got {symprec!r}.")

    from pymatgen.core.structure import Molecule
    from pymatgen.symmetry.analyzer import PointGroupAnalyzer
    from scipy.spatial import KDTree as SciPyKDTree

    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    positions = np.asarray(atoms.positions, dtype=float)
    mol = Molecule(numbers.tolist(), positions.tolist())
    pga = PointGroupAnalyzer(
        mol,
        tolerance=tol,
        eigen_tolerance=float(eigen_tolerance),
    )
    # Center coordinates at pymatgen's center of mass so point-group matrices
    # act directly on centered coordinates.
    center = np.asarray(pga.centered_mol.cart_coords, dtype=float)
    tree = SciPyKDTree(center)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for op in pga.get_symmetry_operations():
        rot = np.asarray(op.rotation_matrix, dtype=float)
        if not allow_reflection and float(np.linalg.det(rot)) < 0.0:
            continue
        transformed = center @ rot.T
        dists, idx = tree.query(transformed, k=1)
        dists_arr = np.asarray(dists, dtype=float).ravel()
        idx_arr = np.asarray(idx, dtype=np.intp).ravel()
        if float(np.max(dists_arr)) > tol + 1e-9:
            continue
        if len(np.unique(idx_arr)) != n:
            continue
        if not np.array_equal(numbers[idx_arr], numbers):
            continue
        for src_i, dst_i in enumerate(idx_arr.tolist()):
            _union(src_i, dst_i)

    roots = np.asarray([_find(i) for i in range(n)], dtype=np.int64)
    _, first, inv = np.unique(roots, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[inv].astype(np.int64)
