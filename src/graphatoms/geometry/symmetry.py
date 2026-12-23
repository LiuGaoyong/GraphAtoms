"""Crystal symmetry through spglib."""

import warnings
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from graphatoms.geometry.compare import _HasAse, as_atoms

if TYPE_CHECKING:
    import spglib

__all__ = ["get_equivalent_atoms", "get_symmetry_dataset"]


def _cell(
    atoms: Atoms,
    *,
    warn_stacklevel: int = 3,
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
        # orthogonalize non-periodic axes so physically identical slabs keep
        # their full 2D/1D point symmetry inside spglib's 3D cell.
        if np.linalg.matrix_rank(cell_arr[periodic]) < int(periodic.sum()):
            raise ValueError("spglib needs linearly independent periodic axes.")
        from graphatoms.geometry._neighbors_builtin import (
            _orthogonal_periodic_cell,
        )

        ortho = _orthogonal_periodic_cell(cell_arr, periodic)
        pos = np.asarray(atoms.positions, dtype=float)
        for axis in range(3):
            if not periodic[axis]:
                unit = ortho[axis] / max(
                    float(np.linalg.norm(ortho[axis])), 1e-12
                )
                proj = pos @ unit
                span = float(proj.max() - proj.min())
                ortho[axis] = unit * max(span + 20.0, 20.0)
        work = atoms.copy()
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
        _cell(as_atoms(obj), warn_stacklevel=3),  # type: ignore[arg-type]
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
        _cell(as_atoms(obj), warn_stacklevel=3),  # type: ignore[arg-type]
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    if dataset is None:
        raise ValueError(f"spglib failed: {spglib.get_error_message()}")
    eq = np.asarray(dataset.equivalent_atoms)
    _, first, inv = np.unique(eq, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[inv]
