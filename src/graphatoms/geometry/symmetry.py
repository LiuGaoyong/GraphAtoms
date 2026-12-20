"""Crystal symmetry through spglib."""

import warnings
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from graphatoms.geometry.compare import _HasAse, as_atoms

if TYPE_CHECKING:
    import spglib

__all__ = ["get_equivalent_atoms", "get_symmetry_dataset"]


def _cell(atoms: Atoms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not atoms.pbc.all():
        warnings.warn(
            "spglib treats the cell as fully periodic; for slabs and "
            "clusters the vacuum box limits the symmetry it can find.",
            stacklevel=3,
        )
    if atoms.cell.rank < 3:
        raise ValueError("spglib needs a full 3D cell.")
    return (
        np.asarray(atoms.cell.array, dtype=float),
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
        obj: Structure with a 3D cell.
        symprec: Distance tolerance in Angstrom.
        angle_tolerance: Angle tolerance in degrees; ``-1`` lets spglib
            choose.

    Raises:
        ValueError: if spglib cannot determine the symmetry.
    """
    import spglib

    dataset = spglib.get_symmetry_dataset(
        _cell(as_atoms(obj)),  # type: ignore[arg-type]  # spglib stub is narrow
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
    eq = np.asarray(
        get_symmetry_dataset(
            obj, symprec=symprec, angle_tolerance=angle_tolerance
        ).equivalent_atoms
    )
    _, first, inv = np.unique(eq, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[inv]
