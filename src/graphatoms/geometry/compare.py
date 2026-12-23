"""Geometric structure equivalence through ASE and pymatgen.

These checks compare 3D structures directly, without a bond graph, so they
complement the graph and ITLEE checks in :class:`graphatoms.system.SysGraph`.

* :func:`ase_equivalent` wraps ``ase.utils.structure_comparator.
  SymmetryEquivalenceCheck`` (periodic cells; uses spglib).
* :func:`pymatgen_equivalent` wraps ``StructureMatcher`` for periodic
  systems and ``HungarianOrderMatcher`` (no openbabel needed) for molecules
  and clusters.

Slabs with ``pbc=(True, True, False)`` are normalized onto an orthogonal
vacuum axis when their non-periodic axis is missing (zero vector) and compared
as fully periodic cells (vacuum heights must still agree unless
``scale=True``/``scale_volume=True``). Note that :func:`pymatgen_equivalent`
defaults to ``scale=True`` (isotropic volume rescaling), matching pymatgen's
``StructureMatcher`` default; pass ``scale=False`` for strict lattice-constant
comparison.
"""

from typing import Protocol

import numpy as np
from ase import Atoms

__all__ = ["as_atoms", "ase_equivalent", "pymatgen_equivalent"]


class _HasAse(Protocol):
    def to_ase(self, *args, **kwargs) -> Atoms: ...


def as_atoms(obj: Atoms | _HasAse) -> Atoms:
    """Return an ``ase.Atoms`` copy of ``obj`` without calculator."""
    if isinstance(obj, Atoms):
        atoms = obj.copy()
    elif hasattr(obj, "to_ase"):
        atoms = obj.to_ase()
    else:
        raise TypeError(
            f"Expected ase.Atoms or an object with to_ase(), got {type(obj)}."
        )
    atoms.calc = None
    return atoms


def _same_composition(a: Atoms, b: Atoms) -> bool:
    return len(a) == len(b) and np.array_equal(
        np.sort(a.numbers), np.sort(b.numbers)
    )


def _full_pbc(atoms: Atoms) -> Atoms:
    if not atoms.pbc.any():
        raise ValueError("A periodic comparison needs at least one PBC axis.")
    cell_arr = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool).reshape(3)
    periodic = pbc & cell_arr.any(axis=1)
    if not periodic.any():
        raise ValueError(
            "Periodic comparison requires non-zero cell vectors along "
            "periodic axes."
        )
    if np.linalg.matrix_rank(cell_arr[periodic]) < int(periodic.sum()):
        raise ValueError("Periodic cell vectors are linearly dependent.")
    out = atoms.copy()
    if out.cell.rank < 3:
        from graphatoms.geometry._neighbors_builtin import (
            _orthogonal_periodic_cell,
        )

        ortho = _orthogonal_periodic_cell(cell_arr, periodic)
        pos = np.asarray(out.positions, dtype=float)
        for axis in range(3):
            if not periodic[axis]:
                unit = ortho[axis] / max(
                    float(np.linalg.norm(ortho[axis])), 1e-12
                )
                proj = pos @ unit if len(pos) else np.zeros(1)
                span = float(proj.max() - proj.min()) if len(pos) else 0.0
                ortho[axis] = unit * max(span + 20.0, 20.0)
        out.set_cell(ortho, scale_atoms=False)
    out.pbc = True
    return out


def ase_equivalent(
    a: Atoms | _HasAse,
    b: Atoms | _HasAse,
    *,
    angle_tol: float = 1.0,
    ltol: float = 0.05,
    stol: float = 0.05,
    vol_tol: float = 0.1,
    scale_volume: bool = False,
    to_primitive: bool = False,
) -> bool:
    """Whether two periodic structures are symmetry equivalent (ASE).

    Args:
        a: First structure; needs a periodic cell.
        b: Second structure; needs a periodic cell.
        angle_tol: Cell angle tolerance in degrees.
        ltol: Relative cell length tolerance.
        stol: Site tolerance, relative to the average atomic distance.
        vol_tol: Relative volume tolerance.
        scale_volume: Scale both cells to the same volume first.
        to_primitive: Reduce both cells to primitive cells first.
    """
    from ase.utils.structure_comparator import SymmetryEquivalenceCheck

    x, y = as_atoms(a), as_atoms(b)
    if not _same_composition(x, y):
        return False
    px, py = _full_pbc(x), _full_pbc(y)
    if len(px) == 0:
        return True
    check = SymmetryEquivalenceCheck(
        angle_tol=angle_tol,
        ltol=ltol,
        stol=stol,
        vol_tol=vol_tol,
        scale_volume=scale_volume,
        to_primitive=to_primitive,
    )
    return bool(check.compare(px, py))


def pymatgen_equivalent(
    a: Atoms | _HasAse,
    b: Atoms | _HasAse,
    *,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    primitive_cell: bool = True,
    scale: bool = True,
    attempt_supercell: bool = False,
    rmsd_tol: float = 0.1,
) -> bool:
    """Whether two structures are equivalent according to pymatgen.

    Periodic inputs use ``StructureMatcher.fit`` with ``ltol``, ``stol``,
    ``angle_tol``, ``primitive_cell``, ``scale`` and ``attempt_supercell``.
    Non-periodic inputs use ``HungarianOrderMatcher`` and accept the pair
    when the RMSD after the optimal permutation and rotation is at most
    ``rmsd_tol`` Angstrom.

    Raises:
        ValueError: if one input is periodic and the other is not.
    """
    from pymatgen.io.ase import AseAtomsAdaptor

    x, y = as_atoms(a), as_atoms(b)
    if bool(x.pbc.any()) != bool(y.pbc.any()):
        raise ValueError("Cannot compare a periodic and a non-periodic system.")
    if not _same_composition(x, y):
        return False
    if x.pbc.any():
        px, py = _full_pbc(x), _full_pbc(y)
        if len(px) == 0:
            return True
        from pymatgen.analysis.structure_matcher import StructureMatcher

        matcher = StructureMatcher(
            ltol=ltol,
            stol=stol,
            angle_tol=angle_tol,
            primitive_cell=primitive_cell,
            scale=scale,
            attempt_supercell=attempt_supercell,
        )
        return bool(
            matcher.fit(
                AseAtomsAdaptor.get_structure(px),  # type: ignore
                AseAtomsAdaptor.get_structure(py),  # type: ignore
            )
        )
    if len(x) == 0:
        return True
    from pymatgen.analysis.molecule_matcher import HungarianOrderMatcher

    matcher = HungarianOrderMatcher(
        AseAtomsAdaptor.get_molecule(x)  # type: ignore
    )
    *_, rmsd = matcher.fit(AseAtomsAdaptor.get_molecule(y))  # type: ignore
    return bool(rmsd <= rmsd_tol)
