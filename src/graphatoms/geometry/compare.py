"""Geometric structure equivalence through ASE and pymatgen.

These checks compare 3D structures directly, without a bond graph, so they
complement the graph and ITLEE checks in :class:`graphatoms.system.SysGraph`.

* :func:`ase_equivalent` wraps ``ase.utils.structure_comparator.
  SymmetryEquivalenceCheck`` (periodic cells; uses spglib).
* :func:`pymatgen_equivalent` wraps ``StructureMatcher`` for periodic
  systems and ``HungarianOrderMatcher`` (no openbabel needed) for molecules
  and clusters.

Slabs with ``pbc=(True, True, False)`` are compared as fully periodic cells
that include their vacuum; pymatgen's Niggli reduction fails otherwise.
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
    out = atoms.copy()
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
    check = SymmetryEquivalenceCheck(
        angle_tol=angle_tol,
        ltol=ltol,
        stol=stol,
        vol_tol=vol_tol,
        scale_volume=scale_volume,
        to_primitive=to_primitive,
    )
    return bool(check.compare(_full_pbc(x), _full_pbc(y)))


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
        from pymatgen.analysis.structure_matcher import StructureMatcher

        matcher = StructureMatcher(
            ltol=ltol,
            stol=stol,
            angle_tol=angle_tol,
            primitive_cell=primitive_cell,
            scale=scale,
            attempt_supercell=attempt_supercell,
        )
        # pymatgen annotates `ase.atoms.Atoms`; same class, see bond_list.py.
        return bool(
            matcher.fit(
                AseAtomsAdaptor.get_structure(_full_pbc(x)),  # type: ignore
                AseAtomsAdaptor.get_structure(_full_pbc(y)),  # type: ignore
            )
        )
    from pymatgen.analysis.molecule_matcher import HungarianOrderMatcher

    matcher = HungarianOrderMatcher(
        AseAtomsAdaptor.get_molecule(x)  # type: ignore
    )
    *_, rmsd = matcher.fit(AseAtomsAdaptor.get_molecule(y))  # type: ignore
    return bool(rmsd <= rmsd_tol)
