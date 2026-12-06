from ase.build import molecule
from ase.calculators.emt import EMT

from graphatoms.system.atoms import Box, Energetics, Matter, Structure


def test_no_abstract_methods_left() -> None:
    for cls in (Box, Energetics, Matter, Structure):
        assert len(cls.__abstractmethods__) == 0, cls.__abstractmethods__


def test_structure_dict_roundtrip() -> None:
    atoms = molecule("CH4")
    atoms.calc = EMT()
    struct = Structure.from_ase(atoms)
    new = Structure.from_dict(struct.to_dict())
    assert new == struct
