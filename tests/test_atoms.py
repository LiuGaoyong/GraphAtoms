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


def test_vineyard_prefactor_requires_one_fewer_ts_mode() -> None:
    import numpy as np
    import pytest
    from ase.build import molecule

    from graphatoms.system import SysGraph

    is_g = SysGraph.from_ase(
        molecule("CO"),
        energy=-10.0,
        fmax=0.0,
        frequencies=np.array([400.0, 2000.0]),
    )
    ts_same_count = SysGraph.from_ase(
        molecule("CO"),
        energy=-9.0,
        fmax=0.0,
        frequencies=np.array([-300.0, 420.0, 1800.0]),
    )
    with pytest.raises(
        ValueError, match="len\\(f_is\\) == len\\(f_ts\\) \\+ 1"
    ):
        is_g.harmonic_tst_prefactor(ts_same_count, fqmin=50.0, mode="vineyard")
