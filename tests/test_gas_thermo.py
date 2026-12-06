"""Regression tests for ideal-gas thermochemistry."""

import numpy as np
import pytest
from ase.build import molecule

from graphatoms.system import Gas


@pytest.mark.parametrize(
    "name, sigma",
    [
        ("H2O", 2),
        ("NH3", 3),
        ("CH4", 12),
        ("C2H6", 6),
        ("C6H6", 12),
        ("CO2", 2),
        ("CO", 1),
        ("HCN", 1),
    ],
)
def test_rotational_symmetry_number(name: str, sigma: int) -> None:
    gas = Gas.from_molecule(name)
    assert gas.rotational_symmetry_number == sigma


def test_symmetry_number_override() -> None:
    gas = Gas.from_molecule("CH4", symmetry_number=1)
    assert gas.rotational_symmetry_number == 1


@pytest.mark.parametrize("name", ["CO2", "C2H2", "HCN", "CO", "H2"])
def test_linear_molecules_regardless_of_atom_order(name: str) -> None:
    atoms = molecule(name)
    for order in (np.arange(len(atoms)), np.arange(len(atoms))[::-1]):
        gas = Gas.from_ase(atoms[order])
        assert gas.geometry_type == "linear"


@pytest.mark.parametrize("name", ["H2O", "NH3", "CH4"])
def test_nonlinear_molecules(name: str) -> None:
    assert Gas.from_molecule(name).geometry_type == "nonlinear"


def test_co2_entropy_is_finite_with_carbon_first() -> None:
    atoms = molecule("CO2")
    assert atoms.get_chemical_symbols()[0] == "C"
    gas = Gas.from_ase(atoms).update_energetics(
        energy=0.0,
        fmax=0.01,
        frequencies=np.array([667.0, 667.0, 1333.0, 2349.0]),
    )
    s = gas.get_entropy(temp=300.0)
    assert np.isfinite(s) and s > 0


def test_spin_default_and_override() -> None:
    assert Gas.from_molecule("O2").total_spin == 1.0
    assert Gas.from_molecule("H2O").total_spin == 0.0
    assert Gas.from_molecule("H2O", spin=0.5).total_spin == 0.5
