import warnings
from collections.abc import Mapping
from functools import cached_property
from typing import Annotated, Any, Self, override

import numpy as np
import pydantic
from ase import Atoms
from ase.build import molecule
from ase.thermochemistry import _GEOMETRY_OPTIONS as IDEAL_GAS_GEOMETRY_OPTIONS
from ase.thermochemistry import BaseThermoChem, IdealGasThermo
from ase.units import invcm
from pydantic import (
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
    validate_call,
)

from graphatoms.system.system import System
from graphatoms.utils import rdutils as rdtool


class Gas(System):
    """Gas molecule with thermochemistry support.

    Such as enthalpy, entropy, free energy.

    Attributes:
        symmetry_number: Override for the rotational symmetry number. None
            (default) detects it from the point group.
        spin: Override for the total electronic spin S. None (default) uses
            1.0 for O2 and 0.0 otherwise.
    """

    symmetry_number: PositiveInt | None = None
    spin: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def __some_keys_should_be_none(self) -> Self:
        if not self.is_gas:
            raise ValueError("A Gas needs a `sticking` coefficient.")
        if self.is_fix is not None and self.nfix != 0:
            raise ValueError("A Gas cannot have fixed atoms (`is_fix`).")
        if self.is_outer is not None and len(self.idx_outer) != 0:
            raise ValueError("A Gas cannot have `is_outer` atoms.")
        if self.is_adsorbate is None:
            arr = np.ones_like(self.numbers, dtype=bool)
            object.__setattr__(self, "is_adsorbate", arr)
        return self

    @cached_property
    def smiles(self) -> str:
        """Return the canonical SMILES."""
        if self.natoms == 0:
            return ""
        elif self.nbonds == 0:
            smi = ".".join(f"[{s}]" for s in self.symbols)
            return rdtool.Chem.CanonSmiles(smi)
        else:
            return rdtool.get_smiles(
                numbers=self.numbers,
                source=self.source,
                target=self.target,
                canonical=True,
            )

    @override
    @classmethod
    def from_ase(  # type: ignore
        cls,
        atoms: Atoms,
        *,
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)] = 1.0,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        return super().from_ase(
            atoms=atoms,
            parse_bonds=parse_bonds,
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            **(kwargs | dict(sticking=sticking)),
        )

    @classmethod
    def from_molecule(
        cls,
        name: str,
        *,
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)] = 1.0,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        return cls.from_ase(
            atoms=molecule(name),
            sticking=sticking,
            parse_bonds=parse_bonds,
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            **kwargs,
        )

    @classmethod
    def from_name(
        cls,
        name_or_smiles: str,
        *,
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)] = 1.0,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        kwargs["sticking"] = sticking
        kwargs["parse_bonds"] = parse_bonds
        kwargs["parse_atoms_is_outer_or_not"] = parse_atoms_is_outer_or_not
        try:
            return cls.from_molecule(name_or_smiles, **kwargs)
        except KeyError:
            return cls.new_from_smiles(name_or_smiles, **kwargs)

    @classmethod
    def new_from_smiles(
        cls,
        smiles: str,
        *,
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)] = 1.0,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        rdmol = rdtool.smiles2rdmol(smiles)
        atoms: Atoms = rdtool.rdmol2ase(rdmol)
        return cls.from_ase(
            atoms=atoms,
            sticking=sticking,
            parse_bonds=parse_bonds,
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            **kwargs,
        )

    @cached_property
    def geometry_type(self) -> IDEAL_GAS_GEOMETRY_OPTIONS:
        """Return "monatomic", "linear" or "nonlinear", independent of order."""
        if self.natoms == 1:
            return "monatomic"
        centered = self.positions - self.positions.mean(axis=0)
        s = np.linalg.svd(centered, compute_uv=False)
        # All atoms lie on one line iff the point cloud has rank 1.
        if s.size < 2 or s[1] <= 1e-3 * max(float(s[0]), 1.0):
            return "linear"
        return "nonlinear"

    @cached_property
    def rotational_symmetry_number(self) -> int:
        """Rotational symmetry number sigma, from the molecular point group.

        Uses ``symmetry_number`` when it is set. Otherwise the point group is
        detected by pymatgen (tolerance 0.3 Angstrom), e.g. H2O 2, NH3 3,
        CH4 12, C2H6 6, C6H6 12.
        """
        if self.symmetry_number is not None:
            return int(self.symmetry_number)
        if self.natoms < 2:
            return 1
        from pymatgen.core.structure import Molecule as PmgMol
        from pymatgen.symmetry.analyzer import PointGroupAnalyzer

        mol = PmgMol(self.numbers.tolist(), self.positions)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return int(PointGroupAnalyzer(mol).get_rotational_symmetry_number())

    @cached_property
    def total_spin(self) -> float:
        """Total electronic spin S used by the ideal-gas model.

        Uses ``spin`` when it is set. Otherwise the default is 1.0 for O2
        (triplet ground state) and 0.0 for everything else, which is wrong
        for radicals; set ``spin`` explicitly for them (0.5 for a doublet).
        """
        if self.spin is not None:
            return float(self.spin)
        if self.natoms == 2 and np.all(self.numbers == 8):
            return 1.0
        return 0.0

    @validate_call
    def _get_thermo(self, fqmin: PositiveFloat = 50.0) -> BaseThermoChem:
        if self.frequencies is None:
            evib = np.array([])
        else:
            cond = self.frequencies >= abs(float(fqmin))
            freqs = self.frequencies[cond]
            evib = freqs * invcm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return IdealGasThermo(
                atoms=Atoms(self.numbers, self.positions),
                vib_energies=evib,  # type: ignore
                geometry=self.geometry_type,
                symmetrynumber=self.rotational_symmetry_number,
                potentialenergy=self.E,
                ignore_imag_modes=True,
                natoms=self.natoms,
                spin=self.total_spin,
            )

    @pydantic.validate_call
    @override
    def get_enthalpy(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculates the enthalpy in in the ideal gas approximation.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 10.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.

        Returns:
            float: the enthalpy in eV.
        """
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_enthalpy(temperature=temp, verbose=False)

    @pydantic.validate_call
    @override
    def get_entropy(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: NonNegativeFloat = 300.0,
        pressure: NonNegativeFloat = 101325.0,
    ) -> float:
        """Calculates the entropy in in the ideal gas approximation.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 10.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.
            pressure (pydantic.NonNegativeFloat, optional):
                a pressure given in Pa. Defaults to 101325.

        Returns:
            float: the entropy in eV/K.
        """
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_entropy(
            temperature=float(temp),
            pressure=pressure,
            verbose=False,
        )

    @pydantic.validate_call
    @override
    def get_free_energy(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: NonNegativeFloat = 300.0,
        pressure: NonNegativeFloat = 101325.0,
    ) -> float:
        """Calculates the free energy in in the ideal gas approximation.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 10.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.
            pressure (pydantic.NonNegativeFloat, optional):
                a pressure given in Pa. Defaults to 101325.

        Returns:
            float: the free energy in eV.
        """
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_gibbs_energy(
            temperature=float(temp),
            pressure=pressure,
            verbose=False,
        )

    @override
    def get_key_for_metadata(self, *args, **kwargs) -> str:
        """The `use_positions_uuid` will be set to `False`."""
        return super().get_key_for_metadata(use_positions_uuid=False)


if __name__ == "__main__":
    from ase.build import molecule

    atoms = molecule("O2")

    sys = Gas.from_ase(atoms)
    print(sys.smiles)
    sys = Gas(
        numbers=np.array([8, 8]),
        positions=np.array([[0, 0, 0], [1, 0, 0]]),
        sticking=1.0,
    )
    print(sys.smiles)
