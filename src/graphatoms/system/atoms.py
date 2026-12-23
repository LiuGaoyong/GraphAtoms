from abc import abstractmethod
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, Self, override

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.cell import Cell
from ase.geometry import cell as cellutils
from ase.symbols import Symbols
from ase.units import invcm
from pydantic import (
    NonNegativeFloat,
    PositiveFloat,
    model_validator,
    validate_call,
)

from graphatoms.base import NDArray, OurFrozenModel, numpy_validator

if TYPE_CHECKING:
    from ase.thermochemistry import BaseThermoChem, HarmonicThermo
    from pymatgen.core.lattice import Lattice
    from pymatgen.core.structure import Molecule as PmgMol
    from pymatgen.core.structure import Structure as PmgStrct

__all__ = ["Box", "Energetics", "Structure"]


class Box(OurFrozenModel):
    """Simulation cell and periodic boundary flags."""

    cell: Annotated[NDArray, numpy_validator(float, (3, 3))] | None = None
    pbc: Annotated[NDArray, numpy_validator(bool, (3,))] | None = None

    @override
    def _string(self) -> str:
        return "PBC" if self.is_periodic else "NOPBC"

    @model_validator(mode="after")
    def __check_cell(self) -> Self:
        if not self.is_periodic:
            object.__setattr__(self, "cell", None)
            object.__setattr__(self, "pbc", None)
        return self

    @cached_property
    def is_periodic(self) -> bool:
        """True if at least one axis is periodic with a non-zero vector.

        A 2D cell (e.g. graphene, whose third vector is zero and whose third
        axis is not periodic) counts as periodic. Requiring a non-zero cell
        volume here would wrongly classify it as a molecule and drop its cell.
        """
        if self.pbc is None or self.cell is None:
            return False
        has_vector = np.linalg.norm(self.cell, axis=1) > 1e-6
        return bool(np.any(has_vector & np.asarray(self.pbc, dtype=bool)))

    @cached_property
    def ase_pbc(self) -> np.ndarray:
        """Per-axis periodic flags as a (3,) bool array, for ``ase.Atoms``.

        Use this rather than :attr:`is_periodic`, which is a single flag
        ("periodic along at least one axis") and would turn a slab with
        ``pbc=[True, True, False]`` into a 3D-periodic crystal.
        """
        if self.pbc is None:
            return np.zeros(3, dtype=bool)
        return np.asarray(self.pbc, dtype=bool)

    @cached_property
    def cellpar(self) -> tuple[float, float, float, float, float, float]:
        return tuple(cellutils.cell_to_cellpar(self.ase_cell.array).tolist())

    @cached_property
    def a(self) -> float:
        return self.cellpar[0]

    @cached_property
    def b(self) -> float:
        return self.cellpar[1]

    @cached_property
    def c(self) -> float:
        return self.cellpar[2]

    @cached_property
    def alpha(self) -> float:
        return self.cellpar[3]

    @cached_property
    def beta(self) -> float:
        return self.cellpar[4]

    @cached_property
    def gamma(self) -> float:
        return self.cellpar[5]

    @cached_property
    def ase_cell(self) -> Cell:
        return Cell.new(self.cell)

    @cached_property
    def pmg_lattice(self) -> "Lattice":
        from pymatgen.core.lattice import Lattice

        return Lattice(self.ase_cell.array)

    @cached_property
    def is_orthorhombic(self) -> bool:
        if self.cell is None:
            return True
        return cellutils.is_orthorhombic(self.cell)


class Energetics(OurFrozenModel):
    """Mixin for energetics (energy, forces, frequencies) and thermochemistry.

    Attributes:
        frequencies: Vibrational frequencies (cm^-1).
        fmax: Maximum force (eV/Å).
        energy: Potential energy (eV).
    """

    frequencies: Annotated[NDArray, numpy_validator()] | None = None
    fmax: NonNegativeFloat | None = None
    energy: float | None = None

    @override
    def _string(self) -> str:
        lst: list[str] = []
        if self.energy is None:
            lst.append("NOSPE")
        else:
            if abs(self.energy) >= 1:
                lst.append(f"E={self.energy:.2f}eV")
            elif abs(self.energy * 1000) >= 1:
                lst.append(f"E={self.energy * 1000:.2f}meV")
            else:
                lst.append(f"E={self.energy * 1000:.3e}meV")
        if self.frequencies is None:
            lst.append("NOVIB")
        else:
            lst.append("VIB")
        if self.check_minima():
            lst.append("Minima")
        if self.check_ts():
            lst.append("TS")
        return ",".join(lst)

    @cached_property
    @abstractmethod
    def natoms(self) -> int: ...

    @cached_property
    def E(self) -> float:
        return np.nan if self.energy is None else self.energy

    @cached_property
    def FM(self) -> float:
        return np.nan if self.fmax is None else self.fmax

    @cached_property
    def FQ(self) -> NDArray:
        if self.frequencies is None:
            return np.full(self.natoms * 3, np.nan)
        else:
            return self.frequencies

    @validate_call
    def check_minima(
        self,
        fmax: PositiveFloat = 0.05,
        fqmin: PositiveFloat = 30.0,
        only_force: bool = False,
    ) -> bool:
        """Whether the system is a minima.

        The criteria for a minima are:
            a) The energy is not None.
            b) The maximum force is not None and less than the threshold.
            c) The frequencies are not None and all the frequencies are
                greater than zero or the absolute value of the maximum
                imaginary frequencies are less than the threshold.
            d) If only_force is True, then the system is a minima if the
                maximum force is less than the threshold.
        """
        if self.natoms <= 1:
            return True  # A single atom must be a minima.
        elif (
            self.energy is None
            or self.fmax is None
            or self.fmax > abs(float(fmax))
        ):
            return False
        elif only_force:
            return True
        elif self.frequencies is None or self.frequencies.size == 0:
            return False
        else:
            min_abs_freq = abs(float(fqmin))
            min_freq = float(np.min(self.frequencies))
            return min_freq > 0 or abs(min_freq) < min_abs_freq

    @validate_call
    def check_ts(
        self,
        fmax: PositiveFloat = 0.1,
        fqmin: PositiveFloat = 20.0,
    ) -> bool:
        """Whether the system is a transition state.

        The criteria for a transition state are:
            a) The energy is not None.
            b) The maximum force is not None and less than the threshold.
            c) The frequencies are not None and the absolute value of the
                maximum imaginary frequencies are less than the threshold
                and there is only one imaginary frequency.
        """
        if self.natoms <= 1:
            return False  # A single atom cannot be a transition state.
        elif (
            self.energy is None
            or self.fmax is None
            or self.fmax > abs(float(fmax))
            or self.frequencies is None
        ):
            return False
        else:
            return self._check_freqs(self.frequencies, fqmin)

    @staticmethod
    def _check_freqs(freqs: NDArray, fqmin: PositiveFloat = 20.0) -> bool:
        """True if exactly one mode is imaginary beyond ``-fqmin``."""
        ordered = np.sort(np.asarray(freqs, dtype=float).ravel())
        if ordered.size == 0:
            return False
        if ordered[0] >= -abs(float(fqmin)):
            return False  # no clearly imaginary mode
        # A single mode (e.g. a diatomic) with one imaginary frequency counts.
        return ordered.size == 1 or bool(ordered[1] > 0)

    @validate_call
    def _get_thermo(self, fqmin: PositiveFloat = 50.0) -> Any:
        from ase.thermochemistry import HarmonicThermo

        if self.frequencies is None:
            evib = np.array([])
        else:
            cond = self.frequencies >= abs(float(fqmin))
            freqs = self.frequencies[cond]
            evib = freqs * invcm
        return HarmonicThermo(
            vib_energies=evib,  # type: ignore
            potentialenergy=self.E,
            ignore_imag_modes=True,
        )

    @validate_call
    def get_vibrational_energy_contribution(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculates the change in internal energy due to vibrations.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 50.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.

        Returns:
            float: the internal energy change 0->T in eV.
        """
        thermo: BaseThermoChem = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_vib_energy_contribution(temperature=temp)

    @validate_call
    def get_vibrational_entropy_contribution(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculates the entropy due to vibrations.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 50.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.

        Returns:
            float: the internal energy change 0->T in eV.
        """
        thermo: BaseThermoChem = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_vib_entropy_contribution(
            temperature=float(temp),
            return_list=False,
        )  # type: ignore

    @validate_call
    def get_enthalpy(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculates the enthalpy in in the harmonic approximation.

        Note: In the harmonic approximation, the
            enthalpy is equal the interal energy.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 50.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.

        Returns:
            float: the enthalpy in eV.
        """
        thermo: HarmonicThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_internal_energy(temperature=temp, verbose=False)

    @validate_call
    def get_entropy(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculates the entropy in in the harmonic approximation.

        Note: In the harmonic approximation, the
            entropy is equal the vibrational entropy.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 50.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.

        Returns:
            float: the entropy in eV/K.
        """
        thermo: HarmonicThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_entropy(
            temperature=float(temp),
            verbose=False,
        )  # type: ignore

    @validate_call
    def get_free_energy(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculates the free energy.

        Note:
            a) In the harmonic approximation, the free energy
                is equal the Helmholtz free energy.
            b) In the ideal gas approximation, the free energy
                is equal the Gibbs free energy.

        Args:
            fqmin (PositiveFloat, optional):
                a frequency threshold in cm^-1. Defaults to 50.0.
            temp (NonNegativeFloat, optional):
                a temperature given in Kelvin. Defaults to 300.

        Returns:
            float: the Helmholtz/Gibbs free energy in eV.
        """
        thermo: HarmonicThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return thermo.get_helmholtz_energy(temperature=temp, verbose=False)


class Matter(OurFrozenModel):
    numbers: Annotated[NDArray, numpy_validator(int)]

    def __len__(self) -> int:
        return self.numbers.shape[0]

    @override
    def _string(self) -> str:
        return self.formula

    @cached_property
    def natoms(self) -> int:
        return len(self.numbers)

    @property
    def Z(self) -> NDArray:
        return self.numbers

    @cached_property
    def formula(self) -> str:
        return self.symbols.get_chemical_formula("metal")

    @cached_property
    def symbols(self) -> Symbols:
        return Symbols(self.numbers)

    @cached_property
    def is_nonmetal(self) -> bool:
        #          He, Ne, Ar, Kr, Xe, Rn
        gas_elem = [2, 10, 18, 36, 54, 86]
        #            H, C, N, O, F, P,  S,  Cl, Br, I
        gas_elem += [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
        return bool(all(np.isin(self.numbers, gas_elem)))


class Structure(Matter, Box, Energetics):
    """Atoms with positions, an optional cell and energetics."""

    positions: Annotated[NDArray, numpy_validator(float, (-1, 3))]

    @model_validator(mode="after")
    def __check_positions(self) -> Self:
        if self.positions.shape != (self.natoms, 3):
            raise ValueError(
                f"`positions` must have shape ({self.natoms}, 3), got "
                f"{self.positions.shape}."
            )
        return self

    @override
    def _string(self) -> str:
        return ",".join(
            [
                Matter._string(self),
                Box._string(self),
                Energetics._string(self),
            ]
        )

    @property
    def R(self) -> NDArray:
        return self.positions

    @cached_property
    def area(self) -> float:
        """Get the area (in Å^2) of this structure."""
        from graphatoms.utils import rdutils

        rdmol: rdutils.RDMol = rdutils.get_rdmol(
            numbers=self.numbers,
            geometry=self.positions,
            infer_order=False,
            infer_bond=False,
        )
        return sum(
            rdutils.get_atomic_sasa(
                rdmol,
                radii=rdutils.get_sasa_radii(self.numbers),
                copy=False,
            )
        )

    @classmethod
    def SUPPORTED_CONVERT_FORMATS(cls) -> Sequence[str]:
        result = super().SUPPORTED_CONVERT_FORMATS()
        return (*tuple(result), "ase", "pymatgen")

    @staticmethod
    def _ase2dct(atoms: Atoms, **kw) -> dict[str, Any]:
        dct: dict[str, Any] = {
            k: v
            for k, v in atoms.todict().items()  #
            if isinstance(v, np.ndarray)
        } | atoms.info
        if isinstance(atoms.calc, Calculator):
            result = atoms.calc.results
            given = dct.keys() | kw.keys()
            # Only read results the calculator already has; a missing key is
            # normal, anything else is a real error and must propagate.
            if "energy" not in given and "energy" in result:
                dct["energy"] = result["energy"]
            if "fmax" not in given and "forces" in result:
                fnorm = np.linalg.norm(result["forces"], axis=1)
                dct["fmax"] = float(np.max(fnorm)) if fnorm.size else 0.0
        return dct

    @classmethod
    def from_ase(cls, atoms: Atoms, **kw) -> Self:
        dct = cls._ase2dct(atoms=atoms, **kw)
        return super().from_dict(dct, **kw)

    def to_ase(
        self,
        *,
        exclude_energetics: bool = False,
        **kwargs,
    ) -> Atoms:
        return Atoms(
            numbers=self.numbers,
            positions=self.positions,
            cell=self.ase_cell,
            pbc=self.ase_pbc,
            info=self.to_dict(
                exclude_none=True,
                exclude_computed_fields=True,
                exclude=(
                    {"positions"}
                    | Box.__pydantic_fields__.keys()
                    | Matter.__pydantic_fields__.keys()
                    | (
                        set()
                        if not exclude_energetics
                        else Energetics.__pydantic_fields__.keys()
                    )
                ),
                numpy_ndarray_compatible=True,
                numpy_convert_to_list=False,
            ),
        )

    def to_pymatgen(
        self,
        *,
        exclude_energetics: bool = False,
        **kwargs,
    ) -> "PmgStrct | PmgMol":
        raise NotImplementedError

    @classmethod
    def from_pymatgen(cls, obj: "PmgStrct | PmgMol", **kw) -> Self:
        raise NotImplementedError

    def update_geometry(
        self,
        new_positions: np.ndarray,
        *,
        deep: bool = False,
        exclude_energetics: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Return a copy with new positions.

        Args:
            new_positions: ``(natoms, 3)`` positions in Angstrom.
            deep: Deep-copy the remaining fields.
            exclude_energetics: Energy, forces and frequencies describe the
                old geometry, so they are dropped by default (same as
                ``SysGraph.update_geometry``). Pass False to keep them.
            **kwargs: Ignored; accepted so subclasses can share the call.
        """
        pos = np.asarray(new_positions, dtype=float).reshape(self.natoms, 3)
        update: dict[str, Any] = {"positions": pos}
        if exclude_energetics:
            update |= dict.fromkeys(Energetics.__pydantic_fields__)
        return self.model_copy(update=update, deep=deep)

    def update_energetics(
        self,
        energy: float,
        fmax: float,
        *,
        frequencies: np.ndarray | None = None,
        deep: bool = False,
        **kwargs: Any,
    ) -> Self:
        update: dict[str, Any] = {"energy": float(energy), "fmax": float(fmax)}
        if frequencies is not None:
            frequencies = np.asarray(frequencies, dtype=float)
            update["frequencies"] = frequencies.flatten()
        return self.model_copy(update=update, deep=deep)
