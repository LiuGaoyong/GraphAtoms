from abc import abstractmethod
from collections.abc import Sequence
from functools import cached_property
import math
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, override

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.cell import Cell
from ase.geometry import cell as cellutils
from ase.symbols import Symbols
from ase.units import _c, _hplanck, _k, invcm, kB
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

__all__ = ["Box", "Energetics", "Matter", "Structure"]


class Box(OurFrozenModel):
    """Simulation cell and periodic boundary flags."""

    cell: Annotated[NDArray, numpy_validator(float, (3, 3))] | None = None
    pbc: Annotated[NDArray, numpy_validator(bool, (3,))] | None = None

    @override
    def _string(self) -> str:
        return "PBC" if self.is_periodic else "NOPBC"

    @cached_property
    @override
    def hash(self) -> str:
        from graphatoms.utils.bytestool import hash_string

        return hash_string(self.to_str())

    @model_validator(mode="after")
    def __check_cell(self) -> Self:
        if not self.is_periodic:
            object.__setattr__(self, "cell", None)
            object.__setattr__(self, "pbc", None)
        return self

    @cached_property
    def is_periodic(self) -> bool:
        """True if at least one axis is periodic with a non-zero vector."""
        if self.pbc is None or self.cell is None:
            return False
        has_vector = np.linalg.norm(self.cell, axis=1) > 1e-6
        return bool(np.any(has_vector & np.asarray(self.pbc, dtype=bool)))

    @cached_property
    def ase_pbc(self) -> np.ndarray:
        """Per-axis periodic flags as a read-only (3,) bool array."""
        arr = (
            np.zeros(3, dtype=bool)
            if self.pbc is None
            else np.array(self.pbc, dtype=bool, copy=True)
        )
        arr.setflags(write=False)
        return arr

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
        c = Cell.new(self.cell)
        c.array.setflags(write=False)
        return c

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
        fmax: Maximum force (eV/A).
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
    @override
    def hash(self) -> str:
        from graphatoms.utils.bytestool import hash_string

        return hash_string(self.to_str())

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
            arr = np.full(self.natoms * 3, np.nan)
            arr.setflags(write=False)
            return arr
        return self.frequencies

    @validate_call
    def check_minima(
        self,
        fmax: PositiveFloat = 0.05,
        fqmin: PositiveFloat = 30.0,
        only_force: bool = False,
    ) -> bool:
        """Whether the system is a converged local minimum.

        Criteria:
            a) ``energy`` is finite (not ``None`` or ``NaN``).
            b) For ``natoms == 1``: ``fmax`` is either ``None`` or
               ``<= fmax`` (a single isolated atom has no internal vibrations).
            c) For ``natoms > 1``: ``fmax`` is not ``None`` and ``<= fmax``,
               and (unless ``only_force=True``) ``frequencies`` is non-empty,
               finite, with ``min(frequencies) > -fqmin``.
        """
        if (
            self.natoms == 0
            or self.energy is None
            or not np.isfinite(self.energy)
        ):
            return False
        if self.natoms == 1:
            return self.fmax is None or (
                np.isfinite(self.fmax) and self.fmax <= abs(float(fmax))
            )
        if (
            self.fmax is None
            or not np.isfinite(self.fmax)
            or self.fmax > abs(float(fmax))
        ):
            return False
        if only_force:
            return True
        if self.frequencies is None or self.frequencies.size == 0:
            return False
        freqs_arr = np.asarray(self.frequencies, dtype=float).ravel()
        if not bool(np.all(np.isfinite(freqs_arr))):
            return False
        min_abs_freq = abs(float(fqmin))
        min_freq = float(np.min(freqs_arr))
        return min_freq > 0 or abs(min_freq) < min_abs_freq

    @validate_call
    def check_ts(
        self,
        fmax: PositiveFloat = 0.1,
        fqmin: PositiveFloat = 20.0,
    ) -> bool:
        """Whether the system is a first-order transition state (saddle point).

        Criteria:
            a) ``natoms > 1`` and ``energy`` is finite.
            b) ``fmax`` is finite and ``<= fmax``.
            c) ``frequencies`` is non-empty, finite, and has **exactly one**
               imaginary mode strictly below ``-fqmin``.
        """
        if self.natoms is not None and self.natoms <= 1:
            return False
        if (
            self.energy is None
            or not np.isfinite(self.energy)
            or self.fmax is None
            or not np.isfinite(self.fmax)
            or self.fmax > abs(float(fmax))
            or self.frequencies is None
        ):
            return False
        return self._check_freqs(self.frequencies, fqmin)

    @staticmethod
    def _check_freqs(freqs: NDArray, fqmin: PositiveFloat = 20.0) -> bool:
        """True if all freqs are finite and exactly one is < ``-fqmin``."""
        arr = np.asarray(freqs, dtype=float).ravel()
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return False
        ordered = np.sort(arr)
        thresh = -abs(float(fqmin))
        if ordered[0] >= thresh:
            return False  # no clearly imaginary mode
        # Exactly one mode below -fqmin; tolerate zero trans/rot modes or tiny
        # numerical Hessian noise above -fqmin in the second lowest mode.
        return ordered.size == 1 or bool(ordered[1] > thresh)

    def _selected_vib_freqs_cm(
        self,
        fqmin: float,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> np.ndarray:
        if low_freq_treatment not in ("drop", "clamp", "grimme"):
            raise ValueError(
                "low_freq_treatment must be 'drop', 'clamp', or 'grimme', "
                f"got {low_freq_treatment!r}."
            )
        if self.frequencies is None:
            return np.empty(0, dtype=float)
        freqs = np.asarray(self.frequencies, dtype=float).ravel()
        if not bool(np.all(np.isfinite(freqs))):
            raise ValueError("frequencies must contain only finite values.")
        fmin = abs(float(fqmin))
        if low_freq_treatment == "drop":
            return freqs[freqs >= fmin]
        pos = freqs[freqs > 0.0]
        if low_freq_treatment == "clamp":
            return np.maximum(pos, fmin)
        return pos

    def _selected_vib_energies(
        self,
        fqmin: float,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> np.ndarray:
        return (
            self._selected_vib_freqs_cm(
                fqmin, low_freq_treatment=low_freq_treatment
            )
            * invcm
        )

    @staticmethod
    def _grimme_qrrho_entropy(
        freqs_cm: np.ndarray,
        temp: float,
        fqmin: float,
        *,
        alpha: float = 4.0,
        b_av: float = 1e-44,
    ) -> float:
        """Grimme (2012) quasi-RRHO vibrational entropy in eV/K."""
        if freqs_cm.size == 0 or temp <= 0.0:
            return 0.0
        t_val = float(temp)
        c_cm = _c * 100.0  # speed of light in cm/s
        nu0 = abs(float(fqmin))
        s_total = 0.0
        for f_cm in freqs_cm.tolist():
            if f_cm <= 0.0:
                continue
            ev = f_cm * invcm
            x = ev / (kB * t_val)
            if x > 700.0:
                s_vib = 0.0
            else:
                ex = math.exp(x)
                s_vib = kB * (x / (ex - 1.0) - math.log1p(-math.exp(-x)))
            nu_hz = f_cm * c_cm
            mu = _hplanck / (8.0 * math.pi * math.pi * nu_hz)
            mu_eff = (mu * float(b_av)) / (mu + float(b_av))
            arg = (
                8.0 * (math.pi**3) * mu_eff * _k * t_val / (_hplanck * _hplanck)
            )
            s_rot = kB * (0.5 + 0.5 * math.log(max(arg, 1e-300)))
            w = 1.0 / (1.0 + (nu0 / f_cm) ** float(alpha))
            s_total += w * s_vib + (1.0 - w) * s_rot
        return float(s_total)

    @validate_call
    def _get_thermo(
        self,
        fqmin: PositiveFloat = 50.0,
        *,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> Any:
        from ase.thermochemistry import HarmonicThermo

        evib = self._selected_vib_energies(
            float(fqmin), low_freq_treatment=low_freq_treatment
        )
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
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> float:
        """Calculate the change in internal energy due to vibrations (0 -> T).

        Args:
            fqmin: Frequency threshold in cm^-1. Defaults to 50.0.
            temp: Temperature in Kelvin. Defaults to 300.
            low_freq_treatment: Treatment of low-frequency real modes:
                ``"drop"`` (default, discard ``< fqmin``), ``"clamp"``
                (Truhlar floor at ``fqmin``), or ``"grimme"`` (Grimme qRRHO).

        Returns:
            Vibrational internal energy contribution ``U_vib(T) - ZPE`` in eV.
        """
        evib = self._selected_vib_energies(
            float(fqmin), low_freq_treatment=low_freq_treatment
        )
        if evib.size == 0 or float(temp) == 0.0:
            return 0.0
        thermo: BaseThermoChem = self._get_thermo(
            fqmin=fqmin, low_freq_treatment=low_freq_treatment
        )  # type: ignore
        return float(
            thermo.get_vib_energy_contribution(temperature=float(temp))
        )

    @validate_call
    def get_vibrational_entropy_contribution(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
        grimme_alpha: PositiveFloat = 4.0,
        grimme_b_av: PositiveFloat = 1e-44,
    ) -> float:
        """Calculate the vibrational entropy contribution.

        Args:
            fqmin: Frequency threshold in cm^-1. Defaults to 50.0.
            temp: Temperature in Kelvin. Defaults to 300.
            low_freq_treatment: ``"drop"`` (default), ``"clamp"`` (Truhlar),
                or ``"grimme"`` (Grimme quasi-RRHO).
            grimme_alpha: Damping exponent for ``low_freq_treatment="grimme"``.
            grimme_b_av: Average molecular moment of inertia (kg m^2) for
                ``low_freq_treatment="grimme"``.

        Returns:
            Vibrational entropy in eV/K.
        """
        if float(temp) == 0.0:
            return 0.0
        if low_freq_treatment == "grimme":
            freqs = self._selected_vib_freqs_cm(
                float(fqmin), low_freq_treatment="grimme"
            )
            return self._grimme_qrrho_entropy(
                freqs,
                float(temp),
                float(fqmin),
                alpha=float(grimme_alpha),
                b_av=float(grimme_b_av),
            )
        evib = self._selected_vib_energies(
            float(fqmin), low_freq_treatment=low_freq_treatment
        )
        if evib.size == 0:
            return 0.0
        thermo: BaseThermoChem = self._get_thermo(
            fqmin=fqmin, low_freq_treatment=low_freq_treatment
        )  # type: ignore
        return float(
            thermo.get_vib_entropy_contribution(
                temperature=float(temp),
                return_list=False,
            )  # type: ignore
        )

    @validate_call
    def get_enthalpy(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> float:
        """Calculate the internal energy / enthalpy in the harmonic limit.

        Args:
            fqmin: Frequency threshold in cm^-1. Defaults to 50.0.
            temp: Temperature in Kelvin. Defaults to 300.
            low_freq_treatment: ``"drop"`` (default), ``"clamp"``, or
                ``"grimme"``.

        Returns:
            Harmonic enthalpy in eV.
        """
        evib = self._selected_vib_energies(
            float(fqmin), low_freq_treatment=low_freq_treatment
        )
        if evib.size == 0:
            return float(self.E)
        if float(temp) == 0.0:
            return float(self.E + 0.5 * float(np.sum(evib)))
        thermo: HarmonicThermo = self._get_thermo(
            fqmin=fqmin, low_freq_treatment=low_freq_treatment
        )  # type: ignore
        return float(
            thermo.get_internal_energy(temperature=float(temp), verbose=False)
        )

    @validate_call
    def get_entropy(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
        grimme_alpha: PositiveFloat = 4.0,
        grimme_b_av: PositiveFloat = 1e-44,
    ) -> float:
        """Calculate the entropy in the harmonic or Grimme qRRHO approximation.

        Args:
            fqmin: Frequency threshold in cm^-1. Defaults to 50.0.
            temp: Temperature in Kelvin. Defaults to 300.
            low_freq_treatment: ``"drop"`` (default), ``"clamp"``, or
                ``"grimme"``.
            grimme_alpha: Damping exponent for ``"grimme"``.
            grimme_b_av: Average moment of inertia (kg m^2) for ``"grimme"``.

        Returns:
            Entropy in eV/K.
        """
        if float(temp) == 0.0:
            return 0.0
        if low_freq_treatment == "grimme":
            return self.get_vibrational_entropy_contribution(
                fqmin=fqmin,
                temp=temp,
                low_freq_treatment="grimme",
                grimme_alpha=grimme_alpha,
                grimme_b_av=grimme_b_av,
            )
        evib = self._selected_vib_energies(
            float(fqmin), low_freq_treatment=low_freq_treatment
        )
        if evib.size == 0:
            return 0.0
        thermo: HarmonicThermo = self._get_thermo(
            fqmin=fqmin, low_freq_treatment=low_freq_treatment
        )  # type: ignore
        return float(
            thermo.get_entropy(
                temperature=float(temp),
                verbose=False,
            )  # type: ignore
        )

    @validate_call
    def get_free_energy(
        self,
        *,
        fqmin: PositiveFloat = 50.0,
        temp: NonNegativeFloat = 300,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
        grimme_alpha: PositiveFloat = 4.0,
        grimme_b_av: PositiveFloat = 1e-44,
    ) -> float:
        """Calculate the Helmholtz (harmonic) or Gibbs (ideal-gas) free energy.

        Args:
            fqmin: Frequency threshold in cm^-1. Defaults to 50.0.
            temp: Temperature in Kelvin. Defaults to 300.
            low_freq_treatment: ``"drop"`` (default), ``"clamp"``, or
                ``"grimme"``.
            grimme_alpha: Damping exponent for ``"grimme"``.
            grimme_b_av: Average moment of inertia (kg m^2) for ``"grimme"``.

        Returns:
            Free energy in eV.
        """
        evib = self._selected_vib_energies(
            float(fqmin), low_freq_treatment=low_freq_treatment
        )
        if evib.size == 0:
            return float(self.E)
        if float(temp) == 0.0:
            return float(self.E + 0.5 * float(np.sum(evib)))
        if low_freq_treatment == "grimme":
            u_int = self.get_enthalpy(
                fqmin=fqmin, temp=temp, low_freq_treatment="grimme"
            )
            s_tot = self.get_entropy(
                fqmin=fqmin,
                temp=temp,
                low_freq_treatment="grimme",
                grimme_alpha=grimme_alpha,
                grimme_b_av=grimme_b_av,
            )
            return float(u_int - float(temp) * s_tot)
        thermo: HarmonicThermo = self._get_thermo(
            fqmin=fqmin, low_freq_treatment=low_freq_treatment
        )  # type: ignore
        return float(
            thermo.get_helmholtz_energy(temperature=float(temp), verbose=False)
        )

    def harmonic_tst_prefactor(
        self,
        ts: "Energetics",
        *,
        temp: float = 300.0,
        fqmin: float = 50.0,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
        mode: Literal["eyring", "vineyard"] = "eyring",
        grimme_alpha: float = 4.0,
        grimme_b_av: float = 1e-44,
    ) -> float:
        """Compute the harmonic TST attempt frequency (in s^-1) to ``ts``.

        Args:
            ts: Transition-state :class:`Energetics` instance carrying real
                vibrational frequencies (plus its imaginary reaction mode).
            temp: Temperature in Kelvin (used for ``mode="eyring"``).
            fqmin: Soft-mode threshold in cm^-1.
            low_freq_treatment: ``"drop"``, ``"clamp"``, or ``"grimme"``.
            mode: ``"eyring"`` returns
                ``(k_B T / h) * exp((S_TS - S_IS) / k_B)``; ``"vineyard"``
                returns the classical Vineyard product ratio
                ``prod(nu_IS) / prod(nu_TS)`` in s^-1.
            grimme_alpha: Damping exponent for ``low_freq_treatment="grimme"``.
            grimme_b_av: Average moment of inertia for ``"grimme"``.

        Returns:
            Attempt prefactor in ``s^-1``.
        """
        if mode not in ("eyring", "vineyard"):
            raise ValueError(
                f"mode must be 'eyring' or 'vineyard', got {mode!r}."
            )
        if not np.isfinite(temp) or float(temp) <= 0.0:
            raise ValueError(f"temp must be finite > 0, got {temp!r}.")
        if mode == "vineyard":
            f_is = self._selected_vib_freqs_cm(
                float(fqmin), low_freq_treatment=low_freq_treatment
            )
            f_ts = ts._selected_vib_freqs_cm(
                float(fqmin), low_freq_treatment=low_freq_treatment
            )
            if f_is.size == 0:
                raise ValueError(
                    "Initial state has no valid positive vibrational modes."
                )
            if f_is.size != f_ts.size + 1:
                raise ValueError(
                    "Vineyard prefactor requires len(f_is) == len(f_ts) + 1 "
                    f"(got {f_is.size} IS modes and {f_ts.size} TS modes). "
                    "Use mode='eyring' or adjust fqmin/low_freq_treatment."
                )
            c_cm = _c * 100.0
            log_ratio = float(np.sum(np.log(f_is))) - float(
                np.sum(np.log(f_ts))
            )
            return float(c_cm * math.exp(log_ratio))
        s_is = self.get_entropy(
            fqmin=fqmin,
            temp=temp,
            low_freq_treatment=low_freq_treatment,
            grimme_alpha=grimme_alpha,
            grimme_b_av=grimme_b_av,
        )
        s_ts = ts.get_entropy(
            fqmin=fqmin,
            temp=temp,
            low_freq_treatment=low_freq_treatment,
            grimme_alpha=grimme_alpha,
            grimme_b_av=grimme_b_av,
        )
        kt_over_h = (_k * float(temp)) / _hplanck
        return float(kt_over_h * math.exp((s_ts - s_is) / kB))


class Matter(OurFrozenModel):
    """Base atomic composition model holding read-only atomic numbers."""

    numbers: Annotated[NDArray, numpy_validator(int)]

    def __len__(self) -> int:
        return self.numbers.shape[0]

    @override
    def _string(self) -> str:
        return self.formula

    @cached_property
    @override
    def hash(self) -> str:
        from graphatoms.utils.bytestool import hash_string

        return hash_string(self.to_str())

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
        """Get the SASA area (in A^2) of this structure."""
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
    def _ase2dct(atoms: Atoms, **kw: Any) -> dict[str, Any]:
        dct: dict[str, Any] = {
            k: v
            for k, v in atoms.todict().items()  #
            if isinstance(v, np.ndarray)
        } | atoms.info
        if isinstance(atoms.calc, Calculator):
            result = atoms.calc.results
            given = dct.keys() | kw.keys()
            if "energy" not in given and "energy" in result:
                dct["energy"] = result["energy"]
            if "fmax" not in given and "forces" in result:
                forces = np.array(result["forces"], dtype=float, copy=True)
                if forces.ndim == 2 and len(forces) == len(atoms):
                    from ase.constraints import FixAtoms

                    for constraint in atoms.constraints:
                        if isinstance(constraint, FixAtoms):
                            idx_fix = np.asarray(
                                constraint.index, dtype=np.intp
                            ).ravel()
                            if idx_fix.size:
                                forces[idx_fix] = 0.0
                fnorm = np.linalg.norm(forces, axis=1)
                dct["fmax"] = float(np.max(fnorm)) if fnorm.size else 0.0
        return dct

    @classmethod
    def from_ase(cls, atoms: Atoms, **kw: Any) -> Self:
        dct = cls._ase2dct(atoms=atoms, **kw)
        return super().from_dict(dct, **kw)

    def to_ase(
        self,
        *,
        exclude_energetics: bool = False,
        **kwargs: Any,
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
        **kwargs: Any,
    ) -> "PmgStrct | PmgMol":
        raise NotImplementedError

    @classmethod
    def from_pymatgen(cls, obj: "PmgStrct | PmgMol", **kw: Any) -> Self:
        raise NotImplementedError

    def update_geometry(
        self,
        new_positions: np.ndarray,
        *,
        deep: bool = False,
        exclude_energetics: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Return a copy with new positions (copied and marked read-only)."""
        pos = np.array(new_positions, dtype=float, copy=True).reshape(
            self.natoms, 3
        )
        pos.setflags(write=False)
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
            freq_arr = np.array(frequencies, dtype=float, copy=True).flatten()
            freq_arr.setflags(write=False)
            update["frequencies"] = freq_arr
        return self.model_copy(update=update, deep=deep)
