import threading
import warnings
from collections.abc import Mapping, Sequence
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, override

import numpy as np
import pydantic
from ase import Atoms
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

if TYPE_CHECKING:
    from ase.thermochemistry import (
        _GEOMETRY_OPTIONS as IDEAL_GAS_GEOMETRY_OPTIONS,
    )
    from ase.thermochemistry import IdealGasThermo


_WARNINGS_LOCK = threading.Lock()
_DEFAULT_PARSE_BONDS: Mapping[str, Any] = MappingProxyType({"method": "raw"})
# Relative singular-value threshold for linear molecules (s[1] / max(s[0], 1)).
# Absorbs typical DFT bending noise (~0.005 A on CO2) while remaining well
# below any genuinely bent molecule (H2O ~ 0.41, NO2 ~ 0.24, SO2 ~ 0.26).
_LINEAR_SVD_TOL = 0.03

__all__ = ["Gas"]


class Gas(System):
    """Gas molecule with ideal-gas thermochemistry support.

    Attributes:
        symmetry_number: Override for the rotational symmetry number. ``None``
            (default) detects it from the point group.
        spin: Override for the total electronic spin ``S``. ``None`` (default)
            uses ``1.0`` for O2, ``0.5`` for odd-electron neutral radicals,
            and ``0.0`` for even-electron closed-shell species.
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
            arr.setflags(write=False)
            object.__setattr__(self, "is_adsorbate", arr)
        return self

    @cached_property
    def smiles(self) -> str:
        """Return the canonical SMILES."""
        from graphatoms.utils import rdutils as rdtool

        if self.natoms == 0:
            return ""
        if self.nbonds == 0:
            smi = ".".join(f"[{s}]" for s in self.symbols)
            try:
                return str(rdtool.Chem.CanonSmiles(smi))
            except Exception:  # noqa: BLE001 - bare metal atoms
                return smi
        return rdtool.get_smiles(
            numbers=self.numbers,
            source=self.source,
            target=self.target,
            geometry=self.positions,
            canonical=True,
        )

    @override
    @classmethod
    def from_ase(  # type: ignore
        cls,
        atoms: Atoms,
        *,
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)]
        | None = None,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs: Any,
    ) -> Self:
        if sticking is None:
            raw_stick = atoms.info.get("sticking")
            stick_val = 1.0 if raw_stick is None else float(raw_stick)
        else:
            stick_val = sticking
        return super().from_ase(
            atoms=atoms,
            parse_bonds=None if parse_bonds is None else dict(parse_bonds),
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            **(kwargs | dict(sticking=stick_val)),
        )

    @classmethod
    def from_molecule(
        cls,
        name: str,
        *,
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)] = 1.0,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs: Any,
    ) -> Self:
        from ase.build import molecule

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
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs: Any,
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
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs: Any,
    ) -> Self:
        from graphatoms.utils import rdutils as rdtool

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
    def geometry_type(self) -> "IDEAL_GAS_GEOMETRY_OPTIONS":
        """Return ``"monatomic"``, ``"linear"`` or ``"nonlinear"``."""
        if self.natoms == 0:
            raise ValueError("Cannot determine geometry_type of an empty Gas.")
        if self.natoms == 1:
            return "monatomic"
        if self.natoms == 2:
            return "linear"
        centered = self.positions - self.positions.mean(axis=0)
        s = np.linalg.svd(centered, compute_uv=False)
        if s.size < 2 or s[1] <= _LINEAR_SVD_TOL * max(float(s[0]), 1.0):
            return "linear"
        return "nonlinear"

    def get_anchor_candidates(
        self,
        mode: Literal["auto", "com"] | Sequence[int] = "auto",
    ) -> list[tuple[int, ...]]:
        """Return symmetry-reduced adsorption anchor candidates for this gas."""
        n = self.natoms
        if n == 0:
            return []
        if isinstance(mode, str):
            if mode == "com":
                return [()]
            if mode != "auto":
                raise ValueError(
                    "mode must be 'auto', 'com', or atom indices; "
                    f"got {mode!r}."
                )
        else:
            idx = tuple(int(i) for i in mode)
            if any(i < 0 or i >= n for i in idx):
                raise IndexError(
                    f"Anchor indices {idx} out of bounds for Gas of size {n}."
                )
            return [idx]

        if n == 1:
            return [(0,)]

        centered = self.positions - self.positions.mean(axis=0)
        s = np.linalg.svd(centered, compute_uv=False)
        is_linear = s.size < 2 or s[1] <= _LINEAR_SVD_TOL * max(
            float(s[0]), 1.0
        )
        is_planar = (
            n >= 3
            and not is_linear
            and (s.size < 3 or s[2] <= 0.05 * max(float(s[0]), 1.0))
        )

        atom_hashes = self.hashes
        seen_single: set[str] = set()
        singles: list[tuple[int, ...]] = []
        has_heavy = bool(np.any(self.numbers > 1))
        for i in range(n):
            if has_heavy and int(self.numbers[i]) == 1 and n > 2:
                continue
            h = atom_hashes[i]
            if h not in seen_single:
                seen_single.add(h)
                singles.append((i,))
        for i in range(n):
            h = atom_hashes[i]
            if h not in seen_single:
                seen_single.add(h)
                singles.append((i,))

        bidentate: list[tuple[int, ...]] = []
        if self.pair is not None and self.P.size:
            seen_pair: set[tuple[str, str]] = set()
            for u, v in self.P.tolist():
                if has_heavy and (
                    int(self.numbers[u]) == 1 or int(self.numbers[v]) == 1
                ):
                    continue
                hp = (
                    (atom_hashes[u], atom_hashes[v])
                    if atom_hashes[u] <= atom_hashes[v]
                    else (atom_hashes[v], atom_hashes[u])
                )
                if hp not in seen_pair:
                    seen_pair.add(hp)
                    bidentate.append((int(u), int(v)))

        out: list[tuple[int, ...]] = []
        if is_linear or is_planar:
            out.append(())
        out.extend(singles)
        out.extend(bidentate)
        if not (is_linear or is_planar):
            out.append(())
        return out

    @cached_property
    def rotational_symmetry_number(self) -> int:
        """Rotational symmetry number sigma, from the molecular point group."""
        if self.symmetry_number is not None:
            return int(self.symmetry_number)
        if self.natoms < 2:
            return 1
        from pymatgen.core.structure import Molecule as PmgMol
        from pymatgen.symmetry.analyzer import PointGroupAnalyzer

        mol = PmgMol(self.numbers.tolist(), self.positions)
        with _WARNINGS_LOCK, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return int(PointGroupAnalyzer(mol).get_rotational_symmetry_number())

    @cached_property
    def total_spin(self) -> float:
        """Total electronic spin ``S`` used by the ideal-gas model.

        Uses ``spin`` when explicitly provided. Otherwise defaults to ``1.0``
        for O2 (triplet ground state), ``0.5`` for odd-electron neutral
        radicals (e.g. H, OH, NO, CH3), and ``0.0`` for even-electron species.
        """
        if self.spin is not None:
            return float(self.spin)
        if self.natoms == 2 and np.all(self.numbers == 8):
            return 1.0
        if int(np.sum(self.numbers)) % 2 == 1:
            return 0.5
        return 0.0

    def _expected_vib_modes(self) -> int:
        geom = self.geometry_type
        if geom == "monatomic":
            return 0
        if geom == "linear":
            return max(0, 3 * self.natoms - 5)
        return max(0, 3 * self.natoms - 6)

    def _clamped_gas_vib_energies(self, fqmin: float) -> np.ndarray:
        """Select real vibrational modes and apply Truhlar ``fqmin`` floor.

        Rather than deleting low-frequency modes (< ``fqmin``) before passing
        them to ``IdealGasThermo`` (which crashes when real torsions lie below
        ``fqmin`` or for gas-phase TS), selects the ``n_vib`` highest positive
        modes (or all positive modes for a TS with ``n_vib - 1`` real modes)
        and clamps any mode below ``fqmin`` up to ``fqmin``.
        """
        n_vib = self._expected_vib_modes()
        if n_vib == 0:
            return np.empty(0, dtype=float)
        if self.frequencies is None:
            raise ValueError(
                "Ideal-gas thermochemistry for polyatomic molecules requires "
                "`frequencies` (cm^-1)."
            )
        freqs = np.asarray(self.frequencies, dtype=float).ravel()
        pos_freqs = np.sort(freqs[freqs > 0.0])
        selected = pos_freqs[-n_vib:] if pos_freqs.size >= n_vib else pos_freqs
        floor = abs(float(fqmin))
        clamped = np.maximum(selected, floor)
        return clamped * invcm

    @validate_call
    def _get_thermo(self, fqmin: PositiveFloat = 10.0) -> Any:
        from ase.thermochemistry import IdealGasThermo

        evib = self._clamped_gas_vib_energies(float(fqmin))
        return IdealGasThermo(
            atoms=Atoms(self.numbers, self.positions),
            vib_energies=evib,  # type: ignore
            geometry=self.geometry_type,
            symmetrynumber=self.rotational_symmetry_number,
            potentialenergy=self.E,
            ignore_imag_modes=True,
            natoms=self.natoms,
            spin=self.total_spin,
            vib_selection="all",
        )

    @validate_call
    @override
    def get_vibrational_energy_contribution(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculate the vibrational internal energy change ``0 -> T`` (eV)."""
        evib = self._clamped_gas_vib_energies(float(fqmin))
        if evib.size == 0 or float(temp) == 0.0:
            return 0.0
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return float(
            thermo.get_vib_energy_contribution(temperature=float(temp))
        )

    @validate_call
    @override
    def get_vibrational_entropy_contribution(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculate the vibrational entropy contribution (eV/K)."""
        evib = self._clamped_gas_vib_energies(float(fqmin))
        if evib.size == 0 or float(temp) == 0.0:
            return 0.0
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return float(
            thermo.get_vib_entropy_contribution(
                temperature=float(temp),
                return_list=False,
            )  # type: ignore
        )

    @pydantic.validate_call
    @override
    def get_enthalpy(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: NonNegativeFloat = 300,
    ) -> float:
        """Calculate the enthalpy in the ideal gas approximation (eV).

        Args:
            fqmin: Low-frequency Truhlar floor in cm^-1. Defaults to 10.0.
            temp: Temperature in Kelvin. Defaults to 300.

        Returns:
            Ideal-gas enthalpy in eV.
        """
        if float(temp) == 0.0:
            evib = self._clamped_gas_vib_energies(float(fqmin))
            return float(self.E + 0.5 * float(np.sum(evib)))
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return float(
            thermo.get_enthalpy(temperature=float(temp), verbose=False)
        )

    @pydantic.validate_call
    @override
    def get_entropy(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: PositiveFloat = 300.0,
        pressure: PositiveFloat = 101325.0,
    ) -> float:
        """Calculate the entropy in the ideal gas approximation (eV/K).

        Args:
            fqmin: Low-frequency Truhlar floor in cm^-1. Defaults to 10.0.
            temp: Temperature in Kelvin (strictly positive). Defaults to 300.0.
            pressure: Pressure in Pa (strictly positive; defaults to 101325 Pa
                = 1 atm; pass ``100000.0`` for IUPAC 1 bar standard state).

        Returns:
            Ideal-gas entropy in eV/K.
        """
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return float(
            thermo.get_entropy(
                temperature=float(temp),
                pressure=float(pressure),
                verbose=False,
            )
        )

    @pydantic.validate_call
    @override
    def get_free_energy(
        self,
        *,
        fqmin: PositiveFloat = 10.0,
        temp: PositiveFloat = 300.0,
        pressure: PositiveFloat = 101325.0,
    ) -> float:
        """Calculate the Gibbs free energy in the ideal gas approximation (eV).

        Args:
            fqmin: Low-frequency Truhlar floor in cm^-1. Defaults to 10.0.
            temp: Temperature in Kelvin (strictly positive). Defaults to 300.0.
            pressure: Pressure in Pa (strictly positive; defaults to 101325 Pa
                = 1 atm; pass ``100000.0`` for IUPAC 1 bar standard state).

        Returns:
            Ideal-gas Gibbs free energy in eV.
        """
        thermo: IdealGasThermo = self._get_thermo(fqmin=fqmin)  # type: ignore
        return float(
            thermo.get_gibbs_energy(
                temperature=float(temp),
                pressure=float(pressure),
                verbose=False,
            )
        )

    @override
    def get_key_for_metadata(self, *args: Any, **kwargs: Any) -> str:
        """Return metadata key with ``use_positions_uuid`` forced to False."""
        kwargs.pop("use_positions_uuid", None)
        return super().get_key_for_metadata(use_positions_uuid=False, **kwargs)
