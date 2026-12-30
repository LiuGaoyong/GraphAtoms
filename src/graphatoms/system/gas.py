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
# Absolute perpendicular-distance tolerance (Angstrom) for linear molecules
# and out-of-plane tolerance for planar molecules. Bounded independently of
# chain length so long bent molecules (e.g. H-(C#C)_8-OH) are never classified
# as linear.
_LINEAR_MAX_PERP_TOL = 0.05
_PLANAR_MAX_OOP_TOL = 0.10
# Threshold (cm^-1) below which a negative frequency is counted as a genuine
# imaginary transition-state mode rather than translational/rotational noise.
_TS_IMAG_FREQ_THRESHOLD = -50.0
# Common open-shell monatomic ground-state total spins S (Hund's rule).
_MONATOMIC_GROUND_SPIN: dict[int, float] = {
    6: 1.0,  # C (3P)
    7: 1.5,  # N (4S)
    8: 1.0,  # O (3P)
    14: 1.0,  # Si (3P)
    15: 1.5,  # P (4S)
    16: 1.0,  # S (3P)
}
# Common even-electron triplet molecular ground states (sorted atomic numbers).
_TRIPLET_MOLECULE_NUMS: frozenset[tuple[int, ...]] = frozenset(
    {
        (5, 5),  # B2
        (1, 7),  # NH
        (1, 1, 6),  # CH2 (triplet ground state)
        (8, 8),  # O2
        (16, 16),  # S2
    }
)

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
        if self.spin is not None:
            two_s = 2.0 * float(self.spin)
            if not np.isfinite(two_s) or abs(two_s - round(two_s)) > 1e-9:
                raise ValueError(
                    "spin must be a half-integer (2*S integer), "
                    f"got {self.spin}."
                )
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
    def _unwrapped_positions(self) -> np.ndarray:
        """Return MIC-unwrapped Cartesian coordinates for periodic Gas cells."""
        pos = np.asarray(self.positions, dtype=float)
        if not self.is_periodic or len(pos) <= 1:
            out = pos.copy()
            out.setflags(write=False)
            return out
        from graphatoms.system._tags import _unwrap_periodic_cluster_positions

        unwrapped = _unwrap_periodic_cluster_positions(self)
        unwrapped.setflags(write=False)
        return unwrapped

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
            geometry=self._unwrapped_positions,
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
        pos = self._unwrapped_positions
        centered = pos - pos.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=True)
        axis = vt[0]
        proj = centered @ axis
        perp = centered - proj[:, None] * axis[None, :]
        max_perp = float(np.max(np.linalg.norm(perp, axis=1)))
        if max_perp <= _LINEAR_MAX_PERP_TOL:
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

        pos = self._unwrapped_positions
        centered = pos - pos.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=True)
        is_linear = self.geometry_type == "linear"
        max_oop = float(np.max(np.abs(centered @ vt[2])))
        is_planar = n >= 3 and not is_linear and max_oop <= _PLANAR_MAX_OOP_TOL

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

        mol = PmgMol(
            self.numbers.tolist(),
            self._unwrapped_positions,
            charge_spin_check=False,
        )
        with _WARNINGS_LOCK, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return int(PointGroupAnalyzer(mol).get_rotational_symmetry_number())

    @cached_property
    def total_spin(self) -> float:
        """Total electronic spin ``S`` used by the ideal-gas model.

        Uses ``spin`` when explicitly provided. Otherwise defaults to Hund's
        rule ground states for common catalytic open-shell atoms (C, N, O, Si,
        P, S) and triplets (O2, S2, B2, NH, CH2), ``0.5`` for odd-electron
        neutral radicals (H, OH, NO, CH3, ...), and ``0.0`` otherwise.
        """
        if self.spin is not None:
            return float(self.spin)
        if self.natoms == 1:
            z0 = int(self.numbers[0])
            if z0 in _MONATOMIC_GROUND_SPIN:
                return _MONATOMIC_GROUND_SPIN[z0]
        sorted_nums = tuple(sorted(int(z) for z in self.numbers.tolist()))
        if sorted_nums in _TRIPLET_MOLECULE_NUMS:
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

    def _selected_gas_vib_freqs(self) -> np.ndarray:
        """Select genuine positive vibrational frequencies (in cm^-1).

        When full ``3N`` Hessian frequencies are supplied for a gas-phase
        transition state (with ``n_imag`` genuine imaginary modes below
        ``_TS_IMAG_FREQ_THRESHOLD``), reserves ``n_vib - n_imag`` positive
        vibrational modes so small positive translational/rotational numerical
        noise (e.g. ``+0.3 .. +5 cm^-1``) is never promoted into a real
        vibrational mode.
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
        if np.any(~np.isfinite(freqs)):
            raise ValueError("frequencies must contain only finite values.")
        pos_freqs = np.sort(freqs[freqs > 0.0])
        target_n = n_vib
        if freqs.size > n_vib:
            n_imag = int(np.sum(freqs < _TS_IMAG_FREQ_THRESHOLD))
            if n_imag > 0:
                target_n = max(0, n_vib - n_imag)
        if target_n == 0:
            return np.empty(0, dtype=float)
        return (
            pos_freqs[-target_n:] if pos_freqs.size >= target_n else pos_freqs
        )

    def _clamped_gas_vib_energies(
        self, fqmin: float, *, clamp: bool = True, drop: bool = False
    ) -> np.ndarray:
        """Return selected vibrational energies (eV), clamped or dropped."""
        selected = self._selected_gas_vib_freqs()
        if selected.size == 0:
            return np.empty(0, dtype=float)
        floor = abs(float(fqmin))
        if drop:
            selected = selected[selected >= floor]
        elif clamp:
            selected = np.maximum(selected, floor)
        return selected * invcm

    @validate_call
    @override
    def _get_thermo(
        self,
        fqmin: PositiveFloat = 10.0,
        *,
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "clamp",
        clamp_vib: bool = True,
    ) -> Any:
        from ase.thermochemistry import IdealGasThermo

        effective_clamp = clamp_vib and low_freq_treatment == "clamp"
        effective_drop = clamp_vib and low_freq_treatment == "drop"
        evib = self._clamped_gas_vib_energies(
            float(fqmin), clamp=effective_clamp, drop=effective_drop
        )
        return IdealGasThermo(
            atoms=Atoms(self.numbers, self._unwrapped_positions),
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
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> float:
        """Calculate the vibrational internal energy change ``0 -> T`` (eV).

        Following Truhlar's quasi-harmonic convention, ``fqmin`` is applied
        only to vibrational entropy; ZPE and vibrational thermal energy use
        unclamped genuine frequencies.
        """
        evib = self._clamped_gas_vib_energies(float(fqmin), clamp=False)
        if evib.size == 0 or float(temp) == 0.0:
            return 0.0
        thermo: IdealGasThermo = self._get_thermo(
            fqmin=fqmin,
            clamp_vib=False,
            low_freq_treatment=low_freq_treatment,
        )  # type: ignore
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
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "clamp",
        grimme_alpha: PositiveFloat = 4.0,
        grimme_b_av: PositiveFloat = 1e-44,
    ) -> float:
        """Calculate the vibrational entropy contribution (eV/K)."""
        if float(temp) == 0.0:
            return 0.0
        if low_freq_treatment == "grimme":
            freqs = self._selected_gas_vib_freqs()
            return self._grimme_qrrho_entropy(
                freqs,
                float(temp),
                float(fqmin),
                alpha=float(grimme_alpha),
                b_av=float(grimme_b_av),
            )
        clamp = low_freq_treatment == "clamp"
        drop = low_freq_treatment == "drop"
        evib = self._clamped_gas_vib_energies(
            float(fqmin), clamp=clamp, drop=drop
        )
        if evib.size == 0:
            return 0.0
        thermo: IdealGasThermo = self._get_thermo(
            fqmin=fqmin,
            clamp_vib=True,
            low_freq_treatment=low_freq_treatment,
        )  # type: ignore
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
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "drop",
    ) -> float:
        """Calculate the enthalpy in the ideal gas approximation (eV).

        Following Truhlar's quasi-harmonic convention, ZPE and enthalpy use
        unclamped genuine vibrational frequencies.

        Args:
            fqmin: Low-frequency Truhlar floor in cm^-1 (retained for API
                symmetry; applied only to entropy). Defaults to 10.0.
            temp: Temperature in Kelvin. Defaults to 300.
            low_freq_treatment: Low-frequency mode treatment.

        Returns:
            Ideal-gas enthalpy in eV.
        """
        if float(temp) == 0.0:
            evib = self._clamped_gas_vib_energies(float(fqmin), clamp=False)
            return float(self.E + 0.5 * float(np.sum(evib)))
        thermo: IdealGasThermo = self._get_thermo(
            fqmin=fqmin,
            clamp_vib=False,
            low_freq_treatment=low_freq_treatment,
        )  # type: ignore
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
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "clamp",
        grimme_alpha: PositiveFloat = 4.0,
        grimme_b_av: PositiveFloat = 1e-44,
    ) -> float:
        """Calculate the entropy in the ideal gas approximation (eV/K).

        Args:
            fqmin: Low-frequency Truhlar floor in cm^-1. Defaults to 10.0.
            temp: Temperature in Kelvin (strictly positive). Defaults to 300.0.
            pressure: Pressure in Pa (strictly positive; defaults to 101325 Pa
                = 1 atm; pass ``100000.0`` for IUPAC 1 bar standard state).
            low_freq_treatment: ``"clamp"`` (default Truhlar), ``"drop"``, or
                ``"grimme"`` (Grimme quasi-RRHO vibrational entropy).
            grimme_alpha: Damping exponent for ``low_freq_treatment="grimme"``.
            grimme_b_av: Average moment of inertia (kg m^2) for Grimme qRRHO.

        Returns:
            Ideal-gas entropy in eV/K.
        """
        if low_freq_treatment == "grimme":
            thermo: IdealGasThermo = self._get_thermo(
                fqmin=fqmin, clamp_vib=False, low_freq_treatment="grimme"
            )  # type: ignore
            s_total = float(
                thermo.get_entropy(
                    temperature=float(temp),
                    pressure=float(pressure),
                    verbose=False,
                )
            )
            s_vib_harm = float(
                thermo.get_vib_entropy_contribution(
                    temperature=float(temp), return_list=False
                )  # type: ignore
            )
            s_vib_qrrho = self.get_vibrational_entropy_contribution(
                fqmin=fqmin,
                temp=temp,
                low_freq_treatment="grimme",
                grimme_alpha=grimme_alpha,
                grimme_b_av=grimme_b_av,
            )
            return float(s_total - s_vib_harm + s_vib_qrrho)
        thermo = self._get_thermo(
            fqmin=fqmin, clamp_vib=True, low_freq_treatment=low_freq_treatment
        )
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
        low_freq_treatment: Literal["drop", "clamp", "grimme"] = "clamp",
        grimme_alpha: PositiveFloat = 4.0,
        grimme_b_av: PositiveFloat = 1e-44,
    ) -> float:
        """Calculate the Gibbs free energy in the ideal gas approximation (eV).

        Computed as ``H(T) - T * S(T, P)`` using unclamped genuine frequencies
        for ``H(T)`` and Truhlar-clamped (or Grimme qRRHO) frequencies for
        ``S(T, P)``.

        Args:
            fqmin: Low-frequency Truhlar floor in cm^-1. Defaults to 10.0.
            temp: Temperature in Kelvin (strictly positive). Defaults to 300.0.
            pressure: Pressure in Pa (strictly positive; defaults to 101325 Pa
                = 1 atm; pass ``100000.0`` for IUPAC 1 bar standard state).
            low_freq_treatment: Vibrational entropy treatment.
            grimme_alpha: Damping exponent for ``low_freq_treatment="grimme"``.
            grimme_b_av: Average moment of inertia (kg m^2) for Grimme qRRHO.

        Returns:
            Ideal-gas Gibbs free energy in eV.
        """
        h_val = self.get_enthalpy(
            fqmin=fqmin, temp=temp, low_freq_treatment=low_freq_treatment
        )
        s_val = self.get_entropy(
            fqmin=fqmin,
            temp=temp,
            pressure=pressure,
            low_freq_treatment=low_freq_treatment,
            grimme_alpha=grimme_alpha,
            grimme_b_av=grimme_b_av,
        )
        return float(h_val - float(temp) * s_val)

    @override
    def get_key_for_metadata(self, *args: Any, **kwargs: Any) -> str:
        """Return metadata key with ``use_positions_uuid`` forced to False."""
        kwargs.pop("use_positions_uuid", None)
        return super().get_key_for_metadata(use_positions_uuid=False, **kwargs)
