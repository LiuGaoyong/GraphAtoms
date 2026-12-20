import threading
import warnings
from collections.abc import Mapping, Sequence
from functools import cached_property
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
        from graphatoms.utils import rdutils as rdtool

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
        sticking: Annotated[float, Field(ge=0, le=1, strict=True)]
        | None = None,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        if sticking is None:
            raw_stick = atoms.info.get("sticking")
            stick_val = 1.0 if raw_stick is None else float(raw_stick)
        else:
            stick_val = sticking
        return super().from_ase(
            atoms=atoms,
            parse_bonds=parse_bonds,
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            **(kwargs | dict(sticking=stick_val)),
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
        """Return "monatomic", "linear" or "nonlinear", independent of order."""
        if self.natoms == 1:
            return "monatomic"
        centered = self.positions - self.positions.mean(axis=0)
        s = np.linalg.svd(centered, compute_uv=False)
        # All atoms lie on one line iff the point cloud has rank 1.
        if s.size < 2 or s[1] <= 1e-3 * max(float(s[0]), 1.0):
            return "linear"
        return "nonlinear"

    def get_anchor_candidates(
        self,
        mode: Literal["auto", "com"] | Sequence[int] = "auto",
    ) -> list[tuple[int, ...]]:
        """Return symmetry-reduced adsorption anchor candidates for this gas.

        Each candidate is a tuple of atom indices:
        * ``()`` — centre-of-mass / molecular-plane orientation (side-on for
          linear molecules, flat/face-on for planar molecules like CO2, C2H4
          or benzene);
        * ``(i,)`` — monodentate placement anchored at atom ``i``;
        * ``(i, j)`` — bidentate placement anchored across bonded atoms
          ``(i, j)``.

        Args:
            mode: ``"auto"`` (default), ``"com"``, or an explicit sequence of
                atom indices.
        """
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
        is_linear = s.size < 2 or s[1] <= 1e-3 * max(float(s[0]), 1.0)
        is_planar = (
            n >= 3
            and not is_linear
            and (s.size < 3 or s[2] <= 0.05 * max(float(s[0]), 1.0))
        )

        # Deduplicate atoms by WL environment class.
        atom_hashes = self.hashes
        seen_single: set[str] = set()
        singles: list[tuple[int, ...]] = []
        has_heavy = bool(np.any(self.numbers > 1))
        for i in range(n):
            if has_heavy and int(self.numbers[i]) == 1 and n > 2:
                # For polyatomic molecules with heavy atoms, include at most
                # one representative per heavy class first; H classes follow.
                continue
            h = atom_hashes[i]
            if h not in seen_single:
                seen_single.add(h)
                singles.append((i,))
        # Also include unique H anchors when no heavy atoms or small molecules
        # (e.g. H2O, NH3, CH4) where H-down orientation can be relevant.
        for i in range(n):
            h = atom_hashes[i]
            if h not in seen_single:
                seen_single.add(h)
                singles.append((i,))

        # Unique bonded bidentate heavy-atom pairs (or all pairs if all-H).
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
        with _WARNINGS_LOCK, warnings.catch_warnings():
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
    def _get_thermo(self, fqmin: PositiveFloat = 50.0) -> Any:
        from ase.thermochemistry import IdealGasThermo

        if self.frequencies is None:
            evib = np.array([])
        else:
            cond = self.frequencies >= abs(float(fqmin))
            freqs = self.frequencies[cond]
            evib = freqs * invcm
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
