import json
import warnings
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from functools import cached_property, reduce
from typing import Annotated, Any, Literal, Self, override

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.symbols import Symbols
from igraph import Graph as IGraph
from pandas import DataFrame
from pydantic import Field, ValidationInfo, field_validator, model_validator
from rdkit import Chem
from scipy import sparse as sp

from graphatoms.base import NDArray, OurFrozenModel, numpy_validator
from graphatoms.geometry import bond_list
from graphatoms.geometry.compare import ase_equivalent, pymatgen_equivalent
from graphatoms.geometry.inner_outer import check_atoms_is_inner
from graphatoms.geometry.itlee import (
    ITLIEEResult,
    itlee_check_rows,
    itlee_equiv,
)
from graphatoms.system.atoms import Box, Energetics, Matter, Structure
from graphatoms.system.bonds import (
    BondGraph,
    _subgraph_edges,
    matchmode2nmatch,
    subgraph_isomorphisms_between,
)
from graphatoms.system.subiso import Backend
from graphatoms.utils import rdutils
from graphatoms.utils.bytestool import hash_string


class GasMixin(OurFrozenModel):
    sticking: float | None = Field(default=None, gt=0.0, le=1.0, strict=True)

    @property
    def is_gas(self) -> bool:
        return self.sticking is not None

    @override
    def _string(self) -> str:
        return "GAS" if self.is_gas else ""


class AtomTag(OurFrozenModel):
    is_adsorbate: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_outer: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_core: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_fix: Annotated[NDArray, numpy_validator(bool)] | None = None

    @model_validator(mode="after")
    def __check_atoms(self) -> Self:
        for k in AtomTag.__pydantic_fields__.keys():
            v = getattr(self, k, None)
            if v is not None and len(v) != self.natoms:
                raise ValueError(
                    f"Invalid shape for `{k}`: Len({k})="
                    f"{len(v)} but natoms={self.natoms}."
                )
        if self.is_core is not None and self.is_fix is not None:
            both = np.intersect1d(self.idx_core, self.idx_fix)
            if both.size:
                raise ValueError(
                    "Core atoms cannot be fixed, but atoms "
                    f"{both.tolist()} are in both `is_core` and `is_fix`."
                )
        if self.natoms and self.nfix == self.natoms:
            raise ValueError("All atoms are fixed.")
        return self

    @cached_property
    def idx_core(self) -> np.ndarray:
        if self.is_core is None:
            return np.array([])
        else:
            return np.unique(np.where(self.is_core))

    @cached_property
    def idx_fix(self) -> np.ndarray:
        if self.is_fix is None:
            return np.array([])
        else:
            return np.unique(np.where(self.is_fix))

    @cached_property
    def idx_outer(self) -> np.ndarray:
        if self.is_outer is None:
            return np.array([])
        else:
            return np.unique(np.where(self.is_outer))

    @cached_property
    def idx_adsorbate(self) -> np.ndarray:
        if self.is_adsorbate is None:
            return np.array([])
        else:
            return np.unique(np.where(self.is_adsorbate))

    @override
    def _string(self) -> str:
        return ",".join(
            [
                f"#C={self.ncore}",
                f"#F={self.nfix}",
                f"#A={len(self.idx_adsorbate)}",
                f"#O={len(self.idx_outer)}",
            ]
        )

    @cached_property
    @abstractmethod
    def natoms(self) -> int: ...

    @property
    def nfix(self) -> int:
        return len(self.idx_fix)

    @property
    def ncore(self) -> int:
        return len(self.idx_core)

    @property
    def nmoved(self) -> int:
        return self.natoms - self.nfix


class SysGraph(BondGraph, Structure, AtomTag, GasMixin):
    """Frozen dataclass for chemical graph representation.

    Attributes:
        Z (numbers): Atomic numbers.
        R (positions): Atomic positions.
        CN: Coordination numbers.
        P (pair): Bond pair indices.
        S (shift): Bond shift indices.
        D (distance): Bond distances.
        B (box): Simulation box (periodic systems).
        E (energy): System energy.
        FQ (frequencies): Vibrational frequencies.
    """

    distance: Annotated[NDArray, numpy_validator("float32", (-1,))] | None = (
        None
    )

    @field_validator("distance", mode="after")
    @classmethod
    def __check_distance(
        cls, value: np.ndarray | None, info: ValidationInfo
    ) -> np.ndarray | None:
        """Check `distance` against the input bond rows of `pair`.

        The `pair` field is declared before `distance`, so `info.data` still
        holds the raw (not yet canonicalized) rows here.
        """
        pair = info.data.get("pair")
        ninput = 0 if pair is None else len(pair)
        if value is not None and len(value) != ninput:
            raise ValueError(
                f"Invalid shape for `distance`: Len(distance)="
                f"{len(value)} but the number of bond rows is {ninput}."
            )
        return value

    @override
    def _after_pair_canonicalized(self, take: np.ndarray) -> None:
        """Keep `distance` row aligned when `pair` rows are reordered."""
        if self.distance is not None:
            object.__setattr__(
                self, "distance", np.asarray(self.distance)[take]
            )

    @override
    @classmethod
    def from_str(cls, data: str, **kw) -> Self:
        return cls.from_dict(json.loads(data), **kw)

    @override
    def _string(self) -> str:
        lst: list[str] = [
            Structure._string(self),
            BondGraph._string(self),
        ]
        if self.is_gas:
            lst.insert(0, GasMixin._string(self))
        lst.append(AtomTag._string(self))
        return ",".join(lst)

    ###################################################
    #               Canonical key (distance aware)
    ###################################################
    @staticmethod
    def _check_distance_digits(distance_digits: int) -> None:
        """Validate the decimal-place argument used by the key methods."""
        if isinstance(distance_digits, bool) or not isinstance(
            distance_digits, int
        ):
            raise ValueError(
                "The `distance_digits` must be an integer, but "
                f"{distance_digits!r} got."
            )
        if distance_digits < 0:
            raise ValueError(
                "The `distance_digits` must be non-negative, but "
                f"{distance_digits} got."
            )

    def get_bond_distance_from_positions(self) -> np.ndarray:
        """Return the minimum-image bond lengths, row aligned with `pair`.

        The values are computed from :attr:`positions` and :attr:`pair`, so
        they stay consistent with the geometry, and periodic systems use the
        minimum image convention.  Use them to fill :attr:`distance`

        >>> lengths = obj.get_bond_distance_from_positions()
        >>> obj = type(obj).from_dict({**obj.to_dict(), "distance": lengths})
        """
        if self.pair is None:
            raise ValueError("The `pair` is None, so there are no bonds.")
        delta = self.positions[self.target] - self.positions[self.source]
        if self.is_periodic:
            # Naive rounding of fractional coordinates is only the minimum
            # image for orthorhombic cells; `find_mic` is exact for any cell
            # and leaves non-periodic axes untouched.
            # ASE annotates `pbc` as bool but accepts a per-axis (3,) array.
            delta, _ = find_mic(
                delta,
                self.ase_cell,
                pbc=self.ase_pbc,  # type: ignore[arg-type]
            )
        return np.linalg.norm(delta, axis=1).astype("float32")

    def get_distance_signature(self, distance_digits: int = 2) -> str:
        """Return a permutation-invariant signature of the bond lengths.

        Every atom contributes the sorted multiset of its incident bond
        lengths, and the per-atom strings are sorted before hashing.  Both
        steps are multiset operations, so the signature ignores the atom
        ordering and the bond ordering entirely — attaching distances by
        canonical position instead would only be defined up to
        ``Aut(coloured graph)`` and would therefore break relabeling
        invariance.

        Args:
            distance_digits (int, optional): decimal places the bond lengths
                are rounded to.  Defaults to 2.

        Returns:
            str: the hash of the bond-length signature.
        """
        if self.distance is None:
            raise ValueError(
                "The `distance` is None, so no distance signature is "
                "available. Fill it with `get_bond_distance_from_positions()`."
            )
        self._check_distance_digits(distance_digits)
        quantized = np.round(self.distance.astype("float64"), distance_digits)
        colour = np.asarray(self.get_igcolor(return_str=True))
        per_atom: list[list[str]] = [[] for _ in range(self.natoms)]
        for (i, j), d in zip(self.P, quantized, strict=True):
            # Fixed width: concatenating variable width floats is ambiguous
            # ("1.2" + "3.4" vs "1.23" + "4"). The bond's element pair is part
            # of the text, so swapping the lengths of a C-O and a C-H bond
            # changes the signature.
            a, b = sorted((str(colour[int(i)]), str(colour[int(j)])))
            text = f"{a}~{b}:{d:08.{distance_digits}f}"
            per_atom[int(i)].append(text)
            per_atom[int(j)].append(text)
        return hash_string(
            "\n".join(
                sorted(
                    f"{colour[k]}#" + "|".join(sorted(items))
                    for k, items in enumerate(per_atom)
                )
            )
        )

    @override
    def get_canonical_key(
        self,
        method: Literal["bliss", "nauty", "weisfeiler_lehman"] | str = "bliss",
        distance_digits: int | None = None,
    ) -> str:
        """Return the canonical key for the system.

        Args:
            method (Literal["bliss", "weisfeiler_lehman"] | str, optional):
                The canonicalization algorithm.  Defaults to "bliss".
            distance_digits (int | None, optional): decimal places the bond
                lengths are rounded to before they join the key.  ``None``
                (the default) keeps the key purely topological, i.e. the
                value is exactly :meth:`BondGraph.get_canonical_key`.

        Returns:
            str: the canonical key.

        Note:
            :attr:`hash` never passes ``distance_digits``, so two structures
            that agree on the coloured topology but differ in bond length
            keep the same ``hash`` and only part ways here.

            The result is a *bond-length decorated* topological key, not a
            3D structure key: enantiomers and conformers with equal bond
            lengths still collapse.
        """
        if distance_digits is None:
            return super().get_canonical_key(method)
        if self.distance is None:
            raise ValueError(
                "The `distance` is None, so `distance_digits` cannot be used. "
                "Fill it with `get_bond_distance_from_positions()` first."
            )
        self._check_distance_digits(distance_digits)
        if method == "weisfeiler_lehman":
            labels = self._weisfeiler_lehman_labels(
                hash_depth=3,
                distance=self.distance,
                distance_digits=distance_digits,
            )
            return hash_string(",".join(sorted(str(i) for i in labels)))
        elif method in ("bliss", "nauty"):
            # Sum of two strings: the baseline node-coloured key, plus the
            # permutation-invariant bond-length signature.
            return hash_string(
                super().get_canonical_key(method)
                + self.get_distance_signature(distance_digits)
            )
        raise ValueError(f"Unknown method for `get_canonical_key`: {method}")

    ###################################################
    #               Equivalence helpers
    ###################################################
    def get_itlee_colors(
        self,
        *,
        fields: tuple[str, ...] = (
            "numbers",
            "is_core",
            "is_fix",
            "is_adsorbate",
        ),
    ) -> np.ndarray:
        """Return composite colors used by the ITLEE matcher.

        Missing optional fields are skipped.  Callers comparing two
        objects should pass the same ``fields`` tuple to both sides.
        """
        columns: list[np.ndarray] = []
        for field in fields:
            value = getattr(self, field, None)
            if value is None:
                continue
            array = np.asarray(value)
            if array.ndim != 1 or len(array) != self.natoms:
                raise ValueError(
                    f"Field {field!r} has invalid shape {array.shape}."
                )
            columns.append(np.asarray(array, dtype=str))
        if not columns:
            return np.zeros(self.natoms, dtype=str)
        return np.asarray(
            ["|".join(items) for items in zip(*columns, strict=True)]
        )

    def get_itlee_equiv(
        self,
        other: "SysGraph",
        tolerance: float,
        *,
        other_tolerance: float | None = None,
        fields: tuple[str, ...] = ("numbers",),
        allow_reflection: bool = False,
        max_branches: int = 200_000,
    ) -> ITLIEEResult | None:
        """Return the ITLEE result if ``self`` and ``other`` are equivalent.

        Both objects must have the same number of atoms.  The effective
        tolerance is ``min(tolerance, other_tolerance)`` when
        ``other_tolerance`` is provided, following Williams (2024).
        """
        if not isinstance(other, SysGraph):
            return None
        if len(self) != len(other):
            return None
        if self.is_periodic or other.is_periodic:
            # ITLEE compares raw Cartesian point clouds. An atom wrapped to
            # the other side of the cell moves by a lattice vector, so the
            # same periodic structure could be reported as different.
            raise NotImplementedError(
                "ITLEE equivalence is not supported for periodic systems; "
                'use method="graph" or compare a non-periodic Cluster.'
            )
        delta = (
            float(tolerance)
            if other_tolerance is None
            else min(float(tolerance), float(other_tolerance))
        )
        if delta <= 0:
            raise ValueError("tolerance must be positive.")
        return itlee_equiv(
            self.positions,
            other.positions,
            delta,
            ref_colors=self.get_itlee_colors(fields=fields),
            cur_colors=other.get_itlee_colors(fields=fields),
            allow_reflection=allow_reflection,
            max_branches=max_branches,
        )

    def is_equivalent(
        self,
        other: "SysGraph",
        *,
        method: Literal["graph", "itlee", "ase", "pymatgen"] = "graph",
        tolerance: float | None = None,
        other_tolerance: float | None = None,
        use_hash_bucket: bool = True,
        fields: tuple[str, ...] = ("numbers",),
        allow_reflection: bool = False,
        verify_graph: bool = True,
        max_branches: int = 200_000,
        geometry_kwargs: Mapping[str, Any] | None = None,
    ) -> bool:
        """Check equivalence using either graph topology or ITLEE.

        ``method="graph"`` compares the coloured bond graph.  The graph
        hash is used as a fast necessary-condition veto, not as the
        equality criterion; when ``verify_graph`` is True an igraph
        isomorphism check gives the final answer.

        ``method="itlee"`` compares equal-sized coloured point clouds with
        the ITLEE L2 criterion.  It never compares objects of different
        sizes; use :meth:`BondGraph.get_match_mode` for pattern-to-system
        matching.

        ``method="ase"`` and ``method="pymatgen"`` compare the 3D structures
        with ASE's ``SymmetryEquivalenceCheck`` or pymatgen's
        ``StructureMatcher``/``HungarianOrderMatcher`` (see
        :mod:`graphatoms.geometry.compare`).  They ignore the bond graph and
        the graph hash; pass their options through ``geometry_kwargs``.
        """
        if not isinstance(other, SysGraph):
            return False
        if len(self) != len(other):
            return False
        if not np.array_equal(np.sort(self.numbers), np.sort(other.numbers)):
            return False

        if method == "graph":
            if use_hash_bucket and self.hash != other.hash:
                return False
            if not verify_graph:
                return True
            if self.coordination is not None and other.coordination is not None:
                color1 = self.node_colors.tolist()
                color2 = other.node_colors.tolist()
            else:
                color1, color2 = self.numbers, other.numbers
            return bool(
                self.get_igraph().isomorphic_vf2(
                    other.get_igraph(),
                    color1=color1,
                    color2=color2,
                )
            )
        elif method == "itlee":
            if tolerance is None:
                raise ValueError(
                    "method='itlee' requires a positive tolerance."
                )
            if use_hash_bucket and self.hash != other.hash:
                return False
            return (
                self.get_itlee_equiv(
                    other,
                    tolerance,
                    other_tolerance=other_tolerance,
                    fields=fields,
                    allow_reflection=allow_reflection,
                    max_branches=max_branches,
                )
                is not None
            )
        elif method == "ase":
            return ase_equivalent(self, other, **(geometry_kwargs or {}))
        elif method == "pymatgen":
            return pymatgen_equivalent(self, other, **(geometry_kwargs or {}))
        else:
            raise ValueError(f"Unknown equivalence method: {method!r}.")

    @cached_property
    def smarts(self) -> str:
        """Get the SMILES string of this object."""
        fml = self.symbols.get_chemical_formula("metal", True)
        if self.is_adsorbate is None or np.sum(self.is_adsorbate) == 0:
            return f"{fml}-{self.hash}"
        else:
            idxs = np.concatenate(np.where(self.is_adsorbate))
            idxs = np.unique(np.append(idxs, self.get_neighbors(idxs)))
            idxs_lst: list[int] = idxs.tolist()
            igraph: IGraph = self.get_igraph()
            with warnings.catch_warnings():
                # Fragments of the adsorbate may be disconnected; igraph then
                # warns and returns an empty path, which is the wanted result.
                warnings.filterwarnings(
                    "ignore",
                    message="Couldn't reach some vertices",
                    category=RuntimeWarning,
                )
                for idx in idxs_lst:
                    this_idxs = igraph.get_shortest_paths(idx, idxs_lst)
                    this_idxs = np.concatenate(this_idxs)
                    idxs = np.append(idxs, this_idxs)
            subgraph: IGraph = _subgraph_edges(igraph, idxs)
            adj = sp.coo_matrix(subgraph.get_adjacency_sparse())
            source, target = adj.coords
            rdmol: rdutils.RDMol = rdutils.get_rdmol(
                # numbers=np.where(self.is_adsorbate, self.numbers, 0),
                numbers=self.numbers,
                source=source,
                target=target,
            )
            fragments = Chem.GetMolFrags(rdmol, asMols=True)  # type: ignore
            largest_frag = max(
                fragments,
                default=rdmol,
                key=lambda m: m.GetNumAtoms(),
            )
            # MolToSmarts writes atoms in input order, so renumber them by
            # their canonical rank first; otherwise the string depends on
            # the atom order of the system.
            largest_frag.UpdatePropertyCache(strict=False)
            rank = list(Chem.CanonicalRankAtoms(largest_frag, breakTies=True))
            new_order = sorted(range(len(rank)), key=rank.__getitem__)
            largest_frag = Chem.RenumberAtoms(largest_frag, new_order)
            return Chem.MolToSmarts(largest_frag)  # type: ignore

    def get_key_for_metadata(self, use_positions_uuid: bool = False) -> str:
        """Return the storage key ``"<formula>-<bliss key>[-<positions>]"``.

        The key uses the BLISS canonical key, which is complete for the
        coloured bond graph: two structures share it only if their graphs are
        isomorphic. The WL :attr:`hash` is not used here because 3 rounds of
        WL cannot separate some regular graphs (e.g. cyclohexane and two
        cyclopropanes), which would make different molecules collide.

        Note: Do not use ``use_positions_uuid`` if you want to reuse records
        across geometries.
        """
        symbols: Symbols = Symbols(self.numbers)
        fml: str = symbols.get_chemical_formula("metal")
        key = self.get_canonical_key("bliss")
        if use_positions_uuid:
            geometry: np.ndarray = self.positions
            # Round to 2 decimal places, so the max difference
            # between two atoms is 0.01*sqrt(3) i.e. 0.0173 Angstrom
            x = np.char.rjust(np.char.mod("%.2f", geometry[:, 0]), 20)
            y = np.char.rjust(np.char.mod("%.2f", geometry[:, 1]), 20)
            z = np.char.rjust(np.char.mod("%.2f", geometry[:, 2]), 20)
            pos_str = "".join(reduce(np.char.add, [x, y, z, " \n"]))
            return f"{fml}-{key}-{hash_string(pos_str)}"
        else:
            return f"{fml}-{key}"

    @override
    def get_match_mode(  # type: ignore
        self,
        pattern: "SysGraph",
        algorithm: Literal["lad", "vf2"] = "lad",
        return_match_target: bool = True,
        only_number_color: bool = False,
        only_count: bool = False,
        *,
        use_itlee: bool = False,
        tolerance: float | None = None,
        other_tolerance: float | None = None,
        verify_exact: bool = True,
        relax_coordination: bool = True,
        allow_reflection: bool = False,
        return_metrics: bool = False,
        max_branches: int = 200_000,
        backend: Backend = "igraph",
        induced: bool = True,
    ) -> int | None | np.ndarray | list[tuple[np.ndarray, float]]:
        """Match two pattern by subisomorphisms algorithm.

        Args:
            pattern (AtomsPattern): the target pattern(small).
            algorithm (Literal["lad", "vf2"], optional): the igraph
                algorithm; other backends always use VF2.  Defaults to
                "lad".
            backend: ``"igraph"``, ``"rustworkx"``, ``"networkx"`` or
                ``"rdkit"``.  Atoms are coloured by atomic number and
                coordination number.
            induced: Require induced subgraphs. Defaults to True.
            return_match_target (bool, optional): wether return matched
                indexes for target pattern. Defaults to True.
            only_number_color (bool, optional): wether only color
                by numbers. Defaults to False.
            only_count (bool, optional): wether only return matching number.
                Defaults to False.
            tolerance (float | None, optional): ITLEE L2 tolerance in
                Angstrom. ``None`` or ``0`` keeps the exact behaviour;
                negative values raise ``ValueError``.
            other_tolerance (float | None, optional): second tolerance;
                the effective value is ``min(tolerance, other_tolerance)``.
            verify_exact (bool, optional): whether to verify exact
                candidates with ITLEE before falling back to the
                element-only colour pass.
            relax_coordination (bool, optional): retry with element-only
                colours when the CN-coloured pass has no valid candidate.
            allow_reflection (bool, optional): allow improper rotations.
            return_metrics (bool, optional): return ``(mapping, rmsd)``
                pairs instead of the legacy numpy match-mode array.  The
                mapping in each pair is a ``(n_pattern,)`` array of target
                indices.
            max_branches (int, optional): ITLEE search branch cap.

        Returns:
            int | None | np.ndarray | list[tuple[np.ndarray, float]]:
                If only_count is True, the result is the integer.
                Otherwise, the result is None when no matching found.
                    If matched, a (N_match, N_pattern)
                    shape numpy.ndarray will be outputed.
                If ``return_metrics`` is True, a list of
                ``(mapping, rmsd)`` tuples is returned instead.
        """
        if use_itlee:
            if self.check_induced_graph():
                raise ValueError(
                    "The target must be a full system (its bonds must match "
                    "its stored coordination)."
                )
            if not pattern.check_induced_graph():
                raise ValueError(
                    "The pattern must be a cut-out with stored coordination "
                    "(e.g. from Cluster.select)."
                )
            return match_itlee(
                pattern=pattern,
                pattern4match=self,
                algorithm=algorithm,
                return_match_target=return_match_target,
                only_number_color=only_number_color,
                only_count=only_count,
                tolerance=tolerance,
                other_tolerance=other_tolerance,
                verify_exact=verify_exact,
                relax_coordination=relax_coordination,
                allow_reflection=allow_reflection,
                return_metrics=return_metrics,
                max_branches=max_branches,
                backend=backend,
                induced=induced,
            )
        else:
            ignored = [
                name
                for name, given in (
                    ("tolerance", tolerance is not None),
                    ("other_tolerance", other_tolerance is not None),
                    ("return_metrics", return_metrics),
                )
                if given
            ]
            if ignored:
                raise ValueError(
                    f"{', '.join(ignored)} only apply to geometric matching; "
                    "pass use_itlee=True to use them."
                )
            return BondGraph.get_match_mode(
                self,
                pattern=pattern,
                algorithm=algorithm,
                return_match_target=return_match_target,
                only_number_color=only_number_color,
                only_count=only_count,
                backend=backend,
                induced=induced,
            )

    def update_adsorption(
        self,
        gas: Atoms,
        *,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        deep: bool = True,
        **kwargs,
    ) -> Self:
        """Update the adsorptionate of this object."""
        dct: dict[str, np.ndarray | None] = dict(
            numbers=np.append(self.numbers, gas.numbers),
            positions=np.vstack([self.positions, gas.positions]),
            cell=self.cell,
            pbc=self.pbc,
        )
        if self.coordination is not None:
            cn = np.zeros(len(gas), dtype=int)
            dct["coordination"] = np.append(self.coordination, cn)
        if self.is_adsorbate is not None:
            is_ads = np.ones(len(gas), dtype=bool)
            dct["is_adsorbate"] = np.append(self.is_adsorbate, is_ads)
        if self.is_outer is not None:
            is_outer = np.ones(len(gas), dtype=bool)
            dct["is_outer"] = np.append(self.is_outer, is_outer)
        if self.is_core is not None:
            is_core = np.ones(len(gas), dtype=bool)
            dct["is_core"] = np.append(self.is_core, is_core)
        if self.is_fix is not None:
            is_fix = np.zeros(len(gas), dtype=bool)
            dct["is_fix"] = np.append(self.is_fix, is_fix)

        obj = self.from_dict(dct, parse_bonds=parse_bonds)
        if self.distance is not None and obj.pair is not None:
            # Keep the field alive so that `update_geometry` recomputes it for
            # the rebonded structure instead of silently dropping it.
            obj = obj.from_dict(
                {
                    **obj.to_dict(),
                    "distance": obj.get_bond_distance_from_positions(),
                }
            )
        return obj.update_geometry(
            obj.positions,
            parse_bonds=parse_bonds,
            deep=deep,
            **kwargs,
        )

    @override
    def update_geometry(
        self,
        new_positions: np.ndarray,
        *,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        deep: bool = True,
        exclude_energetics: bool = True,
        **kwargs,
    ) -> Self:
        """Return a copy with new positions and a re-derived bond graph.

        Args:
            new_positions: ``(natoms, 3)`` positions in Angstrom.
            parse_bonds: How to re-infer bonds for the new geometry.
            deep: Deep-copy the intermediate object.
            exclude_energetics: Energy, forces and frequencies describe the
                old geometry, so they are dropped by default. Pass False to
                keep them.
        """
        dct = self.to_dict(
            exclude_bond_attibutes=True,
            exclude_energetics=exclude_energetics,
            exclude={
                "positions",
                "coordination",
            },
        )
        dct["positions"] = new_positions
        new = SysGraph.from_dict(
            dct,
            parse_bonds=parse_bonds,
        ).model_copy(deep=deep)
        assert new.coordination is None
        new_dct = new.to_dict()
        if self.distance is not None and new.pair is not None:
            # `distance` is derived from `positions`, so it is excluded above
            # and recomputed here instead of being carried over stale.
            new_dct["distance"] = new.get_bond_distance_from_positions()
        if self.coordination is not None:
            assert self.is_fix is not None and self.nfix != 0, (
                "The number of fixed atoms is 0. Please provide `is_fix`."
            )
            new_dct["coordination"] = np.where(self.is_fix, self.CN, new.CN)
        return self.from_dict(new_dct)

    ###################################################
    # from/to dict

    @override
    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        parse_bonds: Mapping[str, Any] | None = None,
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        if parse_bonds is not None and len(parse_bonds) == 0:
            parse_bonds = None
        if parse_atoms_is_outer_or_not:
            assert parse_bonds is not None, (
                "parse_bonds must be provided "  #
                "when parse_atoms_is_outer_or_not is True"
            )
        dct = {k: v for k, v in data.items()}
        obj = cls.model_validate(dct | kwargs)
        dct: dict[str, np.ndarray | float] = obj.to_dict()
        ndata: int = len(dct)

        # parse bonds pair index
        if obj.pair is None and parse_bonds is not None:
            atoms = Atoms(
                numbers=obj.numbers,
                positions=obj.positions,
                pbc=obj.ase_pbc,
                cell=obj.ase_cell,
            )
            m = sp.coo_matrix(bond_list(atoms=atoms, **parse_bonds))
            dct["pair"] = pair = np.column_stack(m.coords)
            if np.any(pair[:, 0] == pair[:, 1]):
                raise RuntimeError(
                    "The `pair` should not contain self-loop bonds. It "
                    "is typically caused by the structure is periodic "
                    "and contains too less atoms (bulk? surface? etc). "
                )
            order = np.asarray(m.data, dtype=int)
            if not np.all(order == 1):
                dct["order"] = order
        else:
            pair = obj.P
        assert isinstance(pair, np.ndarray)
        if pair.size == 0:
            pair = None

        if len(dct) != ndata:
            obj = super().from_dict(dct, **kwargs)
        if parse_atoms_is_outer_or_not:
            if obj.pair is None:
                raise RuntimeError(
                    "pair must be provided "  #
                    "when parse_bonds_outer is True"
                )
            # `MATRIX` stores each bond once; the inner/outer test needs every
            # neighbour of each atom, so pass the symmetric matrix.
            sym = sp.csr_matrix(obj.MATRIX + obj.MATRIX.T)
            is_outer: np.ndarray = np.logical_not(
                check_atoms_is_inner(
                    numbers=obj.numbers,
                    geometry=obj.positions,
                    adjacency_csr_symmetric=sym,
                    cell=obj.ase_cell,
                )
            )
            obj = obj.model_copy(update={"is_outer": is_outer})

        return obj

    @override
    def to_dict(
        self,
        *,
        exclude_none: bool = True,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
        exclude_computed_fields: bool = True,
        numpy_ndarray_compatible: bool = True,
        numpy_convert_to_list: bool = False,
        exclude_bond_attibutes: bool = False,
        exclude_energetics: bool = False,
        pyarrow_compatible: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        exclude = kwargs.pop("exclude", set())
        return super().to_dict(
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
            exclude_computed_fields=exclude_computed_fields,
            exclude=(
                exclude
                | (
                    set()
                    if not exclude_energetics
                    else set(Energetics.__pydantic_fields__.keys())
                )
                | (
                    set()
                    if not exclude_bond_attibutes
                    else (
                        set(BondGraph.__pydantic_fields__.keys())
                        - set(Matter.__pydantic_fields__.keys())
                        | {"distance"}
                    )
                )
            ),
            numpy_ndarray_compatible=numpy_ndarray_compatible,
            numpy_convert_to_list=numpy_convert_to_list,
            pyarrow_compatible=pyarrow_compatible,
            **kwargs,
        )

    # from/to ASE
    @classmethod
    def from_ase(
        cls,
        atoms: Atoms,
        *,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs,
    ) -> Self:
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                idx_fix = constraint.index
                array = np.arange(len(atoms))
                kwargs["is_fix"] = np.isin(array, idx_fix)
                break
        return cls.from_dict(
            Structure._ase2dct(atoms=atoms, **kwargs),
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            parse_bonds=parse_bonds,
            **kwargs,
        )

    def to_ase(
        self,
        *,
        exclude_energetics: bool = False,
        exclude_bond_attibutes: bool = False,
        **kwargs,
    ) -> Atoms:
        atoms = Atoms(
            numbers=self.numbers,
            positions=self.positions,
            pbc=self.ase_pbc,
            cell=self.ase_cell,
            info=self.to_dict(
                exclude_none=True,
                exclude_computed_fields=True,
                exclude_bond_attibutes=exclude_bond_attibutes,
                exclude_energetics=exclude_energetics,
                exclude=(
                    {"positions", "is_fix"}
                    | Box.__pydantic_fields__.keys()
                    | Matter.__pydantic_fields__.keys()
                ),
                numpy_ndarray_compatible=True,
                numpy_convert_to_list=False,
            ),
        )
        if self.is_fix is not None and self.nfix != 0:
            atoms.set_constraint(FixAtoms(mask=self.is_fix))
        return atoms

    ###################################################
    # from/to igraph
    @classmethod
    @override
    def from_igraph(cls, graph: IGraph, **kwargs) -> Self:
        dct: dict[str, Any] = {
            k: graph[k]
            for k in cls.__pydantic_fields__
            if k in graph.attributes()
        }
        # for atom attribute
        df = graph.get_vertex_dataframe()
        assert len(df.columns) >= 4, df.columns
        assert "numbers" in df.columns, df.columns
        R_KEYS = [f"positions_{k}" for k in "xyz"]
        assert all(k in df.columns for k in R_KEYS), df.columns  # type: ignore
        dct["numbers"] = df["numbers"].to_numpy()
        dct["positions"] = df[R_KEYS].to_numpy()
        per_atom = set(AtomTag.__pydantic_fields__) | {"coordination"}
        for k in set(df.columns[4:]) & per_atom:
            dct[k] = df[k].to_numpy()
        # for bond attribute
        df = graph.get_edge_dataframe()
        assert len(df.columns) >= 2, df.columns
        pair = df[df.columns[:2]].to_numpy()
        attrs = {
            k: df[k].to_numpy()
            for k in set(df.columns[2:]) & {"order", "distance"}
            if bool(df[k].notna().to_numpy().any())
        }
        # igraph stores each bond once regardless of directedness.  BondGraph
        # canonicalizes pair to upper-triangular single-direction form in its
        # model_validator, so we just pass the raw edge list here.
        dct["pair"] = pair
        dct.update(attrs)
        return cls.from_dict(dct, **kwargs)

    def to_igraph(self, *args, **kwargs) -> IGraph:
        df_atoms = DataFrame({"numbers": self.numbers})
        for i, k in enumerate("xyz"):
            df_atoms[f"positions_{k}"] = self.positions[:, i]
        for k, v in [("coordination", self.coordination)] + [
            (k, getattr(self, k)) for k in AtomTag.__pydantic_fields__.keys()
        ]:
            if v is not None:
                df_atoms[k] = v
        df_bonds = DataFrame({"source": self.source})
        df_bonds["target"] = self.target
        if self.distance is not None:
            df_bonds["distance"] = self.distance
        G = IGraph.DataFrame(
            edges=df_bonds,
            directed=True,  # use directed graph to avoid duplicate edges
            vertices=df_atoms,
            use_vids=True,
        )
        for k in (
            Box.__pydantic_fields__.keys()
            | Energetics.__pydantic_fields__.keys()
        ):
            v = getattr(self, k)
            if v is not None:
                G[k] = v
        undirected = G.as_undirected()
        if self.distance is not None:
            # `as_undirected()` drops the edge attributes, so attach them on
            # the undirected graph, keyed by the bond instead of relying on
            # the edge order surviving.
            lengths = {
                (int(i), int(j)): float(d)
                for (i, j), d in zip(self.P, self.distance, strict=True)
            }
            undirected.es["distance"] = np.asarray(
                [lengths[tuple(sorted(e))] for e in undirected.get_edgelist()],
                dtype="float32",
            )
        return undirected

    @override
    @classmethod
    def SUPPORTED_CONVERT_FORMATS(cls) -> Sequence[str]:
        # result = ("ase", "pygdata", "igraph", "networkx", "rustworkx")
        return tuple(super().SUPPORTED_CONVERT_FORMATS()) + ("ase", "igraph")


def _get_subisomorphisms(
    pattern: BondGraph,
    target: BondGraph,
    only_number_color: bool,
    algorithm: Literal["lad", "vf2"],
    backend: Backend,
    induced: bool,
) -> np.ndarray:
    """Return subgraph isomorphism mappings for the given colours."""
    return subgraph_isomorphisms_between(
        pattern,
        target,
        backend=backend,
        algorithm=algorithm,
        induced=induced,
        only_number_color=only_number_color,
    )


def _filter_matches_by_itlee(
    pattern: SysGraph,
    target: SysGraph,
    matches: list[list[int]] | np.ndarray,
    tolerance: float,
    *,
    allow_reflection: bool,
) -> list[tuple[np.ndarray, float]]:
    """Keep graph embeddings whose geometry passes the ITLEE criterion."""
    if not hasattr(pattern, "positions") or not hasattr(target, "positions"):
        raise TypeError(
            "tolerance requires SysGraph-like objects with positions."
        )
    n_pattern = len(pattern.numbers)
    rows = np.asarray(matches, dtype=int)
    if rows.size == 0:
        return []
    rows = rows.reshape(-1, n_pattern)
    tree = _bond_tree(pattern)
    ref_positions = _unwrapped_positions(
        pattern, np.arange(n_pattern)[None], tree
    )[0]
    cur_positions = _unwrapped_positions(target, rows, tree)
    # Rows come from a coloured subgraph search, but the colours may be the
    # relaxed (element-only) ones, so the element check is still needed.
    same_z = np.all(target.numbers[rows] == pattern.numbers[None], axis=1)
    valid, rmsd = itlee_check_rows(
        ref_positions,
        cur_positions,
        tolerance,
        allow_reflection=allow_reflection,
    )
    keep = np.flatnonzero(valid & same_z)
    return [(rows[i].copy(), float(rmsd[i])) for i in keep]


def _bond_tree(pattern: BondGraph) -> list[tuple[int, int]]:
    """Return ``(parent, child)`` pattern vertex pairs in BFS order.

    The edges form a spanning forest of the pattern bond graph.  Roots of
    later components get ``parent = 0``.
    """
    g = pattern.get_igraph()
    seen = np.zeros(pattern.natoms, dtype=bool)
    tree: list[tuple[int, int]] = []
    for root in range(pattern.natoms):
        if seen[root]:
            continue
        vids, _, parents = g.bfs(root)
        for v in vids:
            seen[v] = True
            if v != 0:
                p = parents[v]
                tree.append((0 if p == v else int(p), int(v)))
    return tree


def _unwrapped_positions(
    obj: SysGraph, rows: np.ndarray, tree: list[tuple[int, int]]
) -> np.ndarray:
    """Return ``(n_rows, k, 3)`` positions of each row as one compact cluster.

    For periodic systems the atoms are placed one bond at a time along
    ``tree`` (see :func:`_bond_tree`): each child takes the minimum image of
    its bond to the already placed parent.  A matched cluster that crosses
    the cell boundary therefore stays in one piece, as long as each bond is
    shorter than half the cell.
    """
    raw = np.asarray(obj.positions, dtype=float)[rows]
    if not obj.is_periodic or not tree:
        return raw
    out = raw.copy()
    cell, pbc = obj.ase_cell, obj.ase_pbc
    for parent, child in tree:
        delta, _ = find_mic(
            raw[:, child] - out[:, parent],
            cell,
            pbc=pbc,  # type: ignore[arg-type]
        )
        out[:, child] = out[:, parent] + delta
    return out


def _build_match_result(
    matches: list[np.ndarray],
    n_target: int,
    n_pattern: int,
    *,
    return_match_target: bool,
) -> np.ndarray:
    rows = np.asarray(matches, dtype=int)
    if rows.size == 0:
        return np.empty((0, n_target if return_match_target else n_pattern))
    rows = rows.reshape(-1, n_pattern)
    if not return_match_target:
        return rows
    result = -np.ones(shape=(len(rows), n_target), dtype=int)
    result[
        np.column_stack([np.arange(len(rows))] * n_pattern),
        rows,
    ] = np.arange(n_pattern, dtype=int)
    return result


def match_itlee(
    pattern: SysGraph,  # small graph
    pattern4match: SysGraph,  # big graph
    algorithm: Literal["lad", "vf2"] = "lad",
    return_match_target: bool = True,
    only_number_color: bool = False,
    only_count: bool = False,
    *,
    tolerance: float | None = None,
    other_tolerance: float | None = None,
    verify_exact: bool = True,
    relax_coordination: bool = True,
    allow_reflection: bool = False,
    return_metrics: bool = False,
    max_branches: int = 200_000,
    backend: Backend = "igraph",
    induced: bool = True,
) -> int | None | np.ndarray | list[tuple[np.ndarray, float]]:
    """Match two pattern by subisomorphisms algorithm.

    Args:
        pattern (SysGraph): the target pattern(small).
        pattern4match (SysGraph): the pattern(big) for matching.
        algorithm (Literal["lad", "vf2"], optional): the igraph algorithm;
            other backends always use VF2.  Defaults to "lad".
        backend: Graph library for the subgraph search.
        induced: Require induced subgraphs. Defaults to True.
        return_match_target (bool, optional): wether return matched
            indexes for target pattern. Defaults to True.
        only_number_color (bool, optional): wether only color
            by numbers. Defaults to False.
        only_count (bool, optional): wether only return matching number.
            Defaults to False.
        tolerance (float | None, optional): ITLEE L2 tolerance in Angstrom.
            ``None`` or ``0`` keeps the exact behaviour; negative values
            raise ``ValueError``.
        other_tolerance (float | None, optional): second tolerance; the
            effective value is ``min(tolerance, other_tolerance)``.
        verify_exact (bool, optional): verify exact candidates with ITLEE
            before falling back to the element-only colour pass.
        relax_coordination (bool, optional): retry with element-only
            colours when the CN-coloured pass has no valid candidate.
        allow_reflection (bool, optional): allow improper rotations.
        return_metrics (bool, optional): return ``(mapping, rmsd)`` pairs;
            the mapping is a ``(n_pattern,)`` array of target indices.
        max_branches (int, optional): ITLEE search branch cap.  It is
            accepted for API symmetry; the current checker does not search.

    Returns:
        int | None | np.ndarray | list[tuple[np.ndarray, float]]:
            If only_count is True, the result is the integer.
            Otherwise, the result is None when no matching found.
                If matched, a (N_match, N_pattern)
                shape numpy.ndarray will be outputed.
            If ``return_metrics`` is True, a list of ``(mapping, rmsd)``
            tuples is returned instead.
    """
    cls: type = BondGraph
    msg = "The `{:s}` must be a `BondGraph` instance."
    if not isinstance(pattern, cls):
        raise TypeError(msg.format("pattern"))
    if not isinstance(pattern4match, cls):
        raise TypeError(msg.format("pattern4match"))
    n_pattern = len(pattern.numbers)
    n_target = len(pattern4match.numbers)
    if n_target < n_pattern:
        raise ValueError(
            f"Pattern(N={n_pattern}) is too big !!! Target(N={n_target})."
        )

    def search(number_only: bool) -> np.ndarray:
        return _get_subisomorphisms(
            pattern,
            pattern4match,
            number_only,
            algorithm,
            backend,
            induced,
        )

    delta: float | None = None
    if tolerance is not None:
        if float(tolerance) < 0:
            raise ValueError("tolerance must be non-negative.")
        if float(tolerance) > 0:
            delta = (
                float(tolerance)
                if other_tolerance is None
                else min(float(tolerance), float(other_tolerance))
            )
            if delta <= 0:
                raise ValueError("tolerance must be positive.")

    if delta is None:
        out = search(only_number_color)
        if len(out) == 0:
            return None
        if only_count:
            # Count on the (n_match, n_pattern) layout; the target layout
            # stores pattern indices, which `matchmode2nmatch` cannot count.
            return matchmode2nmatch(np.asarray(out, dtype=int))
        return _build_match_result(
            [np.asarray(row, dtype=int) for row in out],
            n_target,
            n_pattern,
            return_match_target=return_match_target,
        )

    # (is_exact, colour by atomic number only)
    passes: list[tuple[bool, bool]] = [(True, only_number_color)]
    if (not only_number_color) and relax_coordination:
        passes.append((False, True))

    metrics: list[tuple[np.ndarray, float]] = []
    for is_exact, number_only in passes:
        out = search(number_only)
        if len(out) == 0:
            continue
        if (not is_exact) or verify_exact or return_metrics:
            metrics = _filter_matches_by_itlee(
                pattern,
                pattern4match,
                out,
                delta,
                allow_reflection=allow_reflection,
            )
        else:
            metrics = [
                (np.asarray(row, dtype=int), float("nan")) for row in out
            ]
        if len(metrics) > 0:
            break

    if len(metrics) == 0:
        return None
    if return_metrics:
        return metrics
    matches = [mapping for mapping, _ in metrics]
    if only_count:
        return matchmode2nmatch(np.asarray(matches, dtype=int))
    return _build_match_result(
        matches,
        n_target,
        n_pattern,
        return_match_target=return_match_target,
    )


# class NetworkXConverter(IGraphConverter):
#     def to_networkx(self, *args, **kwargs) -> NXGraph:
#         return self.to_igraph(*args, **kwargs).to_networkx()

#     @classmethod
#     def from_networkx(cls, graph: NXGraph, **kwargs) -> Self:
#         return cls.from_igraph(graph=Graph.from_networkx(graph), **kwargs)


# class RustworkXConverter(IGraphConverter):
#     def to_rustworkx(self) -> RXGraph:
#         graph = self.to_igraph()
#         # Ref: https://github.com/igraph/python-igraph/blob/main/src/igraph/io/libraries.py#L1-L70
#         G = RXGraph(
#             multigraph=False,
#             attrs={x: graph[x] for x in graph.attributes()},
#         )
#         G.add_nodes_from([v.attributes() for v in graph.vs])
#         G.add_edges_from((e.source, e.target, e.attributes())
#                           for e in graph.es)
#         return G

#     @classmethod
#     def from_rustworkx(cls, graph: RXGraph, **kwargs) -> Self:
#         df_nodes = DataFrame(graph.nodes())
#         source, target = np.asarray(graph.edge_list(), dtype=int).T
#         df_edges0 = DataFrame({"i": source, "j": target})
#         df_edges1 = DataFrame(graph.edges())
#         df_edges = pd_concat(
#             [df_edges0, df_edges1],
#             ignore_index=True,
#             axis="columns",
#         )
#         df_edges.columns = list(df_edges0.columns) + list(df_edges1.columns)
#         igraph = Graph.DataFrame(df_edges, False, df_nodes, True)
#         for k, v in graph.attrs.items():  # attr is dict type
#             if k in cls.__pydantic_fields__ and v is not None:
#                 igraph[k] = v
#         return cls.from_igraph(graph=igraph, **kwargs)


# class PyTorchGeometricConverter(Base):
#     @classmethod
#     def from_pygdata(cls, data: DataPyG, **kwargs) -> Self:
#         assert data.pos is not None and "numbers" in data.keys()
#         dct: dict[str, Any] = {
#             "positions": data.pos.numpy(force=True),
#             "pair": (
#                 data.edge_index.numpy(force=True).T
#                 if data.edge_index is not None
#                 else None
#             ),
#         } | {
#             k: data[k].numpy(force=True)
#             if isinstance(data[k], torch.Tensor)
#             else data[k]
#             for k in set(cls.__pydantic_fields__.keys()) & set(data.keys())
#             if k not in ("positions", "pair")
#         }
#         return cls.from_dict(dct, **kwargs)

#     def to_pygdata(self) -> DataPyG:
#         #  UserWarning: The given NumPy array is not writable, and
#         #   PyTorch does not support non-writable tensors. This means
#         #   writing to this tensor will result in undefined behavior.
#         #   You may want to copy the array to protect its data or make it
#         #   writable before converting it to a tensor. This type of warning
#         #   will be suppressed for the rest of this program. (Triggered
#         #       internally at /pytorch/torch/csrc/utils/tensor_numpy.cpp:203.)
#         with warnings.catch_warnings():
#             warnings.filterwarnings("ignore", category=UserWarning)
#             conn = np.column_stack([self.source, self.target])
#             result = DataPyG(
#                 pos=torch.from_numpy(self.positions),
#                 edge_index=torch.from_numpy(conn.astype(int).T),
#             )
#             for k, v in self.to_dict(
#                 mode="python",
#                 exclude_none=True,
#                 exclude_computed_fields=True,
#                 exclude={"positions", "pair"},
#                 numpy_ndarray_compatible=True,
#                 numpy_convert_to_list=False,
#             ).items():
#                 if isinstance(v, np.ndarray):
#                     dtype_name: str = v.dtype.name
#                     if dtype_name.startswith("uint"):
#                         if dtype_name != "uint8":
#                             d = dtype_name[1:]
#                             v = v.astype(d)
#                     result[k] = torch.from_numpy(v)
#                 elif np.isscalar(v) or isinstance(v, list | tuple):
#                     result[k] = v
#                 else:
#                     raise TypeError(f"{k}(type={type(v)}: {v}")
#         result.validate(raise_on_error=True)
#         return result

#     def get_active_subgraph(self, k: ArrayLike) -> Self:
#         """Return the edge subgraph only active nodes included."""
#         data = self.to_pygdata()
#         na, nb = data.num_nodes, data.num_edges
#         if na is None or na == 0:
#             # raise KeyError(f"Got zero node PyG Data object: {data}")
#             return self
#         elif nb is None or nb == 0:
#             # raise KeyError(f"Got zero edge PyG Data object: {data}")
#             return self
#         elif data.edge_index is None:
#             return self
#         else:
#             i, j = data.edge_index.numpy(force=True)
#             subset = self.get_index(k=k, n=na)
#             mask = torch.from_numpy(np.isin(i, subset) & np.isin(j, subset))
#             subpygdata = data.edge_subgraph(mask)  # shallow copy
#             return self.from_pygdata(data=subpygdata)

#     def get_edge_subgraph(self, k: ArrayLike) -> Self:
#         data = self.to_pygdata()
#         n = data.num_edges
#         if n is None or n == 0:
#             # raise KeyError(f"Got zero edge PyG Data object: {data}")
#             return self
#         else:
#             subset = torch.from_numpy(self.get_mask_or_index(k=k, n=n))
#             subpygdata = data.edge_subgraph(subset)  # shallow copy
#             return self.from_pygdata(data=subpygdata)

#     def get_induced_subgraph(self, k: ArrayLike) -> Self:
#         data = self.to_pygdata()
#         n = data.num_nodes
#         if n is None or n == 0:
#             # raise KeyError(f"Got zero node PyG Data object: {data}")
#             return self
#         else:
#             subset = torch.from_numpy(self.get_mask_or_index(k=k, n=n))
#             subpygdata = data.subgraph(subset)  # shallow copy
#             return self.from_pygdata(data=subpygdata)

#     def get_k_hop_subgraph(self, k: ArrayLike, num_hops: int = 1) -> Self:
#         k_hop_neighbor = self.get_k_hop_neighbor(k, num_hops=num_hops)
#         if k_hop_neighbor.size == 0:
#             raise KeyError(
#                 "The number of nodes or edges is zero. Input: self="
#                 f"{repr(self)}, k={repr(k)}, num_hops={repr(num_hops)}."
#             )
#         else:
#             return self.get_k_hop_subgraph(k_hop_neighbor)

#     def get_k_hop_neighbor(self, k: ArrayLike,
#               num_hops: int = 1) -> np.ndarray:
#         data = self.to_pygdata()
#         n = data.num_nodes
#         if data.edge_index is None or n is None or n == 0:
#             # raise KeyError("Unsupported: PyG.Data without edge.")
#             # raise KeyError(f"Got zero node PyG Data object: {data}")
#             return np.asarray([], dtype=int)
#         else:
#             subset, _, _, _ = k_hop_subgraph(
#                 torch.from_numpy(self.get_index(k=k, n=n)),
#                 num_hops=num_hops,
#                 edge_index=data.edge_index,
#                 relabel_nodes=False,
#                 num_nodes=n,
#                 directed=False,
#             )
#             return subset.numpy(force=True).astype(int)


# if __name__ == "__main__":
def test_benchmark_convert() -> None:
    from collections import defaultdict
    from time import perf_counter

    from ase.cluster import Octahedron
    from pandas import DataFrame

    result = defaultdict(dict)
    for n in [8, 12, 16, 20, 25, 32]:
        # [344, 1156, 2736, 5340, 10425, 21856]
        obj = SysGraph.from_ase(Octahedron("Au", n))
        result[n]["natoms"] = len(obj.numbers)
        for mode in (
            "ASE",
            # "PyGData",
            "IGraph",
            # "RustworkX",
            # "NetworkX",
        ):
            t0 = perf_counter()
            for _ in range(10):
                _obj = obj.convert_to(mode.lower())  # type: ignore
                obj.convert_from(_obj, mode.lower())
            result[n][f"{mode}(ms)"] = (perf_counter() - t0) * 1000 / 10
    df = DataFrame(result).T
    df["natoms"] = df["natoms"].astype(int)
    print("\n", df)
    ###########################################################################
    #  "Only To"  ASE(ms)  PyGData(ms)  IGraph(ms)  RustworkX(ms)  NetworkX(ms)
    # 8      344  0.05555      0.21208     3.69529        5.84161      10.37565
    # 12    1156  0.08168      0.28180     5.46619       15.39528      30.21391
    # 16    2736  0.15297      0.57349    10.00264       29.72876      68.21798
    # 20    5340  0.27284      0.92302    15.50519       53.65532     126.72180
    # 25   10425  0.52049      1.56988    30.62596      127.98179     293.56670
    # 32   21856  1.07051      3.15097    61.55693      217.29759     534.46987
    #  ms/natoms  0.00007      0.00026     0.00463        0.01224       0.02626
    #  natoms/ms    13697         3900         215             81            40
    ###########################################################################
    #  "From/To"  ASE(ms)  PyGData(ms)  IGraph(ms)  RustworkX(ms)  NetworkX(ms)
    # 8      344  0.21315      0.39355     8.11748       13.46136      17.93142
    # 12    1156  0.19550      0.46889    19.78003       35.43563      55.59955
    # 16    2736  0.20679      0.63878    42.61782       75.81725     126.79931
    # 20    5340  0.21546      0.97900    80.73528      244.69746     313.01750
    # 25   10425  0.24309      1.57129   172.54592      287.59963     524.07426
    # 32   21856  0.32291      3.65045   339.27791      601.12843    1182.83410
    #  ms/natoms  0.00016      0.00038     0.01725        0.03307       0.05157
    #  natoms/ms     6364         2626          58             30            19
    ###########################################################################
