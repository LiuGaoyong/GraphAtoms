"""Core chemical graph representation (:class:`SysGraph`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    Self,
    override,
)

import numpy as np
from ase import Atoms
from ase.symbols import Symbols
from numpy.typing import ArrayLike
from pydantic import ValidationInfo, field_validator
from scipy import sparse as sp

from graphatoms.base import NDArray, numpy_validator
from graphatoms.geometry.compare import ase_equivalent, pymatgen_equivalent
from graphatoms.geometry.itlee import (
    ITLEEReference,
    ITLEEResult,
)
from graphatoms.geometry.neighbors import (
    SpatialNeighborIndex,
    displacements_mic,
)
from graphatoms.system._canonical import (
    canonical_key_from_arrays,
    distance_signature_from_arrays,
)
from graphatoms.system._io import (
    _sysgraph_from_ase,
    _sysgraph_from_dict,
    _sysgraph_from_igraph,
    _sysgraph_to_ase,
    _sysgraph_to_igraph,
)
from graphatoms.system._match_dispatch import (
    _dispatch_get_match_mode,
    _pattern_diameter_bound,
    _restrict_target_sysgraph,
)
from graphatoms.system._mutations import (
    _remove_atoms,
    _split_desorbed_gas,
    _update_adsorption,
    _update_geometry,
    _update_local_geometry,
)
from graphatoms.system._tags import (
    _DEFAULT_PARSE_BONDS,
    AtomTag,
    GasMixin,
    _build_symmetric_csr,
    _unwrap_periodic_cluster_positions,
)
from graphatoms.system.atoms import Box, Energetics, Matter, Structure
from graphatoms.system.bonds import BondGraph
from graphatoms.system.subiso import Backend
from graphatoms.utils.bytestool import hash_string

if TYPE_CHECKING:
    from igraph import Graph as IGraph

    from graphatoms.system.gas import Gas

__all__ = [
    "AtomTag",
    "GasMixin",
    "SysGraph",
]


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

    _allow_periodic_itlee: ClassVar[bool] = False

    distance: Annotated[NDArray, numpy_validator("float32", (-1,))] | None = (
        None
    )

    @field_validator("distance", mode="after")
    @classmethod
    def __check_distance(
        cls, value: np.ndarray | None, info: ValidationInfo
    ) -> np.ndarray | None:
        """Check `distance` against the input bond rows of `pair`."""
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
        """Keep `distance` row aligned and read-only when `pair` is sorted."""
        if self.distance is not None:
            reordered = np.array(
                np.asarray(self.distance)[take], dtype=np.float32, copy=True
            )
            reordered.setflags(write=False)
            object.__setattr__(self, "distance", reordered)

    @override
    @classmethod
    def from_str(cls, data: str, **kw: Any) -> Self:
        if not isinstance(data, str):
            raise TypeError(f"Expected str, got {type(data).__name__}.")
        if not kw:
            return cls.model_validate_json(data)
        base_obj = cls.model_validate_json(data)
        dct = base_obj.to_dict()
        if kw.get("parse_bonds") is not None and "pair" not in kw:
            dct.pop("pair", None)
            dct.pop("distance", None)
            dct.pop("order", None)
        return cls.from_dict(dct, **kw)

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
        """Return the minimum-image bond lengths, row aligned with `pair`."""
        if self.pair is None:
            raise ValueError("The `pair` is None, so there are no bonds.")
        delta = self.positions[self.target] - self.positions[self.source]
        if self.is_periodic:
            delta = displacements_mic(delta, self.ase_cell.array, self.ase_pbc)
        return np.linalg.norm(delta, axis=1).astype("float32")

    def get_distance_signature(self, distance_digits: int = 2) -> str:
        """Return a permutation-invariant signature of the bond lengths."""
        if self.distance is None:
            raise ValueError(
                "The `distance` is None, so no distance signature is "
                "available. Fill it with `get_bond_distance_from_positions()`."
            )
        self._check_distance_digits(distance_digits)
        return distance_signature_from_arrays(
            self.numbers,
            self.CN,
            self.P,
            self.distance,
            distance_digits=distance_digits,
        )

    @override
    def get_canonical_key(
        self,
        method: Literal["bliss", "bliss_sparse", "nauty", "weisfeiler_lehman"]
        | str = "bliss",
        distance_digits: int | None = None,
        *,
        distance_mode: Literal["star", "edge"] = "star",
    ) -> str:
        """Return the canonical key for the system.

        Args:
            method: Canonicalization algorithm (``"bliss"``, ``"bliss_sparse"``,
                ``"nauty"``, or ``"weisfeiler_lehman"``).
            distance_digits: Decimal places the bond lengths are rounded to
                before they join the key. ``None`` keeps the key purely
                topological.
            distance_mode: How quantized bond lengths join BLISS/Nauty keys:
                ``"star"`` (default, v4.1.0 compatible star-multiset signature)
                or ``"edge"`` (exact edge-weighted canonicalization via
                coloured bond-midpoint subdivision).
        """
        if distance_mode not in ("star", "edge"):
            raise ValueError(
                "distance_mode must be 'star' or 'edge', "
                f"got {distance_mode!r}."
            )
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
        if method in ("bliss", "nauty", "bliss_sparse"):
            if distance_mode == "edge":
                return canonical_key_from_arrays(
                    self.numbers,
                    self.P,
                    method=method,
                    coordination=self.coordination,
                    distances=self.distance,
                    distance_digits=distance_digits,
                    distance_mode="edge",
                )
            return hash_string(
                super().get_canonical_key(method)
                + self.get_distance_signature(distance_digits)
            )
        raise ValueError(f"Unknown method for `get_canonical_key`: {method}")

    def get_local_canonical_key(
        self,
        reference: Any = None,
        *,
        is_adsorbate: np.ndarray
        | Sequence[bool]
        | Sequence[int]
        | int
        | None = None,
        substrate_color: Literal["wl", "cn", "element"] = "wl",
        substrate_topology: Literal["none", "binding", "shell"] = "none",
        topology_include_hbond_acceptors: bool = False,
        include_hbonds: bool = True,
        hbond_range: tuple[float, float] = (1.25, 2.20),
        hbond_min_angle: float | None = None,
        parse_bonds: Mapping[str, Any] | None = None,
        pair_overrides: Mapping[tuple[int, int], float] | None = None,
        method: Literal["bliss", "nauty", "wl"] = "bliss",
        return_details: bool = False,
    ) -> Any:
        """Return the local adsorbate-substrate canonical key (or motif)."""
        from graphatoms.system.local_key import local_adsorption_key

        return local_adsorption_key(
            self,
            is_adsorbate=is_adsorbate,
            reference=reference,
            substrate_color=substrate_color,
            substrate_topology=substrate_topology,
            topology_include_hbond_acceptors=topology_include_hbond_acceptors,
            include_hbonds=include_hbonds,
            hbond_range=hbond_range,
            hbond_min_angle=hbond_min_angle,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            method=method,
            return_details=return_details,  # type: ignore[call-overload]
        )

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
        """Return composite colors used by the ITLEE matcher."""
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

    @cached_property
    def _itlee_positions(self) -> np.ndarray:
        """Positions used by ITLEE (MIC-unwrapped for periodic clusters)."""
        arr = (
            np.array(_unwrap_periodic_cluster_positions(self), copy=True)
            if self.is_periodic
            else np.array(self.positions, copy=True)
        )
        arr.setflags(write=False)
        return arr

    @cached_property
    def _itlee_reference(self) -> ITLEEReference:
        """Cached default-colour ITLEE reference invariants."""
        return ITLEEReference(
            self._itlee_positions,
            self.get_itlee_colors(fields=("numbers",)),
        )

    def get_itlee_equiv(
        self,
        other: SysGraph,
        tolerance: float,
        *,
        other_tolerance: float | None = None,
        fields: tuple[str, ...] = ("numbers",),
        allow_reflection: bool = False,
        max_branches: int = 200_000,
    ) -> ITLEEResult | None:
        """Return the ITLEE result if ``self`` and ``other`` are equivalent."""
        if not isinstance(other, SysGraph):
            return None
        if len(self) != len(other):
            return None
        if (self.is_periodic or other.is_periodic) and not (
            self._allow_periodic_itlee and other._allow_periodic_itlee
        ):
            raise NotImplementedError(
                "ITLEE equivalence is not supported for full periodic "
                "systems; use method='graph' or compare a non-periodic "
                "Cluster / periodic Cluster."
            )
        delta = (
            float(tolerance)
            if other_tolerance is None
            else min(float(tolerance), float(other_tolerance))
        )
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError("tolerance must be positive.")
        cur_positions = (
            other._itlee_positions if other.is_periodic else other.positions
        )
        if fields == ("numbers",):
            return self._itlee_reference.equiv(
                cur_positions,
                delta,
                cur_colors=other.get_itlee_colors(fields=fields),
                allow_reflection=allow_reflection,
                max_branches=max_branches,
            )
        reference = ITLEEReference(
            self._itlee_positions, self.get_itlee_colors(fields=fields)
        )
        return reference.equiv(
            cur_positions,
            delta,
            cur_colors=other.get_itlee_colors(fields=fields),
            allow_reflection=allow_reflection,
            max_branches=max_branches,
        )

    def is_equivalent(
        self,
        other: SysGraph,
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
        """Check equivalence using graph topology, ITLEE, ASE, or pymatgen."""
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
            if self.coordination is not None or other.coordination is not None:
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
        if method == "itlee":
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
        if method == "ase":
            return ase_equivalent(self, other, **(geometry_kwargs or {}))
        if method == "pymatgen":
            return pymatgen_equivalent(self, other, **(geometry_kwargs or {}))
        raise ValueError(f"Unknown equivalence method: {method!r}.")

    @cached_property
    def smarts(self) -> str:
        """Get a permutation-invariant SMARTS string of this object."""
        from rdkit import Chem

        from graphatoms.utils import rdutils

        fml = self.symbols.get_chemical_formula("metal", True)
        if self.is_adsorbate is None or np.sum(self.is_adsorbate) == 0:
            return f"{fml}-{self.hash}"
        idxs = np.concatenate(np.where(self.is_adsorbate))
        idxs = np.unique(np.append(idxs, self.get_neighbors(idxs)))
        idxs_lst: list[int] = idxs.tolist()
        igraph: IGraph = self.get_igraph()
        comp_members = np.asarray(igraph.connected_components().membership)
        extra: list[int] = []
        for idx in idxs_lst:
            targets = [
                t
                for t in idxs_lst
                if t > idx and comp_members[t] == comp_members[idx]
            ]
            for target in targets:
                for path in igraph.get_all_shortest_paths(idx, to=target):
                    extra.extend(path)
        if extra:
            idxs = np.append(idxs, np.asarray(extra, dtype=int))
        unique_idxs = np.unique(idxs.astype(int))
        sub_map = np.full(self.natoms, -1, dtype=np.int32)
        sub_map[unique_idxs] = np.arange(len(unique_idxs), dtype=np.int32)
        pair = self.P
        if pair.size:
            u = sub_map[pair[:, 0]]
            v = sub_map[pair[:, 1]]
            keep = (u >= 0) & (v >= 0)
            source = u[keep]
            target = v[keep]
        else:
            source = np.empty(0, dtype=np.int32)
            target = np.empty(0, dtype=np.int32)
        rdmol: rdutils.RDMol = rdutils.get_rdmol(
            numbers=np.asarray(self.numbers)[unique_idxs],
            source=source,
            target=target,
        )
        fragments = Chem.GetMolFrags(rdmol, asMols=True, sanitizeFrags=False)  # type: ignore

        def _canon_frag_smarts(frag: rdutils.RDMol) -> str:
            frag.UpdatePropertyCache(strict=False)
            rank = list(Chem.CanonicalRankAtoms(frag, breakTies=True))
            new_order = sorted(range(len(rank)), key=rank.__getitem__)
            renum = Chem.RenumberAtoms(frag, new_order)
            return str(Chem.MolToSmarts(renum))  # type: ignore

        if not fragments:
            return _canon_frag_smarts(rdmol)
        max_atoms = max(m.GetNumAtoms() for m in fragments)
        tied = [m for m in fragments if m.GetNumAtoms() == max_atoms]
        return min(_canon_frag_smarts(m) for m in tied)

    def get_neighbor_csr(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the read-only ``int32`` symmetric CSR adjacency."""
        return self._neighbor_csr()

    def get_spatial_index(self, cutoff: float = 6.0) -> SpatialNeighborIndex:
        """Build a reusable :class:`SpatialNeighborIndex` for this structure."""
        return SpatialNeighborIndex.from_sysgraph(self, max_cutoff=cutoff)

    def to_array_bundle(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Serialize all model fields into ``(arrays, meta)`` for SHM/IPC."""
        arrays: dict[str, np.ndarray] = {}
        meta: dict[str, Any] = {}
        for name in type(self).model_fields:
            val = getattr(self, name)
            if isinstance(val, np.ndarray):
                arrays[name] = val
            elif val is not None:
                meta[name] = val
        return arrays, meta

    @classmethod
    def from_array_bundle(
        cls,
        arrays: Mapping[str, np.ndarray],
        meta: Mapping[str, Any],
    ) -> Self:
        """Reconstruct a model instance from :meth:`to_array_bundle` output."""
        kwargs: dict[str, Any] = dict(meta)
        kwargs.update(arrays)
        return cls(**kwargs)

    def get_key_for_metadata(
        self,
        use_positions_uuid: bool = False,
        *,
        method: Literal["bliss", "bliss_sparse", "wl", "auto"] = "bliss",
        wl_threshold: int = 2000,
    ) -> str:
        """Return the storage key ``"<formula>-<key>[-<positions>]"``."""
        if method not in ("bliss", "bliss_sparse", "wl", "auto"):
            raise ValueError(
                "method must be 'bliss', 'bliss_sparse', 'wl' or 'auto', "
                f"got {method!r}."
            )
        symbols: Symbols = Symbols(self.numbers)
        fml: str = symbols.get_chemical_formula("metal")
        chosen = (
            ("wl" if self.natoms > int(wl_threshold) else "bliss")
            if method == "auto"
            else method
        )
        if chosen == "wl":
            key = f"wl-{self.hash}"
        else:
            key = self.get_canonical_key(chosen)
        if use_positions_uuid:
            geometry = np.asarray(self.positions, dtype=float)
            geometry = np.where(np.abs(geometry) < 5e-3, 0.0, geometry)
            pos_str = "".join(
                f"{x:20.2f}{y:20.2f}{z:20.2f} \n"
                for x, y, z in geometry.tolist()
            )
            return f"{fml}-{key}-{hash_string(pos_str)}"
        return f"{fml}-{key}"

    @override
    def get_match_mode(  # type: ignore
        self,
        pattern: SysGraph,
        algorithm: Literal["lad", "vf2", "auto"] = "lad",
        return_match_target: bool | Literal["sparse"] = False,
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
        target_subset: ArrayLike | None = None,
        candidate_targets: ArrayLike | None = None,
        changed_atoms: ArrayLike | None = None,
        must_intersect: ArrayLike | None = None,
        nbr_hops: int = 2,
        unique_sites: bool = False,
    ) -> (
        int | np.ndarray | sp.csr_array | list[tuple[np.ndarray, float]] | None
    ):
        """Match ``pattern`` in ``self`` via subgraph isomorphism / ITLEE."""
        return _dispatch_get_match_mode(
            self,
            pattern,
            sysgraph_cls=SysGraph,
            algorithm=algorithm,
            return_match_target=return_match_target,
            only_number_color=only_number_color,
            only_count=only_count,
            use_itlee=use_itlee,
            tolerance=tolerance,
            other_tolerance=other_tolerance,
            verify_exact=verify_exact,
            relax_coordination=relax_coordination,
            allow_reflection=allow_reflection,
            return_metrics=return_metrics,
            max_branches=max_branches,
            backend=backend,
            induced=induced,
            target_subset=target_subset,
            candidate_targets=candidate_targets,
            changed_atoms=changed_atoms,
            must_intersect=must_intersect,
            nbr_hops=nbr_hops,
            unique_sites=unique_sites,
        )

    @classmethod
    def _build_validated(cls, data: Mapping[str, Any]) -> Self:
        """Fast internal constructor for already-normalized array fields."""
        fields = cls.__pydantic_fields__
        prepared: dict[str, Any] = {}
        for k, v in data.items():
            if k not in fields or v is None:
                continue
            if isinstance(v, np.ndarray):
                arr = np.array(v, copy=True) if v.flags.writeable else v
                arr.setflags(write=False)
                prepared[k] = arr
            else:
                prepared[k] = v
        for k, fld in fields.items():
            if k not in prepared:
                prepared[k] = fld.default
        return cls.model_construct(**prepared)

    def _extra_subclass_fields(self, *, deep: bool = False) -> dict[str, Any]:
        """Collect any subclass-defined fields beyond SysGraph's mixins."""
        handled = (
            set(Matter.__pydantic_fields__)
            | set(Box.__pydantic_fields__)
            | set(Energetics.__pydantic_fields__)
            | set(BondGraph.__pydantic_fields__)
            | set(AtomTag.__pydantic_fields__)
            | set(GasMixin.__pydantic_fields__)
            | {"positions", "distance"}
        )
        out: dict[str, Any] = {}
        for k in type(self).__pydantic_fields__:
            if k not in handled:
                val = getattr(self, k)
                if val is not None:
                    out[k] = (
                        np.array(val, copy=deep)
                        if isinstance(val, np.ndarray)
                        else val
                    )
        return out

    def update_local_geometry(
        self,
        new_positions: np.ndarray,
        changed_indices: ArrayLike,
        *,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        update_is_outer: bool = True,
        exclude_energetics: bool = True,
        deep: bool = False,
        spatial_index: SpatialNeighborIndex | None = None,
    ) -> Self:
        """Incrementally update bonds, ``coordination`` and ``is_outer``."""
        return _update_local_geometry(
            self,
            new_positions,
            changed_indices,
            parse_bonds=parse_bonds,
            update_is_outer=update_is_outer,
            exclude_energetics=exclude_energetics,
            deep=deep,
            spatial_index=spatial_index,
        )

    def update_adsorption(
        self,
        gas: Atoms | SysGraph,
        *,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        mark_as_core: bool = False,
        local_update: bool = True,
        deep: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Append adsorbate atoms and update bonds/tags."""
        return _update_adsorption(
            self,
            gas,
            parse_bonds=parse_bonds,
            mark_as_core=mark_as_core,
            local_update=local_update,
            deep=deep,
            **kwargs,
        )

    def add_adsorbate(
        self,
        gas: Atoms | SysGraph,
        positions: np.ndarray | None = None,
        *,
        mark_as_core: bool = False,
        local_update: bool = True,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
    ) -> Self:
        """Add ``gas`` at optional ``positions`` ``(n_gas, 3)``."""
        if positions is not None:
            pos_arr = np.asarray(positions, dtype=float)
            n_gas = len(gas)
            if pos_arr.shape != (n_gas, 3):
                raise ValueError(
                    f"positions must have shape ({n_gas}, 3), "
                    f"got {pos_arr.shape}."
                )
            gas = Atoms(
                numbers=np.asarray(gas.numbers, dtype=int),
                positions=pos_arr,
            )
        return self.update_adsorption(
            gas,
            parse_bonds=parse_bonds,
            mark_as_core=mark_as_core,
            local_update=local_update,
        )

    def remove_atoms(
        self,
        indices_or_mask: ArrayLike,
        *,
        local_update: bool = True,
        update_is_outer: bool = True,
        exclude_energetics: bool = True,
        deep: bool = False,
    ) -> Self:
        """Remove atoms, re-index remaining bonds and locally refresh tags."""
        return _remove_atoms(
            self,
            indices_or_mask,
            local_update=local_update,
            update_is_outer=update_is_outer,
            exclude_energetics=exclude_energetics,
            deep=deep,
        )

    def split_fragments(self) -> list[np.ndarray]:
        """Return connected-component atom index arrays sorted largest first."""
        return [
            np.asarray(comp, dtype=np.intp)
            for comp in self.connected_components
        ]

    def split_desorbed_gas(
        self,
        *,
        require_adsorbate_tag: bool = False,
        sticking: float = 1.0,
    ) -> tuple[Self, list[tuple[np.ndarray, Gas]]]:
        """Detect detached gas fragments disconnected from the main body."""
        return _split_desorbed_gas(
            self,
            require_adsorbate_tag=require_adsorbate_tag,
            sticking=sticking,
        )

    @override
    def update_geometry(
        self,
        new_positions: np.ndarray,
        *,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        deep: bool = True,
        exclude_energetics: bool = True,
        update_is_outer: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Return a copy with new positions and a re-derived bond graph."""
        del kwargs
        return _update_geometry(
            self,
            new_positions,
            sysgraph_cls=SysGraph,
            parse_bonds=parse_bonds,
            deep=deep,
            exclude_energetics=exclude_energetics,
            update_is_outer=update_is_outer,
        )

    ###################################################
    # from/to dict / ASE / igraph
    @override
    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        parse_bonds: Mapping[str, Any] | None = None,
        parse_atoms_is_outer_or_not: bool = False,
        parse_bond_distance: bool = False,
        **kwargs: Any,
    ) -> Self:
        return _sysgraph_from_dict(
            cls,
            data,
            parse_bonds=parse_bonds,
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            parse_bond_distance=parse_bond_distance,
            **kwargs,
        )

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
        exclude_bond_attributes: bool = False,
        exclude_bond_attibutes: bool = False,
        exclude_energetics: bool = False,
        pyarrow_compatible: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        exclude = kwargs.pop("exclude", set())
        drop_bonds = bool(exclude_bond_attributes or exclude_bond_attibutes)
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
                    if not drop_bonds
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

    @classmethod
    def from_ase(
        cls,
        atoms: Atoms,
        *,
        parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
        parse_atoms_is_outer_or_not: bool = False,
        **kwargs: Any,
    ) -> Self:
        return _sysgraph_from_ase(
            cls,
            atoms,
            parse_bonds=parse_bonds,
            parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
            **kwargs,
        )

    def to_ase(
        self,
        *,
        exclude_energetics: bool = False,
        exclude_bond_attributes: bool = False,
        exclude_bond_attibutes: bool = False,
        **kwargs: Any,
    ) -> Atoms:
        del kwargs
        return _sysgraph_to_ase(
            self,
            exclude_energetics=exclude_energetics,
            exclude_bond_attributes=exclude_bond_attributes,
            exclude_bond_attibutes=exclude_bond_attibutes,
        )

    @classmethod
    @override
    def from_igraph(cls, graph: IGraph, **kwargs: Any) -> Self:
        return _sysgraph_from_igraph(cls, graph, **kwargs)

    def to_igraph(self, *args: Any, **kwargs: Any) -> IGraph:
        del args, kwargs
        return _sysgraph_to_igraph(self)

    @override
    @classmethod
    def SUPPORTED_CONVERT_FORMATS(cls) -> Sequence[str]:
        return (*tuple(super().SUPPORTED_CONVERT_FORMATS()), "ase", "igraph")


_REEXPORTS = (
    _build_symmetric_csr,
    _pattern_diameter_bound,
    _restrict_target_sysgraph,
    _unwrap_periodic_cluster_positions,
)
