import json
import warnings
from abc import abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, override

import numpy as np
from ase import Atoms
from ase.data import covalent_radii as COV_R
from ase.geometry import find_mic
from ase.symbols import Symbols
from numpy.typing import ArrayLike
from pydantic import Field, ValidationInfo, field_validator, model_validator
from scipy import sparse as sp

from graphatoms.base import NDArray, OurFrozenModel, numpy_validator
from graphatoms.geometry import bond_list
from graphatoms.geometry.bond_list import (
    _apply_pair_overrides,
    _bond_pairs_raw,
    _normalize_pair_overrides,
)
from graphatoms.geometry.compare import ase_equivalent, pymatgen_equivalent
from graphatoms.geometry.inner_outer import check_atoms_is_inner
from graphatoms.geometry.itlee import (
    ITLEEReference,
    ITLIEEResult,
)
from graphatoms.geometry.neighbors import (
    SpatialNeighborIndex,
    complete_cell,
    k_hop_neighbors,
    mic_pairs_within,
)
from graphatoms.system._canonical import distance_signature_from_arrays
from graphatoms.system.atoms import Box, Energetics, Matter, Structure
from graphatoms.system.bonds import (
    BondGraph,
    _iter_edges,
    count_match_sites,
    deduplicate_match_sites,
    match_rows_to_sparse,
)
from graphatoms.system.itlee_match import match_itlee
from graphatoms.system.subiso import Backend, subgraph_isomorphisms
from graphatoms.utils.bytestool import hash_string

if TYPE_CHECKING:
    from igraph import Graph as IGraph

    from graphatoms.system.gas import Gas


class GasMixin(OurFrozenModel):
    """Marks a gas-phase species through its sticking coefficient."""

    sticking: float | None = Field(default=None, gt=0.0, le=1.0, strict=True)

    @property
    def is_gas(self) -> bool:
        return self.sticking is not None

    @override
    def _string(self) -> str:
        return "GAS" if self.is_gas else ""


class AtomTag(OurFrozenModel):
    """Per-atom boolean tags (adsorbate, outer, core, fixed)."""

    is_adsorbate: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_outer: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_core: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_fix: Annotated[NDArray, numpy_validator(bool)] | None = None

    @model_validator(mode="after")
    def __check_atoms(self) -> Self:
        for k in AtomTag.__pydantic_fields__:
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


def _unwrap_periodic_cluster_positions(obj: "SysGraph") -> np.ndarray:
    """Unwrap a local periodic cluster into one contiguous point cloud.

    Connected components are unwrapped along the bond graph with the minimum
    image convention and then translated by a lattice vector so their
    centroid sits next to the core centroid (or first atom).  This makes
    ITLEE comparison invariant to where a local cluster crosses the cell
    boundary.
    """
    raw = np.asarray(obj.positions, dtype=float)
    if not obj.is_periodic or obj.natoms == 0:
        return raw
    n = obj.natoms
    cell = obj.ase_cell
    pbc = obj.ase_pbc
    out = raw.copy()
    visited = np.zeros(n, dtype=bool)
    adj: list[list[int]] = [[] for _ in range(n)]
    if obj.pair is not None and len(obj.pair):
        for u, v in obj.pair.tolist():
            adj[int(u)].append(int(v))
            adj[int(v)].append(int(u))
    if obj.is_core is not None and obj.ncore > 0:
        core_idx = np.flatnonzero(obj.is_core)
        ref_pt = raw[core_idx].mean(axis=0)
        roots = core_idx.tolist() + list(range(n))
    else:
        ref_pt = raw[0].copy()
        roots = list(range(n))
    for root in roots:
        if visited[root]:
            continue
        visited[root] = True
        out[root] = raw[root]
        members = [root]
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if visited[v]:
                    continue
                visited[v] = True
                delta, _ = find_mic(
                    raw[v] - raw[u],
                    cell,
                    pbc=pbc,  # type: ignore[arg-type]
                )
                out[v] = out[u] + delta
                members.append(v)
                queue.append(v)
        centroid = out[members].mean(axis=0)
        diff, _ = find_mic(
            centroid - ref_pt,
            cell,
            pbc=pbc,  # type: ignore[arg-type]
        )
        shift = ref_pt + diff - centroid
        if np.any(shift != 0.0):
            out[members] += shift
    return out


def _restrict_target_sysgraph(
    target: "SysGraph", indices: np.ndarray
) -> "SysGraph":
    """Return the induced sub-SysGraph on ``indices`` for local matching."""
    idxs = np.asarray(indices, dtype=int)
    n_sel = len(idxs)
    sub_map = np.full(target.natoms, -1, dtype=np.int32)
    sub_map[idxs] = np.arange(n_sel, dtype=np.int32)
    sub_pair: np.ndarray | None = None
    if target.pair is not None and target.P.size:
        if n_sel * 4 < target.natoms:
            indptr, csr_idx = target._neighbor_csr()
            starts = indptr[idxs]
            ends = indptr[idxs + 1]
            deg = ends - starts
            if int(deg.sum()):
                local_u = np.repeat(np.arange(n_sel, dtype=np.int32), deg)
                global_u = idxs[local_u]
                global_v = np.concatenate(
                    [
                        csr_idx[int(s) : int(e)]
                        for s, e in zip(
                            starts.tolist(), ends.tolist(), strict=True
                        )
                        if e > s
                    ]
                )
                local_v = sub_map[global_v]
                keep = (global_v > global_u) & (local_v >= 0)
                if np.any(keep):
                    sub_pair = np.column_stack(
                        [local_u[keep], local_v[keep]]
                    ).astype(np.int32)
        else:
            pair = target.P
            u = sub_map[pair[:, 0]]
            v = sub_map[pair[:, 1]]
            keep = (u >= 0) & (v >= 0)
            if np.any(keep):
                sub_pair = np.column_stack([u[keep], v[keep]]).astype(np.int32)
    dct: dict[str, Any] = {
        "numbers": np.asarray(target.numbers)[idxs],
        "positions": np.asarray(target.positions)[idxs],
    }
    if sub_pair is not None:
        dct["pair"] = sub_pair
    if target.cell is not None and target.pbc is not None:
        dct["cell"] = target.cell
        dct["pbc"] = target.pbc
    return SysGraph.from_dict(dct, parse_bonds=None)


def _aabb_mic_candidates(
    positions: np.ndarray,
    seeds: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Return atom indices that may lie within ``cutoff`` of any seed.

    Uses a zero-KD-tree vectorized box / Cauchy-Schwarz fractional filter
    guaranteed to have zero false negatives for any non-periodic, orthogonal
    or triclinic cell.
    """
    n = len(positions)
    if n == 0 or len(seeds) == 0:
        return np.empty(0, dtype=np.intp)
    periodic = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
    if not np.any(periodic):
        lo = seeds.min(axis=0) - cutoff - 1e-6
        hi = seeds.max(axis=0) + cutoff + 1e-6
        mask = (
            (positions[:, 0] >= lo[0])
            & (positions[:, 0] <= hi[0])
            & (positions[:, 1] >= lo[1])
            & (positions[:, 1] <= hi[1])
            & (positions[:, 2] >= lo[2])
            & (positions[:, 2] <= hi[2])
        )
        return np.flatnonzero(mask)
    if len(seeds) > 64:
        _, j, _ = mic_pairs_within(
            seeds, positions, cell=cell, pbc=periodic, cutoff=cutoff + 1e-6
        )
        return np.unique(j)
    try:
        full = complete_cell(cell, periodic)
        inv_full = np.linalg.inv(full)
    except (ValueError, np.linalg.LinAlgError):
        return np.arange(n, dtype=np.intp)
    recip_norms = np.linalg.norm(inv_full, axis=0)
    df = cutoff * recip_norms + 1e-6
    f_all = positions @ inv_full
    f_seed = seeds @ inv_full
    active = np.arange(n, dtype=np.intp)
    # Check non-periodic axes first (eliminates slab layers immediately).
    axis_order = [k for k in range(3) if not periodic[k]] + [
        k for k in range(3) if periodic[k]
    ]
    for k in axis_order:
        if len(active) == 0:
            break
        fk = f_all[active, k]
        sk = f_seed[:, k]
        if not periodic[k]:
            lo_k = float(sk.min()) - float(df[k])
            hi_k = float(sk.max()) + float(df[k])
            keep = (fk >= lo_k) & (fk <= hi_k)
        else:
            if float(df[k]) >= 0.5:
                continue
            fk_w = fk % 1.0
            sk_w = sk % 1.0
            diff = np.abs(((fk_w[:, None] - sk_w[None, :] + 0.5) % 1.0) - 0.5)
            keep = np.any(diff <= float(df[k]), axis=1)
        active = active[keep]
    return active


def _build_symmetric_csr(pair: np.ndarray, n: int) -> sp.csr_array:
    """Build a canonical symmetric boolean CSR adjacency array."""
    if pair.size:
        p_u = pair[:, 0]
        p_v = pair[:, 1]
        rows = np.concatenate([p_u, p_v])
        cols = np.concatenate([p_v, p_u])
        sym = sp.csr_array(
            (np.ones(len(rows), dtype=bool), (rows, cols)),
            shape=(n, n),
        )
        sym.sum_duplicates()
        sym.sort_indices()
        return sym
    return sp.csr_array((n, n), dtype=bool)


def _pattern_diameter_bound(pattern: BondGraph) -> int:
    """Return an upper bound on the pattern hop diameter."""
    n = pattern.natoms
    if n <= 1:
        return 0
    if pattern.nbonds == 0:
        return max(1, n - 1)
    indptr, indices = pattern._neighbor_csr()
    # Two BFS passes / eccentricity upper bound; for disconnected patterns
    # fall back to n - 1.
    visited, hops = k_hop_neighbors([0], n, indptr, indices)
    if len(visited) < n:
        return n - 1
    farthest = int(visited[int(np.argmax(hops))])
    _, hops2 = k_hop_neighbors([farthest], n, indptr, indices)
    return max(1, int(hops2.max()))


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
    ) -> str:
        """Return the canonical key for the system.

        Args:
            method: The canonicalization algorithm (``"bliss"``,
                ``"bliss_sparse"``, ``"nauty"`` or ``"weisfeiler_lehman"``).
                Defaults to ``"bliss"``.
            distance_digits: Decimal places the bond lengths are rounded to
                before they join the key.  ``None`` (the default) keeps the
                key purely topological, i.e. the value is exactly
                :meth:`BondGraph.get_canonical_key`.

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
        elif method in ("bliss", "nauty", "bliss_sparse"):
            # Sum of two strings: the baseline node-coloured key, plus the
            # permutation-invariant bond-length signature.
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

    @cached_property
    def _itlee_positions(self) -> np.ndarray:
        """Positions used by ITLEE (MIC-unwrapped for periodic clusters)."""
        if self.is_periodic:
            return _unwrap_periodic_cluster_positions(self)
        return np.asarray(self.positions)

    @cached_property
    def _itlee_reference(self) -> ITLEEReference:
        """Cached default-colour ITLEE reference invariants."""
        return ITLEEReference(
            self._itlee_positions,
            self.get_itlee_colors(fields=("numbers",)),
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

        Local periodic :class:`Cluster` objects are unwrapped with the
        minimum-image convention before comparison; full periodic
        ``System``/``SysGraph`` objects still raise ``NotImplementedError``.
        """
        if not isinstance(other, SysGraph):
            return None
        if len(self) != len(other):
            return None
        if self.is_periodic or other.is_periodic:
            from graphatoms.system.cluster import Cluster

            if not (isinstance(self, Cluster) and isinstance(other, Cluster)):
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
        if delta <= 0:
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
        """Get the SMARTS string of this object."""
        from rdkit import Chem

        from graphatoms.utils import rdutils

        fml = self.symbols.get_chemical_formula("metal", True)
        if self.is_adsorbate is None or np.sum(self.is_adsorbate) == 0:
            return f"{fml}-{self.hash}"
        else:
            idxs = np.concatenate(np.where(self.is_adsorbate))
            idxs = np.unique(np.append(idxs, self.get_neighbors(idxs)))
            idxs_lst: list[int] = idxs.tolist()
            igraph: IGraph = self.get_igraph()
            # Only request paths within the source's connected component so
            # disconnected adsorbate fragments never trigger igraph's
            # "Couldn't reach some vertices" warning (avoiding global
            # warnings.catch_warnings, which is not thread-safe).
            comp_members = np.asarray(igraph.connected_components().membership)
            for idx in idxs_lst:
                targets = [
                    t for t in idxs_lst if comp_members[t] == comp_members[idx]
                ]
                this_idxs = igraph.get_shortest_paths(idx, targets)
                this_idxs = np.concatenate(this_idxs)
                idxs = np.append(idxs, this_idxs)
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

    def get_neighbor_csr(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the read-only ``int32`` symmetric CSR adjacency."""
        return self._neighbor_csr()

    def get_spatial_index(self, cutoff: float = 6.0) -> SpatialNeighborIndex:
        """Build a reusable :class:`SpatialNeighborIndex` for this structure."""
        return SpatialNeighborIndex.from_sysgraph(self, max_cutoff=cutoff)

    def to_array_bundle(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Serialize all model fields into ``(arrays, meta)`` for SHM/IPC.

        Uses ``type(self).model_fields`` so subclass fields (e.g. ``is_core``,
        ``sticking``, ``coordination``, ``distance``, ``frequencies``) are
        never silently dropped.
        """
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
        """Return the storage key ``"<formula>-<key>[-<positions>]"``.

        Args:
            use_positions_uuid: Append a quantized coordinate digest.
            method: Canonical key strategy: ``"bliss"`` (default, exact),
                ``"bliss_sparse"``, ``"wl"`` (3-round WL hash prefixed with
                ``wl-``), or ``"auto"`` (uses ``"wl"`` when
                ``self.natoms > wl_threshold`` and ``"bliss"`` otherwise).
            wl_threshold: Atom-count threshold used when ``method="auto"``.
        """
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
            geometry: np.ndarray = np.asarray(self.positions, dtype=float)
            pos_str = "".join(
                f"{x:20.2f}{y:20.2f}{z:20.2f} \n"
                for x, y, z in geometry.tolist()
            )
            return f"{fml}-{key}-{hash_string(pos_str)}"
        return f"{fml}-{key}"

    @override
    def get_match_mode(  # type: ignore
        self,
        pattern: "SysGraph",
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
        """Match two pattern by subisomorphisms algorithm.

        Args:
            pattern (AtomsPattern): the target pattern(small).
            algorithm (Literal["lad", "vf2"], optional): the igraph
                algorithm; other backends always use VF2.  Defaults to
                "lad".
            return_match_target (bool, optional): return the legacy dense
                ``(N_match, N_system)`` layout when True (deprecated because
                of O(N_match * N_system) memory). Defaults to False:
                compact ``(N_match, N_pattern)`` rows.
            only_number_color (bool, optional): wether only color
                by numbers. Defaults to False.
            only_count (bool, optional): wether only return matching number.
                Defaults to False.
            backend: ``"igraph"``, ``"rustworkx"``, ``"networkx"`` or
                ``"rdkit"``.  Atoms are coloured by atomic number and
                coordination number.
            induced: Require induced subgraphs. Defaults to True.
            use_itlee (bool, optional): Filter graph matches by ITLEE
                geometric equivalence. Defaults to False.
            tolerance (float | None, optional): ITLEE L2 tolerance in
                Angstrom. ``None`` or ``0`` keeps graph-only behaviour and
                emits a ``UserWarning``; negative values raise ``ValueError``.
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
            target_subset (ArrayLike, optional): Restrict matching to the
                induced subgraph on these target atom indices.
            candidate_targets (ArrayLike, optional): Alias for
                ``target_subset`` (induced subgraph node set for local
                matching).
            changed_atoms (ArrayLike, optional): Target atoms whose
                ``nbr_hops``-hop neighbourhood defines the search subset.
            must_intersect (ArrayLike, optional): Keep only matches that
                include at least one atom in ``must_intersect``.  When given
                without an explicit subset on a connected pattern, the search
                is automatically restricted to the pattern-diameter hop
                neighbourhood of ``must_intersect``.
            nbr_hops (int, optional): Neighbourhood radius used with
                ``changed_atoms``. Defaults to 2.
            unique_sites (bool, optional): Keep one representative row per
                distinct unordered target-atom set (deduplicating pattern
                symmetries). Defaults to False.

        Returns:
            int | None | np.ndarray | sp.csr_array | list[tuple]:
                If only_count is True, the result is the integer (or None when
                no match is found). Otherwise, the result is None when no
                matching found, or compact ``int32 (N_match, N_pattern)`` rows
                by default.
        """
        if target_subset is not None and candidate_targets is not None:
            raise ValueError(
                "Specify at most one of `target_subset` and "
                "`candidate_targets`."
            )
        explicit_subset = (
            candidate_targets
            if candidate_targets is not None
            else target_subset
        )
        if explicit_subset is not None and changed_atoms is not None:
            raise ValueError(
                "Specify at most one of `target_subset`/`candidate_targets` "
                "and `changed_atoms`."
            )
        must_mask: np.ndarray | None = None
        must_idxs: np.ndarray | None = None
        if must_intersect is not None:
            must_idxs = self.get_index(must_intersect, self.natoms)
            must_mask = np.zeros(self.natoms, dtype=bool)
            must_mask[must_idxs] = True

        subset_idxs: np.ndarray | None = None
        if changed_atoms is not None:
            if int(nbr_hops) < 0:
                raise ValueError(f"nbr_hops must be >= 0, got {nbr_hops}.")
            chg = self.get_index(changed_atoms, self.natoms)
            if chg.size == 0 or int(nbr_hops) == 0:
                subset_idxs = chg
            else:
                indptr, csr_idx = self._neighbor_csr()
                subset_idxs, _ = k_hop_neighbors(
                    chg, int(nbr_hops), indptr, csr_idx
                )
        elif explicit_subset is not None:
            subset_idxs = self.get_index(explicit_subset, self.natoms)
        elif must_idxs is not None:
            if must_idxs.size == 0:
                subset_idxs = must_idxs
            elif pattern.is_connected:
                diam = _pattern_diameter_bound(pattern)
                indptr, csr_idx = self._neighbor_csr()
                subset_idxs, _ = k_hop_neighbors(
                    must_idxs, diam, indptr, csr_idx
                )

        if subset_idxs is not None:
            if use_itlee:
                if self.check_induced_graph():
                    raise ValueError(
                        "The target must be a full system (its bonds "
                        "must match its stored coordination)."
                    )
                if not pattern.check_induced_graph():
                    raise ValueError(
                        "The pattern must be a cut-out with stored "
                        "coordination (e.g. from Cluster.select)."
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
                        f"{', '.join(ignored)} only apply to geometric "
                        "matching; pass use_itlee=True to use them."
                    )
                if self.check_induced_graph():
                    raise ValueError(
                        "Only non-CN instance of BondGraph can call this "
                        "method."
                    )
                if not pattern.check_induced_graph():
                    raise ValueError(
                        "Only has-CN instance can be set as pattern."
                    )
            if subset_idxs.size == 0 or subset_idxs.size < pattern.natoms:
                return None
            target_sub = _restrict_target_sysgraph(self, subset_idxs)
            row_dtype = np.int32 if self.natoms < (1 << 31) else np.int64
            idxs = np.asarray(subset_idxs, dtype=row_dtype)
            if use_itlee:
                if return_match_target not in (False, True, "sparse"):
                    raise ValueError(
                        "return_match_target must be False, True, or "
                        f"'sparse'; got {return_match_target!r}."
                    )
                sub_colors = self.node_colors[idxs]
                res = match_itlee(
                    pattern=pattern,
                    pattern4match=target_sub,
                    algorithm=algorithm,
                    return_match_target=False,
                    only_number_color=only_number_color,
                    only_count=False if must_mask is not None else only_count,
                    tolerance=tolerance,
                    other_tolerance=other_tolerance,
                    verify_exact=verify_exact,
                    relax_coordination=relax_coordination,
                    allow_reflection=allow_reflection,
                    return_metrics=return_metrics,
                    max_branches=max_branches,
                    backend=backend,
                    induced=induced,
                    target_colors=sub_colors,
                    unique_sites=False
                    if must_mask is not None
                    else unique_sites,
                )
                if res is None or isinstance(res, int):
                    return res
                if return_metrics:
                    assert isinstance(res, list)  # noqa: S101
                    mapped_metrics = [
                        (idxs[np.asarray(mapping, dtype=int)], rmsd)
                        for mapping, rmsd in res
                    ]
                    if must_mask is not None:
                        mapped_metrics = [
                            (m, r)
                            for m, r in mapped_metrics
                            if bool(np.any(must_mask[m]))
                        ]
                        if not mapped_metrics:
                            return None
                    return mapped_metrics
                rows_global = idxs[np.asarray(res, dtype=int)]
                if must_mask is not None:
                    hit = np.any(must_mask[rows_global], axis=1)
                    rows_global = rows_global[hit]
                    if len(rows_global) == 0:
                        return None
                    if only_count:
                        return count_match_sites(rows_global)
                    if unique_sites:
                        rows_global = deduplicate_match_sites(rows_global)
                if return_match_target is False:
                    return rows_global
                if return_match_target == "sparse":
                    return match_rows_to_sparse(rows_global, self.natoms)
                warnings.warn(
                    "return_match_target=True returns a dense "
                    "(N_match, N_system) array that uses O(N_match * "
                    "N_system) memory; pass return_match_target=False for "
                    "compact rows or return_match_target='sparse' for CSR.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                out = -np.ones((len(rows_global), self.natoms), dtype=int)
                out[np.arange(len(rows_global))[:, None], rows_global] = (
                    np.arange(pattern.natoms, dtype=int)
                )
                return out

            if return_match_target not in (False, True, "sparse"):
                raise ValueError(
                    "return_match_target must be False, True, or 'sparse'; "
                    f"got {return_match_target!r}."
                )
            target_colors = (
                self.numbers[idxs]
                if only_number_color
                else self.node_colors[idxs]
            )
            pattern_colors = (
                pattern.numbers if only_number_color else pattern.node_colors
            )
            algo = algorithm
            if backend != "igraph" and algo == "lad":
                algo = "vf2"
            kw = {}
            if backend == "igraph":
                kw = {
                    "target_graph": target_sub.get_igraph(),
                    "pattern_graph": pattern.get_igraph(),
                }
            rows = subgraph_isomorphisms(
                target_sub.P,
                target_colors,
                pattern.P,
                pattern_colors,
                backend=backend,
                algorithm=algo,
                induced=induced,
                **kw,
            )
            if len(rows) == 0:
                return None
            rows_global = idxs[rows]
            if must_mask is not None:
                hit = np.any(must_mask[rows_global], axis=1)
                rows_global = rows_global[hit]
                if len(rows_global) == 0:
                    return None
            if only_count:
                return count_match_sites(rows_global)
            if unique_sites:
                rows_global = deduplicate_match_sites(rows_global)
            if return_match_target is False:
                return rows_global
            if return_match_target == "sparse":
                return match_rows_to_sparse(rows_global, self.natoms)
            warnings.warn(
                "return_match_target=True returns a dense "
                "(N_match, N_system) array that uses O(N_match * N_system) "
                "memory; pass return_match_target=False for compact rows or "
                "return_match_target='sparse' for a zero-padding CSR view.",
                DeprecationWarning,
                stacklevel=2,
            )
            result = -np.ones((len(rows_global), self.natoms), dtype=int)
            result[np.arange(len(rows_global))[:, None], rows_global] = (
                np.arange(pattern.natoms, dtype=int)
            )
            return result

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
            res_full = match_itlee(
                pattern=pattern,
                pattern4match=self,
                algorithm=algorithm,
                return_match_target=False
                if must_mask is not None
                else return_match_target,
                only_number_color=only_number_color,
                only_count=False if must_mask is not None else only_count,
                tolerance=tolerance,
                other_tolerance=other_tolerance,
                verify_exact=verify_exact,
                relax_coordination=relax_coordination,
                allow_reflection=allow_reflection,
                return_metrics=return_metrics,
                max_branches=max_branches,
                backend=backend,
                induced=induced,
                unique_sites=False if must_mask is not None else unique_sites,
            )
            if (
                must_mask is None
                or res_full is None
                or isinstance(res_full, int)
            ):
                return res_full
            if return_metrics:
                assert isinstance(res_full, list)  # noqa: S101
                filtered = [
                    (m, r)
                    for m, r in res_full
                    if bool(np.any(must_mask[np.asarray(m, dtype=int)]))
                ]
                return filtered or None
            rows_f = np.asarray(res_full)
            rows_f = rows_f[np.any(must_mask[rows_f], axis=1)]
            if len(rows_f) == 0:
                return None
            if only_count:
                return count_match_sites(rows_f)
            if unique_sites:
                rows_f = deduplicate_match_sites(rows_f)
            if return_match_target is False:
                return rows_f
            if return_match_target == "sparse":
                return match_rows_to_sparse(rows_f, self.natoms)
            out_f = -np.ones((len(rows_f), self.natoms), dtype=int)
            out_f[np.arange(len(rows_f))[:, None], rows_f] = np.arange(
                pattern.natoms, dtype=int
            )
            return out_f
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
            res_bg = BondGraph.get_match_mode(
                self,
                pattern=pattern,
                algorithm=algorithm,
                return_match_target=False
                if must_mask is not None
                else return_match_target,
                only_number_color=only_number_color,
                only_count=False if must_mask is not None else only_count,
                backend=backend,
                induced=induced,
                unique_sites=False if must_mask is not None else unique_sites,
            )
            if must_mask is None or res_bg is None or isinstance(res_bg, int):
                return res_bg
            rows_b = np.asarray(res_bg)
            rows_b = rows_b[np.any(must_mask[rows_b], axis=1)]
            if len(rows_b) == 0:
                return None
            if only_count:
                return count_match_sites(rows_b)
            if unique_sites:
                rows_b = deduplicate_match_sites(rows_b)
            if return_match_target is False:
                return rows_b
            if return_match_target == "sparse":
                return match_rows_to_sparse(rows_b, self.natoms)
            out_b = -np.ones((len(rows_b), self.natoms), dtype=int)
            out_b[np.arange(len(rows_b))[:, None], rows_b] = np.arange(
                pattern.natoms, dtype=int
            )
            return out_b

    @classmethod
    def _build_validated(cls, data: Mapping[str, Any]) -> Self:
        """Fast internal constructor for already-normalized array fields.

        Copies mutable arrays to read-only buffers matching Pydantic field
        dtypes and uses ``model_construct`` so incremental operations avoid
        re-validating tens of thousands of unchanged elements through
        ``numpydantic``.
        """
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
        # Fill explicit defaults for omitted optional fields.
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
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        update_is_outer: bool = True,
        exclude_energetics: bool = True,
        deep: bool = False,
        spatial_index: SpatialNeighborIndex | None = None,
    ) -> Self:
        """Incrementally update bonds, ``coordination`` and ``is_outer``.

        Recomputes only the bonds incident to ``changed_indices`` and updates
        ``is_outer`` only for atoms whose neighbourhood changed, producing an
        instance field-for-field equivalent to full ``from_ase`` /
        ``update_geometry`` in O(local) time.

        Args:
            new_positions: ``(natoms, 3)`` updated Cartesian coordinates.
            changed_indices: Atom indices or boolean mask of moved atoms.
            parse_bonds: Bond-perception specification (fast path supports
                ``method="raw"``; other methods fall back cleanly to full
                recomputation).
            update_is_outer: Refresh ``is_outer`` locally when ``self.is_outer``
                is present. Defaults to True.
            exclude_energetics: Drop energy/fmax/frequencies by default.
            deep: Deep-copy unchanged arrays when True.
            spatial_index: Optional prebuilt :class:`SpatialNeighborIndex` for
                the old geometry.
        """
        n = self.natoms
        new_pos = np.array(new_positions, dtype=float, copy=True)
        if new_pos.shape != (n, 3):
            raise ValueError(
                f"new_positions must have shape ({n}, 3), got {new_pos.shape}."
            )
        chg = self.get_index(changed_indices, n)
        if chg.size == 0:
            upd: dict[str, Any] = {"positions": new_pos}
            if exclude_energetics:
                upd |= dict.fromkeys(Energetics.__pydantic_fields__)
            return self.model_copy(update=upd, deep=deep)

        is_raw = (
            parse_bonds is not None
            and parse_bonds.get("method", "raw") == "raw"
            and not parse_bonds.get("infer_order", False)
        )
        # Fall back to full recomputation when no bonds exist yet, non-raw
        # method is requested, or a large fraction of atoms moved.
        if self.pair is None or not is_raw or len(chg) * 4 >= n or n <= 32:
            updated = self.update_geometry(
                new_pos,
                parse_bonds=parse_bonds,
                deep=deep,
                exclude_energetics=exclude_energetics,
            )
            if (
                self.is_outer is not None
                and update_is_outer
                and updated.pair is not None
            ):
                sym = _build_symmetric_csr(updated.P, n)
                new_outer = np.logical_not(
                    check_atoms_is_inner(
                        numbers=updated.numbers,
                        geometry=updated.positions,
                        adjacency_csr_symmetric=sym,
                        cell=updated.ase_cell if updated.is_periodic else None,
                        pbc=updated.ase_pbc if updated.is_periodic else None,
                    )
                )
                return updated.model_copy(update={"is_outer": new_outer})
            return updated

        assert parse_bonds is not None  # noqa: S101
        cfg = parse_bonds.get("cfg")
        plus = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))
        mul = 1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))
        overrides = _normalize_pair_overrides(
            None if cfg is None else cfg.get("pair_overrides")
        )
        nums = np.asarray(self.numbers, dtype=int)
        max_cov = float(np.max(COV_R[nums]))
        max_d = 2.0 * max_cov * mul + plus + 1e-6
        if overrides:
            max_d = max(max_d, max(overrides.values()) + 1e-6)
        if not np.isfinite(max_d):
            max_d = 2.0 * max_cov + 5.0
        max_d = max(max_d, 1e-3)

        cell_arr = self.ase_cell.array if self.is_periodic else np.zeros((3, 3))
        pbc_arr = (
            np.asarray(self.ase_pbc, dtype=bool).reshape(3)
            if self.is_periodic
            else np.zeros(3, dtype=bool)
        )

        in_chg = np.zeros(n, dtype=bool)
        in_chg[chg] = True
        old_pair = self.P
        old_u = old_pair[:, 0]
        old_v = old_pair[:, 1]
        old_touches_chg = in_chg[old_u] | in_chg[old_v]
        keep_old = ~old_touches_chg
        kept_pair = old_pair[keep_old]
        kept_dist = (
            np.asarray(self.distance, dtype=np.float32)[keep_old]
            if self.distance is not None
            else None
        )
        old_incident = old_pair[old_touches_chg]

        # Candidate atoms near moved atoms in the NEW geometry.
        cand_new = _aabb_mic_candidates(
            new_pos, new_pos[chg], cell_arr, pbc_arr, max_d
        )
        cand_other = cand_new[~in_chg[cand_new]]

        new_parts: list[np.ndarray] = []
        dist_parts: list[np.ndarray] = []
        need_dist = self.distance is not None

        # 1) Bonds among changed atoms themselves.
        if len(chg) > 1 or bool(np.any(pbc_arr)):
            cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
            if need_dist:
                cc_pairs, cc_dists = _bond_pairs_raw(
                    nums[chg],
                    new_pos[chg],
                    cell_arr,
                    pbc_arr,
                    cfg=cfg_raw,
                    pair_overrides=overrides,
                    return_distances=True,
                )
            else:
                cc_pairs = _bond_pairs_raw(
                    nums[chg],
                    new_pos[chg],
                    cell_arr,
                    pbc_arr,
                    cfg=cfg_raw,
                    pair_overrides=overrides,
                    return_distances=False,
                )
                cc_dists = None
            if cc_pairs.size:
                if np.any(cc_pairs[:, 0] == cc_pairs[:, 1]):
                    raise RuntimeError(
                        "The `pair` should not contain self-loop bonds."
                    )
                g0 = chg[cc_pairs[:, 0]]
                g1 = chg[cc_pairs[:, 1]]
                new_parts.append(
                    np.column_stack(
                        [np.minimum(g0, g1), np.maximum(g0, g1)]
                    ).astype(np.int32)
                )
                if need_dist and cc_dists is not None:
                    dist_parts.append(cc_dists.astype(np.float32))

        # 2) Cross bonds between changed atoms and unchanged neighbours.
        if cand_other.size:
            ic, jo, d_co = mic_pairs_within(
                new_pos[chg],
                new_pos[cand_other],
                cell=cell_arr if self.is_periodic else None,
                pbc=pbc_arr if self.is_periodic else False,
                cutoff=max_d,
            )
            if ic.size:
                z_i = nums[chg[ic]]
                z_j = nums[cand_other[jo]]
                deq = (COV_R[z_i] + COV_R[z_j]) * mul + plus
                if overrides:
                    deq = _apply_pair_overrides(deq, z_i, z_j, overrides)
                ok = (d_co > 1e-3) & (d_co < deq)
                if np.any(ok):
                    g0 = chg[ic[ok]]
                    g1 = cand_other[jo[ok]]
                    new_parts.append(
                        np.column_stack(
                            [np.minimum(g0, g1), np.maximum(g0, g1)]
                        ).astype(np.int32)
                    )
                    if need_dist:
                        dist_parts.append(d_co[ok].astype(np.float32))

        new_incident = (
            np.vstack(new_parts)
            if new_parts
            else np.empty((0, 2), dtype=np.int32)
        )
        all_parts = [p for p in (kept_pair, new_incident) if p.size]
        if all_parts:
            merged_pair = np.vstack(all_parts).astype(np.int32, copy=False)
            key = (merged_pair[:, 0].astype(np.int64) << 32) | merged_pair[
                :, 1
            ].astype(np.int64)
            order = np.argsort(key)
            merged_pair = merged_pair[order]
            merged_dist: np.ndarray | None = None
            if need_dist:
                d_all_parts = []
                if kept_pair.size and kept_dist is not None:
                    d_all_parts.append(kept_dist)
                if dist_parts:
                    d_all_parts.extend(dist_parts)
                merged_dist = np.concatenate(d_all_parts)[order].astype(
                    np.float32, copy=False
                )
        else:
            merged_pair = np.empty((0, 2), dtype=np.int32)
            merged_dist = np.empty(0, dtype=np.float32) if need_dist else None

        dct: dict[str, Any] = {
            "numbers": np.array(self.numbers, copy=deep)
            if deep
            else self.numbers,
            "positions": new_pos,
            "pair": merged_pair if merged_pair.size else None,
        }
        if merged_dist is not None and merged_pair.size:
            dct["distance"] = merged_dist
        if self.cell is not None:
            dct["cell"] = np.array(self.cell, copy=deep) if deep else self.cell
        if self.pbc is not None:
            dct["pbc"] = np.array(self.pbc, copy=deep) if deep else self.pbc
        for k in AtomTag.__pydantic_fields__:
            val = getattr(self, k)
            if val is not None:
                dct[k] = np.array(val, copy=deep) if deep else val
        if self.sticking is not None:
            dct["sticking"] = self.sticking
        if not exclude_energetics:
            for k in Energetics.__pydantic_fields__:
                val = getattr(self, k)
                if val is not None:
                    dct[k] = (
                        np.array(val, copy=deep)
                        if deep and isinstance(val, np.ndarray)
                        else val
                    )
        dct.update(self._extra_subclass_fields(deep=deep))

        # Local is_outer update: only chg and atoms whose 1-hop bonds touched
        # chg (in either old or new geometry) can change inner/outer status.
        if self.is_outer is not None and update_is_outer:
            affected_parts = [chg]
            if old_incident.size:
                affected_parts.append(old_incident.ravel().astype(np.intp))
            if new_incident.size:
                affected_parts.append(new_incident.ravel().astype(np.intp))
            io_targets = np.unique(np.concatenate(affected_parts))
            sym = _build_symmetric_csr(merged_pair, n)
            inner_local = check_atoms_is_inner(
                numbers=nums,
                geometry=new_pos,
                adjacency_csr_symmetric=sym,
                cell=cell_arr if self.is_periodic else None,
                pbc=pbc_arr if self.is_periodic else None,
                target_indices=io_targets,
            )
            new_outer = np.array(self.is_outer, dtype=bool, copy=True)
            new_outer[io_targets] = ~inner_local
            dct["is_outer"] = new_outer

        if self.coordination is not None:
            if self.is_fix is None or self.nfix == 0:
                raise ValueError(
                    "The number of fixed atoms is 0. Please provide `is_fix`."
                )
            new_cn = (
                np.bincount(merged_pair.ravel(), minlength=n).astype(np.uint8)
                if merged_pair.size
                else np.zeros(n, dtype=np.uint8)
            )
            dct["coordination"] = np.where(
                self.is_fix, self.coordination, new_cn
            ).astype(np.uint8)

        return type(self)._build_validated(dct)

    def update_adsorption(
        self,
        gas: "Atoms | SysGraph",
        *,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        mark_as_core: bool = False,
        local_update: bool = True,
        deep: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Append adsorbate atoms and update bonds/tags.

        Args:
            gas: Adsorbate ``ase.Atoms`` or ``SysGraph`` (e.g. ``Gas``).
            parse_bonds: Bond-perception config (default ``{"method": "raw"}``).
            mark_as_core: Value assigned to ``is_core`` for the newly added
                adsorbate atoms when ``self.is_core`` is present. Defaults to
                ``False`` so existing substrate site cores are not overwritten.
            local_update: If True (default) and ``self.pair`` is already
                present with ``method="raw"``, compute only adsorbate and
                adsorbate-substrate bonds incrementally in O(local) time.
            deep: Deep-copy unchanged arrays when True.
            **kwargs: Forwarded to :meth:`update_geometry` on fallback.
        """
        n_old = self.natoms
        g_nums = np.asarray(gas.numbers, dtype=self.numbers.dtype).ravel()
        g_pos = np.asarray(gas.positions, dtype=float).reshape(-1, 3)
        n_gas = len(g_nums)
        if n_gas == 0:
            return self.model_copy(deep=deep)

        new_nums = np.concatenate([self.numbers, g_nums])
        new_pos = np.vstack([self.positions, g_pos])
        n_new = n_old + n_gas

        is_raw = (
            local_update
            and self.pair is not None
            and parse_bonds is not None
            and parse_bonds.get("method", "raw") == "raw"
            and not parse_bonds.get("infer_order", False)
        )
        if is_raw:
            assert parse_bonds is not None  # noqa: S101
            cfg = parse_bonds.get("cfg")
            plus = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))
            mul = 1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))
            overrides = _normalize_pair_overrides(
                None if cfg is None else cfg.get("pair_overrides")
            )
            cell_arr = (
                self.ase_cell.array if self.is_periodic else np.zeros((3, 3))
            )
            pbc_arr = (
                np.asarray(self.ase_pbc, dtype=bool).reshape(3)
                if self.is_periodic
                else np.zeros(3, dtype=bool)
            )
            need_dist = self.distance is not None
            max_cov = float(np.max(COV_R[new_nums.astype(int)]))
            max_d = 2.0 * max_cov * mul + plus + 1e-6
            if overrides:
                max_d = max(max_d, max(overrides.values()) + 1e-6)
            if not np.isfinite(max_d):
                max_d = 2.0 * max_cov + 5.0
            max_d = max(max_d, 1e-3)

            new_parts: list[np.ndarray] = []
            dist_parts: list[np.ndarray] = []
            # 1) Adsorbate internal bonds.
            cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
            if need_dist:
                ap, ad = _bond_pairs_raw(
                    g_nums.astype(int),
                    g_pos,
                    cell_arr,
                    pbc_arr,
                    cfg=cfg_raw,
                    pair_overrides=overrides,
                    return_distances=True,
                )
            else:
                ap = _bond_pairs_raw(
                    g_nums.astype(int),
                    g_pos,
                    cell_arr,
                    pbc_arr,
                    cfg=cfg_raw,
                    pair_overrides=overrides,
                    return_distances=False,
                )
                ad = None
            if ap.size:
                new_parts.append((ap + n_old).astype(np.int32))
                if need_dist and ad is not None:
                    dist_parts.append(ad.astype(np.float32))

            # 2) Adsorbate-substrate cross bonds using AABB/MIC pre-filter.
            cand_sub = _aabb_mic_candidates(
                np.asarray(self.positions, dtype=float),
                g_pos,
                cell_arr,
                pbc_arr,
                max_d,
            )
            if cand_sub.size:
                ia, js, d_as = mic_pairs_within(
                    g_pos,
                    np.asarray(self.positions, dtype=float)[cand_sub],
                    cell=cell_arr if self.is_periodic else None,
                    pbc=pbc_arr if self.is_periodic else False,
                    cutoff=max_d,
                )
                if ia.size:
                    z_a = g_nums[ia].astype(int)
                    z_s = self.numbers[cand_sub[js]].astype(int)
                    deq = (COV_R[z_a] + COV_R[z_s]) * mul + plus
                    if overrides:
                        deq = _apply_pair_overrides(deq, z_a, z_s, overrides)
                    ok = (d_as > 1e-3) & (d_as < deq)
                    if np.any(ok):
                        sub_g = cand_sub[js[ok]].astype(np.int32)
                        ads_g = (ia[ok] + n_old).astype(np.int32)
                        new_parts.append(np.column_stack([sub_g, ads_g]))
                        if need_dist:
                            dist_parts.append(d_as[ok].astype(np.float32))

            new_incident = (
                np.vstack(new_parts)
                if new_parts
                else np.empty((0, 2), dtype=np.int32)
            )
            old_pair = self.P
            all_parts = [p for p in (old_pair, new_incident) if p.size]
            if all_parts:
                merged_pair = np.vstack(all_parts).astype(np.int32, copy=False)
                key = (merged_pair[:, 0].astype(np.int64) << 32) | merged_pair[
                    :, 1
                ].astype(np.int64)
                order = np.argsort(key)
                merged_pair = merged_pair[order]
                merged_dist: np.ndarray | None = None
                if need_dist:
                    d_parts_all = []
                    if old_pair.size and self.distance is not None:
                        d_parts_all.append(
                            np.asarray(self.distance, dtype=np.float32)
                        )
                    if dist_parts:
                        d_parts_all.extend(dist_parts)
                    merged_dist = np.concatenate(d_parts_all)[order].astype(
                        np.float32, copy=False
                    )
            else:
                merged_pair = np.empty((0, 2), dtype=np.int32)
                merged_dist = (
                    np.empty(0, dtype=np.float32) if need_dist else None
                )

            dct_fast: dict[str, Any] = {
                "numbers": new_nums,
                "positions": new_pos,
                "pair": merged_pair if merged_pair.size else None,
            }
            if merged_dist is not None and merged_pair.size:
                dct_fast["distance"] = merged_dist
            if self.cell is not None:
                dct_fast["cell"] = (
                    np.array(self.cell, copy=deep) if deep else self.cell
                )
            if self.pbc is not None:
                dct_fast["pbc"] = (
                    np.array(self.pbc, copy=deep) if deep else self.pbc
                )
            if self.is_adsorbate is not None:
                dct_fast["is_adsorbate"] = np.concatenate(
                    [self.is_adsorbate, np.ones(n_gas, dtype=bool)]
                )
            if self.is_core is not None:
                dct_fast["is_core"] = np.concatenate(
                    [
                        self.is_core,
                        np.full(n_gas, bool(mark_as_core), dtype=bool),
                    ]
                )
            if self.is_fix is not None:
                dct_fast["is_fix"] = np.concatenate(
                    [self.is_fix, np.zeros(n_gas, dtype=bool)]
                )
            if self.is_outer is not None:
                # Preserve existing contract: newly adsorbed atoms are outer,
                # and newly bound substrate atoms are refreshed locally.
                new_outer = np.concatenate(
                    [self.is_outer, np.ones(n_gas, dtype=bool)]
                )
                if new_incident.size:
                    bound_sub = np.unique(
                        new_incident[new_incident[:, 0] < n_old, 0]
                    )
                    if bound_sub.size:
                        sym = _build_symmetric_csr(merged_pair, n_new)
                        inner_sub = check_atoms_is_inner(
                            numbers=new_nums.astype(int),
                            geometry=new_pos,
                            adjacency_csr_symmetric=sym,
                            cell=cell_arr if self.is_periodic else None,
                            pbc=pbc_arr if self.is_periodic else None,
                            target_indices=bound_sub,
                        )
                        new_outer[bound_sub] = ~inner_sub
                dct_fast["is_outer"] = new_outer
            if self.coordination is not None:
                if self.is_fix is None or self.nfix == 0:
                    raise ValueError(
                        "The number of fixed atoms is 0. "
                        "Please provide `is_fix`."
                    )
                new_cn = (
                    np.bincount(merged_pair.ravel(), minlength=n_new).astype(
                        np.uint8
                    )
                    if merged_pair.size
                    else np.zeros(n_new, dtype=np.uint8)
                )
                old_cn_ext = np.concatenate(
                    [self.coordination, np.zeros(n_gas, dtype=np.uint8)]
                )
                dct_fast["coordination"] = np.where(
                    dct_fast["is_fix"], old_cn_ext, new_cn
                ).astype(np.uint8)
            if self.sticking is not None:
                dct_fast["sticking"] = self.sticking
            dct_fast.update(self._extra_subclass_fields(deep=deep))
            return type(self)._build_validated(dct_fast)

        dct: dict[str, np.ndarray | None] = dict(
            numbers=new_nums,
            positions=new_pos,
            cell=self.cell,
            pbc=self.pbc,
        )
        if self.coordination is not None:
            cn = np.zeros(n_gas, dtype=int)
            dct["coordination"] = np.append(self.coordination, cn)
        if self.is_adsorbate is not None:
            is_ads = np.ones(n_gas, dtype=bool)
            dct["is_adsorbate"] = np.append(self.is_adsorbate, is_ads)
        if self.is_outer is not None:
            is_outer = np.ones(n_gas, dtype=bool)
            dct["is_outer"] = np.append(self.is_outer, is_outer)
        if self.is_core is not None:
            is_core = np.full(n_gas, bool(mark_as_core), dtype=bool)
            dct["is_core"] = np.append(self.is_core, is_core)
        if self.is_fix is not None:
            is_fix = np.zeros(n_gas, dtype=bool)
            dct["is_fix"] = np.append(self.is_fix, is_fix)

        obj = self.from_dict(dct, parse_bonds=None)
        if self.distance is not None:
            obj = obj.model_copy(update={"distance": np.empty(0, "float32")})
        return obj.update_geometry(
            obj.positions,
            parse_bonds=parse_bonds,
            deep=deep,
            **kwargs,
        )

    def add_adsorbate(
        self,
        gas: "Atoms | SysGraph",
        positions: np.ndarray | None = None,
        *,
        mark_as_core: bool = False,
        local_update: bool = True,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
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
        n = self.natoms
        rem_idx = self.get_index(indices_or_mask, n)
        if rem_idx.size == 0:
            return self.model_copy(deep=deep)
        if rem_idx.size >= n:
            raise ValueError("Cannot remove all atoms from a SysGraph.")
        rem_mask = np.zeros(n, dtype=bool)
        rem_mask[rem_idx] = True
        keep_idx = np.flatnonzero(~rem_mask)
        n_new = len(keep_idx)

        old_to_new = np.full(n, -1, dtype=np.int32)
        old_to_new[keep_idx] = np.arange(n_new, dtype=np.int32)

        new_pair: np.ndarray | None = None
        new_dist: np.ndarray | None = None
        touched_new: np.ndarray = np.empty(0, dtype=np.intp)
        if self.pair is not None and self.P.size:
            pair = self.P
            u_new = old_to_new[pair[:, 0]]
            v_new = old_to_new[pair[:, 1]]
            keep_e = (u_new >= 0) & (v_new >= 0)
            broken = (u_new >= 0) ^ (v_new >= 0)
            if np.any(broken):
                touched_new = np.unique(
                    np.where(u_new[broken] >= 0, u_new[broken], v_new[broken])
                ).astype(np.intp)
            if np.any(keep_e):
                new_pair = np.column_stack(
                    [u_new[keep_e], v_new[keep_e]]
                ).astype(np.int32)
                if self.distance is not None:
                    new_dist = np.asarray(self.distance, dtype=np.float32)[
                        keep_e
                    ]
            else:
                new_pair = np.empty((0, 2), dtype=np.int32)
                if self.distance is not None:
                    new_dist = np.empty(0, dtype=np.float32)

        new_nums = np.asarray(self.numbers)[keep_idx]
        new_pos = np.asarray(self.positions, dtype=float)[keep_idx]
        dct: dict[str, Any] = {
            "numbers": np.array(new_nums, copy=True),
            "positions": np.array(new_pos, copy=True),
            "pair": new_pair
            if new_pair is not None and new_pair.size
            else None,
        }
        if new_dist is not None and new_pair is not None and new_pair.size:
            dct["distance"] = new_dist
        if self.cell is not None:
            dct["cell"] = np.array(self.cell, copy=deep) if deep else self.cell
        if self.pbc is not None:
            dct["pbc"] = np.array(self.pbc, copy=deep) if deep else self.pbc
        for k in AtomTag.__pydantic_fields__:
            val = getattr(self, k)
            if val is not None:
                dct[k] = np.array(np.asarray(val)[keep_idx], copy=True)
        if self.sticking is not None:
            dct["sticking"] = self.sticking
        if not exclude_energetics:
            for k in Energetics.__pydantic_fields__:
                val = getattr(self, k)
                if val is not None:
                    dct[k] = (
                        np.array(val, copy=deep)
                        if deep and isinstance(val, np.ndarray)
                        else val
                    )
        dct.update(self._extra_subclass_fields(deep=deep))

        if (
            self.is_outer is not None
            and update_is_outer
            and local_update
            and touched_new.size
        ):
            p_arr = (
                new_pair
                if new_pair is not None
                else np.empty((0, 2), dtype=np.int32)
            )
            sym = _build_symmetric_csr(p_arr, n_new)
            cell_arr = (
                self.ase_cell.array if self.is_periodic else np.zeros((3, 3))
            )
            pbc_arr = (
                np.asarray(self.ase_pbc, dtype=bool).reshape(3)
                if self.is_periodic
                else np.zeros(3, dtype=bool)
            )
            inner_t = check_atoms_is_inner(
                numbers=new_nums.astype(int),
                geometry=new_pos,
                adjacency_csr_symmetric=sym,
                cell=cell_arr if self.is_periodic else None,
                pbc=pbc_arr if self.is_periodic else None,
                target_indices=touched_new,
            )
            dct["is_outer"][touched_new] = ~inner_t

        if self.coordination is not None:
            cn_arr = np.array(
                np.asarray(self.coordination, dtype=np.uint8)[keep_idx],
                copy=True,
            )
            if touched_new.size and new_pair is not None:
                new_deg = (
                    np.bincount(new_pair.ravel(), minlength=n_new).astype(
                        np.uint8
                    )
                    if new_pair.size
                    else np.zeros(n_new, dtype=np.uint8)
                )
                is_fix_new = dct.get("is_fix")
                if is_fix_new is not None:
                    upd_mask = ~is_fix_new[touched_new]
                    cn_arr[touched_new[upd_mask]] = new_deg[
                        touched_new[upd_mask]
                    ]
                else:
                    cn_arr[touched_new] = new_deg[touched_new]
            dct["coordination"] = cn_arr

        return type(self)._build_validated(dct)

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
    ) -> tuple[Self, list[tuple[np.ndarray, "Gas"]]]:
        """Detect detached gas fragments disconnected from the main body.

        Args:
            require_adsorbate_tag: If True, only components whose atoms all
                have ``is_adsorbate == True`` are treated as desorbed gas.
            sticking: Sticking coefficient assigned to extracted :class:`Gas`
                fragments.

        Returns:
            ``(remaining_system, detached)`` where ``detached`` is a list of
            ``(original_indices, gas_obj)`` tuples for each desorbed fragment.
        """
        from graphatoms.system.gas import Gas

        comps = self.split_fragments()
        if len(comps) <= 1:
            return self, []

        # Main body: largest component (or union of components containing
        # non-adsorbate atoms when `require_adsorbate_tag` is True).
        detached_comps: list[np.ndarray] = []
        if require_adsorbate_tag:
            if self.is_adsorbate is None:
                return self, []
            ads_mask = np.asarray(self.is_adsorbate, dtype=bool)
            for comp in comps:
                if bool(np.all(ads_mask[comp])):
                    detached_comps.append(comp)
        else:
            detached_comps = list(comps[1:])

        if not detached_comps:
            return self, []

        detached_all = np.concatenate(detached_comps)
        if len(detached_all) >= self.natoms:
            return self, []

        gases: list[tuple[np.ndarray, Gas]] = []
        for comp in detached_comps:
            comp_sorted = np.sort(comp)
            sub_map = np.full(self.natoms, -1, dtype=np.int32)
            sub_map[comp_sorted] = np.arange(len(comp_sorted), dtype=np.int32)
            sub_pair = None
            if self.pair is not None and self.P.size:
                u = sub_map[self.P[:, 0]]
                v = sub_map[self.P[:, 1]]
                keep = (u >= 0) & (v >= 0)
                if np.any(keep):
                    sub_pair = np.column_stack([u[keep], v[keep]]).astype(
                        np.int32
                    )
            gas_dct: dict[str, Any] = {
                "numbers": np.asarray(self.numbers)[comp_sorted],
                "positions": np.asarray(self.positions, dtype=float)[
                    comp_sorted
                ],
                "sticking": float(sticking),
            }
            if sub_pair is not None:
                gas_dct["pair"] = sub_pair
            gases.append((comp_sorted, Gas.model_validate(gas_dct)))

        remaining = self.remove_atoms(detached_all, local_update=True)
        return remaining, gases

    @override
    def update_geometry(
        self,
        new_positions: np.ndarray,
        *,
        parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
        deep: bool = True,
        exclude_energetics: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Return a copy with new positions and a re-derived bond graph.

        Args:
            new_positions: ``(natoms, 3)`` positions in Angstrom.
            parse_bonds: How to re-infer bonds for the new geometry.
            deep: Deep-copy the intermediate object.
            exclude_energetics: Energy, forces and frequencies describe the
                old geometry, so they are dropped by default. Pass False to
                keep them.
            **kwargs: Ignored; accepted for signature compatibility.
        """
        dct: dict[str, Any] = {
            "numbers": np.array(self.numbers, copy=deep),
            "positions": np.array(new_positions, dtype=float, copy=True),
        }
        if self.cell is not None:
            dct["cell"] = np.array(self.cell, copy=deep)
        if self.pbc is not None:
            dct["pbc"] = np.array(self.pbc, copy=deep)
        for k in AtomTag.__pydantic_fields__:
            val = getattr(self, k)
            if val is not None:
                dct[k] = np.array(val, copy=deep)
        if self.sticking is not None:
            dct["sticking"] = self.sticking
        if not exclude_energetics:
            for k in Energetics.__pydantic_fields__:
                val = getattr(self, k)
                if val is not None:
                    dct[k] = (
                        np.array(val, copy=deep)
                        if isinstance(val, np.ndarray)
                        else val
                    )
        # Preserve extra subclass fields (e.g. Gas.symmetry_number / spin).
        handled = (
            set(Matter.__pydantic_fields__)
            | set(Box.__pydantic_fields__)
            | set(Energetics.__pydantic_fields__)
            | set(BondGraph.__pydantic_fields__)
            | set(AtomTag.__pydantic_fields__)
            | set(GasMixin.__pydantic_fields__)
            | {"positions", "distance"}
        )
        for k in type(self).__pydantic_fields__:
            if k not in handled:
                val = getattr(self, k)
                if val is not None:
                    dct[k] = (
                        np.array(val, copy=deep)
                        if isinstance(val, np.ndarray)
                        else val
                    )
        new_base = SysGraph.from_dict(dct, parse_bonds=parse_bonds)
        if self.distance is not None and new_base.pair is not None:
            dct["distance"] = new_base.get_bond_distance_from_positions()
        if new_base.pair is not None:
            dct["pair"] = new_base.pair
        if self.coordination is not None:
            if self.is_fix is None or self.nfix == 0:
                raise ValueError(
                    "The number of fixed atoms is 0. Please provide `is_fix`."
                )
            dct["coordination"] = np.where(self.is_fix, self.CN, new_base.CN)
        return self.from_dict(dct)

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
        parse_bond_distance: bool = False,
        **kwargs,
    ) -> Self:
        if parse_bonds is not None and len(parse_bonds) == 0:
            parse_bonds = None
        if parse_atoms_is_outer_or_not and parse_bonds is None:
            raise ValueError(
                "parse_bonds must be provided "
                "when parse_atoms_is_outer_or_not is True"
            )
        merged: dict[str, Any] = {**data, **kwargs}
        # Fast single-validation path for raw bond inference (avoids double
        # Pydantic validation and csr -> coo -> column_stack round trips).
        if (
            merged.get("pair") is None
            and parse_bonds is not None
            and parse_bonds.get("method", "raw") == "raw"
            and not parse_bonds.get("infer_order", False)
            and "numbers" in merged
            and "positions" in merged
        ):
            nums_raw = np.asarray(merged["numbers"])
            pos_raw = np.asarray(merged["positions"], dtype=float)
            if (
                nums_raw.ndim == 1
                and pos_raw.ndim == 2
                and pos_raw.shape == (len(nums_raw), 3)
            ):
                raw_cell = merged.get("cell")
                raw_pbc = merged.get("pbc")
                cell_arr = (
                    np.zeros((3, 3), dtype=float)
                    if raw_cell is None
                    else np.asarray(raw_cell, dtype=float)
                )
                pbc_arr = (
                    np.zeros(3, dtype=bool)
                    if raw_pbc is None
                    else np.asarray(raw_pbc, dtype=bool).reshape(3)
                )
                if cell_arr.shape == (3, 3):
                    if parse_bond_distance:
                        pair_arr, dist_arr = _bond_pairs_raw(
                            nums_raw,
                            pos_raw,
                            cell_arr,
                            pbc_arr,
                            cfg=parse_bonds.get("cfg"),
                            workers=int(parse_bonds.get("workers", 1)),
                            return_distances=True,
                        )
                    else:
                        pair_arr = _bond_pairs_raw(
                            nums_raw,
                            pos_raw,
                            cell_arr,
                            pbc_arr,
                            cfg=parse_bonds.get("cfg"),
                            workers=int(parse_bonds.get("workers", 1)),
                            return_distances=False,
                        )
                        dist_arr = None
                    if pair_arr.size:
                        if np.any(pair_arr[:, 0] == pair_arr[:, 1]):
                            raise RuntimeError(
                                "The `pair` should not contain self-loop "
                                "bonds. It is typically caused by the "
                                "structure is periodic and contains too less "
                                "atoms (bulk? surface? etc). "
                            )
                        merged["pair"] = pair_arr
                        if parse_bond_distance and dist_arr is not None:
                            merged["distance"] = dist_arr
                    if parse_atoms_is_outer_or_not:
                        if merged.get("pair") is None:
                            raise RuntimeError(
                                "pair must be provided "
                                "when parse_bonds_outer is True"
                            )
                        sym = _build_symmetric_csr(pair_arr, len(nums_raw))
                        has_vec = np.linalg.norm(cell_arr, axis=1) > 1e-6
                        is_per = bool(np.any(has_vec & pbc_arr))
                        merged["is_outer"] = np.logical_not(
                            check_atoms_is_inner(
                                numbers=nums_raw,
                                geometry=pos_raw,
                                adjacency_csr_symmetric=sym,
                                cell=cell_arr if is_per else None,
                                pbc=pbc_arr if is_per else None,
                            )
                        )
                    return cls.model_validate(merged)

        obj = cls.model_validate(merged)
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
        assert isinstance(pair, np.ndarray)  # noqa: S101 - type narrowing
        if pair.size == 0:
            pair = None

        if len(dct) != ndata:
            obj = super().from_dict(dct, **kwargs)
        if (
            parse_bond_distance
            and obj.pair is not None
            and obj.distance is None
        ):
            obj = obj.model_copy(
                update={"distance": obj.get_bond_distance_from_positions()}
            )
        if parse_atoms_is_outer_or_not:
            if obj.pair is None:
                raise RuntimeError(
                    "pair must be provided "  #
                    "when parse_bonds_outer is True"
                )
            sym = _build_symmetric_csr(obj.P, obj.natoms)
            is_outer: np.ndarray = np.logical_not(
                check_atoms_is_inner(
                    numbers=obj.numbers,
                    geometry=obj.positions,
                    adjacency_csr_symmetric=sym,
                    cell=obj.ase_cell if obj.is_periodic else None,
                    pbc=obj.ase_pbc if obj.is_periodic else None,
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
        exclude_bond_attributes: bool = False,
        exclude_bond_attibutes: bool = False,
        exclude_energetics: bool = False,
        pyarrow_compatible: bool = False,
        **kwargs,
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
        from ase.constraints import FixAtoms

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
        exclude_bond_attributes: bool = False,
        exclude_bond_attibutes: bool = False,
        **kwargs,
    ) -> Atoms:
        drop_bonds = bool(exclude_bond_attributes or exclude_bond_attibutes)
        atoms = Atoms(
            numbers=self.numbers,
            positions=self.positions,
            pbc=self.ase_pbc,
            cell=self.ase_cell,
            info=self.to_dict(
                exclude_none=True,
                exclude_computed_fields=True,
                exclude_bond_attributes=drop_bonds,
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
            from ase.constraints import FixAtoms

            atoms.set_constraint(FixAtoms(mask=self.is_fix))
        return atoms

    ###################################################
    # from/to igraph
    @classmethod
    @override
    def from_igraph(cls, graph: "IGraph", **kwargs) -> Self:
        dct: dict[str, Any] = {
            k: graph[k]
            for k in cls.__pydantic_fields__
            if k in graph.attributes()
        }
        # for atom attribute
        v_attrs = list(graph.vs.attributes())
        r_keys = [f"positions_{k}" for k in "xyz"]
        missing = [k for k in ["numbers", *r_keys] if k not in v_attrs]
        if missing:
            raise ValueError(
                f"The igraph vertices lack the attributes {missing}; "
                f"got {v_attrs}."
            )
        dct["numbers"] = np.asarray(graph.vs["numbers"])
        dct["positions"] = np.column_stack(
            [np.asarray(graph.vs[k]) for k in r_keys]
        )
        per_atom = set(AtomTag.__pydantic_fields__) | {"coordination"}
        for k in set(v_attrs) & per_atom:
            vals = graph.vs[k]
            arr = np.asarray(vals)
            if arr.size:
                dct[k] = arr
        # for bond attribute
        pair = np.asarray(graph.get_edgelist(), dtype=int).reshape(-1, 2)
        e_attrs = set(graph.es.attributes())
        attrs: dict[str, np.ndarray] = {}
        for k in e_attrs & {"order", "distance"}:
            vals = graph.es[k]
            arr = np.asarray(vals)
            if arr.size == 0:
                continue
            if arr.dtype == object:
                if not any(v is not None for v in vals):
                    continue
            elif np.issubdtype(arr.dtype, np.floating) and np.all(
                np.isnan(arr)
            ):
                continue
            attrs[k] = arr
        # igraph stores each bond once regardless of directedness.  BondGraph
        # canonicalizes pair to upper-triangular single-direction form in its
        # model_validator, so we just pass the raw edge list here.
        dct["pair"] = pair
        dct.update(attrs)
        return cls.from_dict(dct, **kwargs)

    def to_igraph(self, *args, **kwargs) -> "IGraph":
        from igraph import Graph as IGraph

        G = IGraph(n=self.natoms, edges=_iter_edges(self.P), directed=False)
        G.vs["numbers"] = np.asarray(self.numbers)
        for i, k in enumerate("xyz"):
            G.vs[f"positions_{k}"] = self.positions[:, i]
        if self.coordination is not None:
            G.vs["coordination"] = np.asarray(self.coordination)
        for k in AtomTag.__pydantic_fields__:
            v = getattr(self, k)
            if v is not None:
                G.vs[k] = np.asarray(v)
        G.es["source"] = np.asarray(self.source)
        G.es["target"] = np.asarray(self.target)
        if self.distance is not None:
            G.es["distance"] = np.asarray(self.distance)
        for k in (
            Box.__pydantic_fields__.keys()
            | Energetics.__pydantic_fields__.keys()
        ):
            v = getattr(self, k)
            if v is not None:
                G[k] = v
        return G

    @override
    @classmethod
    def SUPPORTED_CONVERT_FORMATS(cls) -> Sequence[str]:
        # result = ("ase", "pygdata", "igraph", "networkx", "rustworkx")
        return (*tuple(super().SUPPORTED_CONVERT_FORMATS()), "ase", "igraph")
