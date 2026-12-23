from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast, override

import numpy as np
import pydantic
from numpy.typing import ArrayLike
from scipy import sparse as sp

from graphatoms.base import NDArray, OurFrozenModel, numpy_validator
from graphatoms.system._canonical import (
    _hash_text,
    _iter_edges,
    canonical_key,
    canonical_key_from_arrays,
    canonical_key_nauty,
    canonical_key_sparse,
)
from graphatoms.system._cycles import (
    _chordless_cycle_tuples,
    _subgraph_edges,
    chordless_cycles,
)
from graphatoms.system._match_utils import (
    count_distinct_sites,
    count_match_sites,
    deduplicate_match_sites,
    match_rows_to_sparse,
    matchmode2nmatch,
    subgraph_isomorphisms_between,
)
from graphatoms.system._match_utils import match as _match_impl
from graphatoms.system.atoms import Matter
from graphatoms.system.subiso import (
    Algorithm,
    Backend,
    subgraph_isomorphisms,
)
from graphatoms.system.subiso import node_colors as _node_colors
from graphatoms.utils.bytestool import hash_string

if TYPE_CHECKING:
    from igraph import Graph as IGraph
    from rdkit.Chem import Mol as RDMol

__all__ = [
    "BondGraph",
    "canonical_key",
    "canonical_key_from_arrays",
    "canonical_key_nauty",
    "canonical_key_sparse",
    "chordless_cycles",
    "count_distinct_sites",
    "count_match_sites",
    "deduplicate_match_sites",
    "match",
    "match_rows_to_sparse",
    "matchmode2nmatch",
    "subgraph_isomorphisms_between",
]


def _canonicalize_pair(pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a bond pair array to canonical upper-triangular form."""
    pair = np.asarray(pair, dtype="int32")
    if pair.size == 0:
        shape = (0, 2) if pair.ndim != 2 else (pair.shape[0], 2)
        empty = np.empty(shape, dtype="int32")
        empty.setflags(write=False)
        return empty, np.empty(0, dtype=int)

    u = pair[:, 0]
    v = pair[:, 1]
    if np.all(u <= v) and (
        pair.shape[0] == 1
        or bool(
            np.all((u[1:] > u[:-1]) | ((u[1:] == u[:-1]) & (v[1:] > v[:-1])))
        )
    ):
        if pair.flags.writeable:
            pair = pair.copy()
            pair.setflags(write=False)
        return pair, np.arange(pair.shape[0], dtype=int)

    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    if lo.min() >= 0 and hi.min() >= 0:
        key = (lo << 32) | hi
        uniq_keys, first = np.unique(key, return_index=True)
        normalized = np.column_stack(
            [
                (uniq_keys >> 32).astype("int32"),
                (uniq_keys & 0xFFFFFFFF).astype("int32"),
            ]
        )
        normalized.setflags(write=False)
        return normalized, np.asarray(first, dtype=int)

    pair_sorted = np.sort(pair, axis=1)
    uniq, inverse = np.unique(pair_sorted, axis=0, return_inverse=True)
    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    rank = np.empty(order.size, dtype=int)
    rank[order] = np.arange(order.size)
    slots = rank[np.asarray(inverse).reshape(-1)]
    take = np.unique(slots, return_index=True)[1]
    out = uniq[order]
    out.setflags(write=False)
    return out, np.asarray(take, dtype=int)


class _FrozenStrList(list[str]):
    """Read-only ``list[str]`` returned by :attr:`BondGraph.hashes`.

    Preserves ``list`` equality, JSON serialization, and ``@cached_property``
    identity while forbidding in-place mutation of cached WL hashes.
    """

    def _forbid(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise TypeError("BondGraph.hashes is immutable.")

    def __copy__(self) -> _FrozenStrList:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _FrozenStrList:
        del memo
        return self

    def __reduce__(
        self,
    ) -> tuple[type[_FrozenStrList], tuple[tuple[str, ...]]]:
        return (_FrozenStrList, (tuple(self),))

    __setitem__ = _forbid  # type: ignore[assignment]
    __delitem__ = _forbid  # type: ignore[assignment]
    __iadd__ = _forbid  # type: ignore[assignment]
    __imul__ = _forbid  # type: ignore[assignment]
    append = _forbid
    clear = _forbid
    extend = _forbid
    insert = _forbid
    pop = _forbid
    remove = _forbid
    reverse = _forbid
    sort = _forbid  # type: ignore[assignment]


class BondGraph(Matter, OurFrozenModel):
    """Atoms plus an undirected bond list and optional coordination."""

    coordination: Annotated[NDArray, numpy_validator("uint8")] | None = None
    pair: Annotated[NDArray, numpy_validator("int32", (-1, 2))] | None = None

    @pydantic.model_validator(mode="after")
    def __check_atoms_and_bonds(self) -> Self:
        if (
            self.coordination is not None
            and len(self.coordination) != self.natoms
        ):
            raise ValueError(
                "Invalid shape for `coordination`: Len(coordination)="
                f"{len(self.coordination)} but natoms={self.natoms}."
            )
        if self.pair is not None:
            normalized, take = _canonicalize_pair(self.pair)
            if normalized.shape != self.pair.shape or not np.array_equal(
                normalized, self.pair
            ):
                if normalized.flags.writeable:
                    normalized = np.array(normalized, copy=True)
                    normalized.setflags(write=False)
                object.__setattr__(self, "pair", normalized)
                self._after_pair_canonicalized(take)
        if self.nbonds != 0:
            assert isinstance(self.pair, np.ndarray), (  # noqa: S101
                "The `pair` should be a numpy array if nbonds > 0."
            )
            if self.pair.ndim != 2 or self.pair.shape[1] != 2:
                raise ValueError(
                    "The `pair` should be a 2D array with shape (nbonds, 2)."
                    f" But we got {self.pair.shape} instead."
                )
            if self.pair.min() < 0 or self.pair.max() >= self.natoms:
                raise ValueError(
                    "The `pair` holds atom indices outside "
                    f"[0, {self.natoms}): min={self.pair.min()}, "
                    f"max={self.pair.max()}."
                )
            if np.any(self.pair[:, 0] == self.pair[:, 1]):
                raise ValueError(
                    "The `pair` should not contain self-loop bonds. It "
                    "is typically caused by the structure is periodic "
                    "and contains too less atoms (bulk? surface? etc). "
                )
            for k in BondGraph.__pydantic_fields__:
                if k in Matter.__pydantic_fields__ or k == "coordination":
                    continue
                v = getattr(self, k, None)
                if v is not None and v.shape[0] != self.nbonds:
                    raise ValueError(
                        f"Invalid shape for `{k}`: Len({k})="
                        f"{len(v)} but nbonds={self.nbonds}."
                    )
        return self

    def _after_pair_canonicalized(self, take: np.ndarray) -> None:
        """Re-align per-bond subclass fields with the canonical ``pair``."""

    @override
    def _string(self) -> str:
        lst = [f"{self.nbonds}Bonds"]
        if self.coordination is not None:
            lst.append("Sub")
        return ",".join(lst)

    @cached_property
    def nbonds(self) -> int:
        if self.pair is None:
            return 0
        return self.pair.shape[0]

    @cached_property
    def source(self) -> NDArray:
        return self.P[:, 0]

    @cached_property
    def target(self) -> NDArray:
        return self.P[:, 1]

    @cached_property
    def P(self) -> NDArray:
        if self.pair is None:
            empty = np.empty((0, 2), dtype="int32")
            empty.setflags(write=False)
            return empty
        return self.pair

    @property
    def CN(self) -> np.ndarray:
        """Coordination numbers as int64."""
        if self.coordination is not None:
            return self.coordination.astype(np.int64)
        return self.CN_MATRIX

    ###################################################
    # Some functions by `igraph`
    @cached_property
    def __IGRAPH(self) -> IGraph:
        from igraph import Graph as IGraph

        g = IGraph(n=self.natoms, edges=_iter_edges(self.P), directed=False)
        assert not g.has_multiple(), "This graph has multiple edges."  # noqa: S101
        return g

    @cached_property
    def __COLOR(self) -> np.ndarray:
        z = np.char.mod("%d-", self.numbers)
        cn = np.char.mod("%d-", self.CN)
        arr = np.char.add(z, cn)
        arr.setflags(write=False)
        return arr

    @cached_property
    def node_colors(self) -> np.ndarray:
        """Integer vertex colours ``Z * 256 + CN`` used for matching."""
        arr = _node_colors(self.numbers, self.CN)
        arr.setflags(write=False)
        return arr

    def get_igcolor(self, return_str: bool = False) -> np.ndarray:
        """Get the igraph color array (string or int)."""
        if return_str:
            return self.__COLOR
        arr = self.CN * 200 + self.numbers
        arr.setflags(write=False)
        return arr

    def _igraph_ref(self) -> IGraph:
        """Internal read-only reference to the cached igraph instance."""
        return self.__IGRAPH

    def get_igraph(self) -> IGraph:
        """Return a copy of the igraph object so callers cannot mutate cache."""
        return self.__IGRAPH.copy()

    def bond_difference(
        self, other: BondGraph
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Get the ``(broken_bonds, formed_bonds)`` difference."""
        edges1 = {(int(u), int(v)) for u, v in self.P.tolist()}
        edges2 = {(int(u), int(v)) for u, v in other.P.tolist()}
        return sorted(edges1 - edges2), sorted(edges2 - edges1)

    @cached_property
    def n_graph_automorphisms(self) -> int:
        """Number of automorphisms of the element-coloured bond graph."""
        return self.__IGRAPH.count_automorphisms_vf2(self.numbers)

    def get_hop_distance(self, k: list[int] | np.ndarray) -> np.ndarray:
        k_idx = self.get_index(k, self.natoms)
        d: list = self.__IGRAPH.distances(k_idx)
        return np.asarray(d).min(axis=0)

    def get_chordless_cycles(
        self,
        batch_nbr_order: int = 3,
        batch: ArrayLike | list[int | bool] | int | None = None,
        max_ncore: Literal[3, 4, 5, 6] = 3,
    ) -> np.ndarray:
        """Get chordless cycles mask array for specific core numbers."""
        return chordless_cycles(
            igraph=self.__IGRAPH,
            batch_nbr_order=batch_nbr_order,
            max_ncore=max_ncore,
            batch=batch,
        )

    def get_match_mode(
        self,
        pattern: BondGraph,
        algorithm: Algorithm = "lad",
        return_match_target: bool | Literal["sparse"] = False,
        only_number_color: bool = False,
        only_count: bool = False,
        *,
        backend: Backend = "igraph",
        induced: bool = True,
        unique_sites: bool = False,
    ) -> int | np.ndarray | sp.csr_array | None:
        """Match two BondGraphs by coloured subgraph isomorphism."""
        if self.check_induced_graph():
            raise ValueError(
                "Only non-CN instance of BondGraph can call this method."
            )
        if pattern.coordination is None:
            raise ValueError("Only has-CN instance can be set as pattern.")
        return match(
            pattern=pattern,
            pattern4match=self,
            algorithm=algorithm,
            return_match_target=return_match_target,
            only_number_color=only_number_color,
            only_count=only_count,
            backend=backend,
            induced=induced,
            unique_sites=unique_sites,
        )

    ###################################################
    # Some functions by `scipy.sparse`
    @cached_property
    def CN_MATRIX(self) -> np.ndarray:
        arr = np.bincount(self.P.ravel(), minlength=self.natoms).astype(
            np.int64
        )
        arr.setflags(write=False)
        return arr

    @cached_property
    def MATRIX(self) -> sp.csr_array:
        order = np.ones(self.nbonds, bool)
        mat = sp.csr_array(
            (order, (self.source, self.target)),
            shape=(self.natoms, self.natoms),
        )
        mat.data.setflags(write=False)
        mat.indices.setflags(write=False)
        mat.indptr.setflags(write=False)
        return mat

    def check_induced_graph(self) -> bool:
        if self.coordination is None:
            return False
        v0 = self.CN_MATRIX
        v1 = self.coordination
        return bool(np.any(v0 != v1))

    @cached_property
    def __NEIGHBOR_CSR(self) -> tuple[np.ndarray, np.ndarray]:
        """``(indptr, indices)`` of the symmetric adjacency as compact int32."""
        pairs = self.P
        if pairs.size:
            rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
            cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
            data = np.ones(len(rows), dtype=bool)
        else:
            rows = np.empty(0, dtype=np.int32)
            cols = np.empty(0, dtype=np.int32)
            data = np.empty(0, dtype=bool)
        sym = sp.csr_array(
            (data, (rows, cols)), shape=(self.natoms, self.natoms)
        )
        sym.sum_duplicates()
        sym.sort_indices()
        indptr = np.asarray(sym.indptr, dtype=np.int32)
        indices = np.asarray(sym.indices, dtype=np.int32)
        indptr.setflags(write=False)
        indices.setflags(write=False)
        return indptr, indices

    def _neighbor_csr(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the cached read-only ``int32`` symmetric CSR adjacency."""
        return self.__NEIGHBOR_CSR

    def _get_neighbors_numpy(self, i: int) -> np.ndarray:
        """Get the first neighbors of index ``i``."""
        idx1 = self.source[self.target == i]
        idx2 = self.target[self.source == i]
        return np.unique(np.append(idx1, idx2))

    def _get_neighbor_igraph(
        self,
        i: int | list[int] | np.ndarray,
        *args: Any,
        hop: int = 1,
        **kwargs: Any,
    ) -> np.ndarray:
        if isinstance(i, int):
            i = [i]
        result: list[list[int]] = self.__IGRAPH.neighborhood(
            i,
            order=int(hop),
            mode="all",
            mindist=0,
        )
        if len(result) == 0:
            return np.array([])
        return np.unique(np.concatenate(result))

    def get_neighbors(
        self,
        i: int | list[int] | np.ndarray,
        exclude_i: bool = False,
        *,
        hop: int = 1,
    ) -> np.ndarray:
        """Get neighbours within ``hop`` bond hops of atom index(es) ``i``."""
        from graphatoms.geometry.neighbors import k_hop_neighbors

        hop_int = int(hop)
        if hop_int < 0:
            raise ValueError(f"hop must be >= 0, got {hop}.")
        if isinstance(i, (bool, np.bool_)):
            raise TypeError(
                "Atom index `i` must be an integer, index sequence, or "
                "boolean mask, not a scalar bool."
            )
        seeds = self.get_index(i, self.natoms).astype(np.intp, copy=False)
        if seeds.size == 0:
            return np.empty(0, dtype=np.intp)
        indptr, indices = self._neighbor_csr()
        nbrs, _ = k_hop_neighbors(seeds, hop_int, indptr, indices)
        if exclude_i:
            nbrs = np.setdiff1d(nbrs, seeds)
        return nbrs

    @cached_property
    def __get_connected_components(self) -> tuple[int, np.ndarray]:
        return sp.csgraph.connected_components(
            csgraph=self.MATRIX,
            directed=False,
            return_labels=True,
        )

    @cached_property
    def connected_components_number(self) -> int:
        return self.__get_connected_components[0]

    @cached_property
    def connected_components(self) -> list[np.ndarray]:
        """Return the connected components sorted by size descending."""
        n_comp: int = self.connected_components_number
        if n_comp == 0 or self.natoms == 0:
            return []
        labels = np.asarray(self.__get_connected_components[1])
        order = np.argsort(labels, kind="stable")
        bounds = np.cumsum(np.bincount(labels, minlength=n_comp))[:-1]
        result = np.split(order, bounds)
        for comp in result:
            comp.setflags(write=False)
        return sorted(result, reverse=True, key=len)

    @cached_property
    def connected_components_biggest(self) -> np.ndarray:
        comps = self.connected_components
        if not comps:
            return np.empty(0, dtype=int)
        return comps[0]

    @cached_property
    def is_connected(self) -> bool:
        return self.connected_components_number == 1

    ###################################################
    # Some functions for `weisfeiler lehman algorithm`
    def _weisfeiler_lehman_step(
        self,
        atomcolor: Sequence[str | int] | np.ndarray | None = None,
        distance: np.ndarray | None = None,
        distance_digits: int = 2,
    ) -> list[str]:
        """Return one Weisfeiler-Lehman refinement round for every vertex."""
        if atomcolor is None:
            colors: list[str] = [str(z) for z in self.numbers.tolist()]
        elif isinstance(atomcolor, list) and (
            not atomcolor or isinstance(atomcolor[0], str)
        ):
            colors = cast(list[str], atomcolor)
        else:
            colors = [str(x) for x in np.asarray(atomcolor).tolist()]
        assert len(colors) == self.natoms  # noqa: S101
        if distance is None:
            indptr, indices = self.__NEIGHBOR_CSR
            n = self.natoms
            out: list[str] = [""] * n
            block = 4096
            for a0 in range(0, n, block):
                a1 = min(a0 + block, n)
                p0 = int(indptr[a0])
                p1 = int(indptr[a1])
                ptr_list = indptr[a0 : a1 + 1].tolist()
                nbr_list = indices[p0:p1].tolist()
                for local_i, i in enumerate(range(a0, a1)):
                    s0 = ptr_list[local_i] - p0
                    s1 = ptr_list[local_i + 1] - p0
                    out[i] = _hash_text(
                        colors[i]
                        + "\x00"
                        + "|".join(sorted(colors[j] for j in nbr_list[s0:s1]))
                    )
            return out
        quantized = np.round(
            np.asarray(distance, dtype="float64"), distance_digits
        )
        quantized = np.where(quantized == 0.0, 0.0, quantized)
        assert len(quantized) == self.nbonds, (  # noqa: S101
            f"The `distance` should have {self.nbonds} values, "
            f"but {len(quantized)} got."
        )
        incident: list[list[tuple[int, str]]] = [[] for _ in range(self.natoms)]
        for (i, j), d in zip(self.P.tolist(), quantized.tolist(), strict=True):
            text = f"{d:08.{distance_digits}f}"
            incident[i].append((j, text))
            incident[j].append((i, text))
        # Pair each neighbor colour directly with its incident bond length so
        # swapping bond lengths between distinct neighbor species changes the
        # WL label.
        return [
            _hash_text(
                "\x00".join(
                    [
                        label,
                        "|".join(
                            sorted(f"{colors[j]}:{text}" for j, text in items)
                        ),
                    ]
                ),
            )
            for label, items in zip(colors, incident, strict=True)
        ]

    def _weisfeiler_lehman_labels(
        self,
        atomcolor: Sequence[str | int] | np.ndarray | None = None,
        hash_depth: int = 3,
        distance: np.ndarray | None = None,
        distance_digits: int = 2,
    ) -> list[str]:
        """Iterate the Weisfeiler-Lehman step and return the final labels."""
        if atomcolor is None:
            labels: list[str] = [
                f"{z}-{c}-"
                for z, c in zip(
                    self.numbers.tolist(), self.CN.tolist(), strict=True
                )
            ]
        elif isinstance(atomcolor, list) and (
            not atomcolor or isinstance(atomcolor[0], str)
        ):
            labels = list(cast(list[str], atomcolor))
        else:
            labels = [str(x) for x in np.asarray(atomcolor).tolist()]
        for _ in range(hash_depth):
            labels = self._weisfeiler_lehman_step(
                atomcolor=labels,
                distance=distance,
                distance_digits=distance_digits,
            )
        return labels

    @cached_property
    def hashes(self) -> list[str]:
        """Immutable cached per-atom Weisfeiler-Lehman hashes (depth 3)."""
        return _FrozenStrList(self._weisfeiler_lehman_labels(hash_depth=3))

    @pydantic.validate_call
    def get_weisfeiler_lehman_hashes(
        self,
        hash_depth: pydantic.PositiveInt = 3,
    ) -> list[str]:
        """Return hash value for each atom."""
        if hash_depth == 3:
            return list(self.hashes)
        return self._weisfeiler_lehman_labels(hash_depth=hash_depth)

    def get_canonical_key(
        self,
        method: Literal["bliss", "bliss_sparse", "nauty", "weisfeiler_lehman"]
        | str = "bliss",
    ) -> str:
        """Return the canonical key for the bond graph."""
        if method == "weisfeiler_lehman":
            return hash_string(",".join(sorted(self.hashes)))
        if method == "bliss":
            return self._bliss_key
        if method == "bliss_sparse":
            return self._bliss_sparse_key
        if method == "nauty":
            return self._nauty_key
        raise ValueError(f"Unknown method for `get_canonical_key`: {method}")

    @cached_property
    def _bliss_key(self) -> str:
        colors = self.get_igcolor(return_str=False)
        return canonical_key(self.__IGRAPH, colors, edges=self.P)

    @cached_property
    def _bliss_sparse_key(self) -> str:
        colors = self.get_igcolor(return_str=False)
        return canonical_key_sparse(self.__IGRAPH, colors, edges=self.P)

    @cached_property
    def _nauty_key(self) -> str:
        colors = self.get_igcolor(return_str=False)
        return canonical_key_nauty(self.natoms, self.P, colors)

    @cached_property
    @override
    def hash(self) -> str:
        return self.get_canonical_key(method="weisfeiler_lehman")

    ###################################################
    # from/to RDKit
    def to_rdmol(self, **kw: Any) -> RDMol:
        from graphatoms.utils.rdutils import get_rdmol

        return get_rdmol(
            numbers=self.numbers,
            source=self.source,
            target=self.target,
            infer_order=False,
            charge=0,
            **kw,
        )

    @classmethod
    def from_rdmol(cls, rdmol: RDMol, **kw: Any) -> Self:
        raise NotImplementedError

    ###################################################
    # from/to igraph
    def to_igraph(self, **kw: Any) -> IGraph:
        from igraph import Graph as IGraph

        g = IGraph(n=self.natoms, edges=_iter_edges(self.P), directed=False)
        g.vs["numbers"] = np.asarray(self.numbers)
        g.es["source"] = np.asarray(self.source)
        g.es["target"] = np.asarray(self.target)
        return g

    @classmethod
    def from_igraph(cls, graph: IGraph, **kw: Any) -> Self:
        raise NotImplementedError

    ###################################################
    # from/to PyG Data
    def to_pygdata(self, **kw: Any) -> Any:
        raise NotImplementedError

    @classmethod
    def from_pygdata(cls, data: Any) -> Self:
        raise NotImplementedError


def match(
    pattern: BondGraph,
    pattern4match: BondGraph,
    algorithm: Algorithm = "lad",
    return_match_target: bool | Literal["sparse"] = False,
    only_number_color: bool = False,
    only_count: bool = False,
    *,
    backend: Backend = "igraph",
    induced: bool = True,
    unique_sites: bool = False,
) -> int | np.ndarray | sp.csr_array | None:
    """Match two :class:`BondGraph` instances by subgraph isomorphism."""
    return _match_impl(
        pattern=pattern,
        pattern4match=pattern4match,
        algorithm=algorithm,
        return_match_target=return_match_target,
        only_number_color=only_number_color,
        only_count=only_count,
        backend=backend,
        induced=induced,
        unique_sites=unique_sites,
        _expected_cls=BondGraph,
    )


# Keep private & public symbols reachable from graphatoms.system.bonds.
_ = (_chordless_cycle_tuples, _subgraph_edges, subgraph_isomorphisms)
