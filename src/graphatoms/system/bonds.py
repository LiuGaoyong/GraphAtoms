import warnings
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast, override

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
]


def _canonicalize_pair(pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a bond pair array to canonical upper-triangular form.

    Any input shape (upper-triangular, lower-triangular, symmetric
    bidirectional (i, j)/(j, i), or mixed) is reduced to exactly one row
    per bond, with the convention ``(min(i, j), max(i, j))``.  Rows are
    then sorted ascending so the output is deterministic.

    The SysGraph contract is that ``pair`` stores one row per unique bond.
    Consumers that need a symmetric adjacency view build it locally (e.g.,
    ``MATRIX + MATRIX.T``, or feeding the single-direction edge list into
    an igraph directed graph and calling ``as_undirected()``).

    Args:
        pair: (nbonds, 2) int32 array of atom indices.

    Returns:
        A tuple ``(pair, take)``.  The first element is a new ``int32``
        array with shape ``(n_unique_bonds, 2)`` where each row satisfies
        ``row[0] < row[1]``.  The second element contains, for every output
        row, the index of the input row it came from, so a per-bond array
        ``values`` of length ``len(pair)`` is re-aligned by
        ``values[take]``.
    """
    pair = np.asarray(pair, dtype="int32")
    if pair.size == 0:
        shape = (0, 2) if pair.ndim != 2 else (pair.shape[0], 2)
        return np.empty(shape, dtype="int32"), np.empty(0, dtype=int)

    u = pair[:, 0]
    v = pair[:, 1]
    # Fast path: the overwhelmingly common case from serialization is
    # already upper-triangular and strictly lexicographically increasing.
    if np.all(u <= v) and (
        pair.shape[0] == 1
        or bool(
            np.all((u[1:] > u[:-1]) | ((u[1:] == u[:-1]) & (v[1:] > v[:-1])))
        )
    ):
        return pair, np.arange(pair.shape[0], dtype=int)

    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    if lo.min() >= 0 and hi.min() >= 0:
        # Pack (lo, hi) into one int64 key so np.unique sorts 1D integers
        # instead of slow void-structured 2D rows.  For non-negative int32
        # indices the packed order is identical to lexicographic (lo, hi).
        key = (lo << 32) | hi
        uniq_keys, first = np.unique(key, return_index=True)
        normalized = np.column_stack(
            [
                (uniq_keys >> 32).astype("int32"),
                (uniq_keys & 0xFFFFFFFF).astype("int32"),
            ]
        )
        return normalized, np.asarray(first, dtype=int)

    # Invalid (negative) indices: keep exact historical behaviour so the
    # model validator raises the appropriate range error.
    pair_sorted = np.sort(pair, axis=1)
    uniq, inverse = np.unique(pair_sorted, axis=0, return_inverse=True)
    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    rank = np.empty(order.size, dtype=int)
    rank[order] = np.arange(order.size)
    slots = rank[np.asarray(inverse).reshape(-1)]
    take = np.unique(slots, return_index=True)[1]
    return uniq[order], np.asarray(take, dtype=int)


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
                # Frozen model — mutate via object.__setattr__.
                object.__setattr__(self, "pair", normalized)
                self._after_pair_canonicalized(take)
        if self.nbonds != 0:
            assert isinstance(self.pair, np.ndarray), (  # noqa: S101 - type narrowing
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
                else:
                    v = getattr(self, k, None)
                    if v is not None and v.shape[0] != self.nbonds:
                        raise ValueError(
                            f"Invalid shape for `{k}`: Len({k})="
                            f"{len(v)} but nbonds={self.nbonds}."
                        )
            # `_canonicalize_pair` leaves unique (min, max) rows and
            # self-loops are rejected above, so the graph is simple without
            # building an igraph object here.
        return self

    def _after_pair_canonicalized(self, take: np.ndarray) -> None:
        """Re-align per-bond subclass fields with the canonical ``pair``.

        Called by the model validator whenever ``pair`` had to be reordered or
        deduplicated; ``take[i]`` is the input row that supplies output row
        ``i``.  Subclasses that add a field holding one value per bond must
        override this to apply ``values[take]`` to it.
        """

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
            return np.array([[]], dtype="int32").reshape(-1, 2)
        return self.pair

    @property
    def CN(self) -> np.ndarray:
        """Coordination numbers as int64.

        ``coordination`` is stored as uint8; it is widened here so callers can
        do arithmetic on it (e.g., colour codes) without silent wraparound.
        """
        if self.coordination is not None:
            return self.coordination.astype(np.int64)
        else:
            return self.CN_MATRIX

    ###################################################
    # Some functions by `igraph`
    @cached_property
    def __IGRAPH(self) -> "IGraph":
        from igraph import Graph as IGraph

        # `P` stores each undirected bond once, so an undirected graph is
        # simple without a directed -> undirected round trip.
        g = IGraph(n=self.natoms, edges=_iter_edges(self.P), directed=False)
        assert not g.has_multiple(), "This graph has multiple edges."  # noqa: S101 - internal invariant
        return g

    @cached_property
    def __COLOR(self) -> np.ndarray:
        z = np.char.mod("%d-", self.numbers)
        cn = np.char.mod("%d-", self.CN)
        return np.char.add(z, cn)

    @cached_property
    def node_colors(self) -> np.ndarray:
        """Integer vertex colours ``Z * 256 + CN`` used for matching."""
        return _node_colors(self.numbers, self.CN)

    def get_igcolor(self, return_str: bool = False) -> np.ndarray:
        """Get the igraph color array (string or int)."""
        if return_str:
            return self.__COLOR
        else:
            return self.CN * 200 + self.numbers

    def get_igraph(self) -> "IGraph":
        """Return the igraph object which only edges included."""
        return self.__IGRAPH

    def bond_difference(
        self, other: "BondGraph"
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Get the bond difference between two bond graphs.

        Args:
            other (BondGraph): the other bond graph.

        Returns two lists:
            first: the break bonds.
            second: the make bonds.
        """
        edges1 = {(int(u), int(v)) for u, v in self.P.tolist()}
        edges2 = {(int(u), int(v)) for u, v in other.P.tolist()}
        return sorted(edges1 - edges2), sorted(edges2 - edges1)

    @cached_property
    def n_graph_automorphisms(self) -> int:
        """Number of automorphisms of the element-coloured bond graph.

        This counts every atom permutation that preserves the bond graph,
        including reflections and internal rotations, so it is *not* the
        rotational symmetry number used in thermochemistry (see
        ``Gas.rotational_symmetry_number``).
        """
        return self.__IGRAPH.count_automorphisms_vf2(self.numbers)

    def get_hop_distance(self, k: list[int] | np.ndarray) -> np.ndarray:
        k = self.get_index(k, self.natoms)
        d: list = self.__IGRAPH.distances(k)
        return np.asarray(d).min(axis=0)

    def get_chordless_cycles(
        self,
        batch_nbr_order: int = 3,
        batch: ArrayLike | list[int | bool] | int | None = None,
        max_ncore: Literal[3, 4, 5, 6] = 3,
    ) -> np.ndarray:
        """Got chordless cycles mask array for specific core numbers.

        Args:
            batch_nbr_order (int, optional): the max number of neighbors
                of a site. Defaults to 3.
            batch (np.ndarray | list[int | bool] | None, optional):
                the batch atoms of calculation. Default to None.
            max_ncore (Literal[3, 4, 5, 6], optional): The maximum
                number of core atoms in a site. Defaults to 3.

        Returns:
            np.ndarray: (n_site, n_atoms) boolean matrix
        """
        return chordless_cycles(
            igraph=self.__IGRAPH,
            batch_nbr_order=batch_nbr_order,
            max_ncore=max_ncore,
            batch=batch,
        )

    def get_match_mode(
        self,
        pattern: "BondGraph",
        algorithm: Algorithm = "lad",
        return_match_target: bool | Literal["sparse"] = False,
        only_number_color: bool = False,
        only_count: bool = False,
        *,
        backend: Backend = "igraph",
        induced: bool = True,
        unique_sites: bool = False,
    ) -> int | np.ndarray | sp.csr_array | None:
        """Match two pattern by subisomorphisms algorithm.

        Args:
            pattern (AtomsPattern): the target pattern(small).
            algorithm (Literal["lad", "vf2"], optional): the igraph
                algorithm; other backends always use VF2.  Defaults to
                "lad".
            return_match_target: ``False`` (default) returns compact
                ``(N_match, N_pattern)`` rows (no ``-1`` padding).
                ``"sparse"`` returns a ``scipy.sparse.csr_array`` of shape
                ``(N_match, N_system)`` storing ``pattern_idx + 1`` with zero
                ``-1`` entries.  ``True`` returns the legacy dense
                ``(N_match, N_system)`` ``-1``-padded layout (deprecated:
                uses O(N_match * N_system) memory).
            only_number_color (bool, optional): wether only color
                by numbers. Defaults to False.
            only_count (bool, optional): wether only return matching number.
                Defaults to False.
            backend: Graph library for the search (see :func:`match`).
            induced: Require induced subgraphs. Defaults to True.
            unique_sites: If True, keep one lexicographically first
                representative row per unordered target-atom set (removes
                symmetry-equivalent permutations of the same site).

        Returns:
            int | None | np.ndarray | sp.csr_array:
                If only_count is True, the result is the integer.
                Otherwise, the result is None when no matching found.
                    If matched, a (N_match, N_pattern) shaped numpy.ndarray
                    is returned by default, a sparse CSR array when
                    ``return_match_target="sparse"``, or (N_match, N_system)
                    when ``return_match_target=True``.
        """
        if self.check_induced_graph():
            raise ValueError(
                "Only non-CN instance of BondGraph can call this method."
            )
        if not pattern.check_induced_graph():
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
        return np.bincount(self.P.ravel(), minlength=self.natoms).astype(
            np.int64
        )

    @cached_property
    def MATRIX(self) -> sp.csr_array:
        order = np.ones(self.nbonds, bool)
        return sp.csr_array(
            (order, (self.source, self.target)),
            shape=(self.natoms, self.natoms),
        )

    def check_induced_graph(self) -> bool:
        if self.coordination is None:
            return False
        else:
            v0 = self.CN_MATRIX
            v1 = self.coordination
            return bool(np.any(v0 != v1))

    @cached_property
    def __NEIGHBOR_CSR(self) -> tuple[np.ndarray, np.ndarray]:
        """``(indptr, indices)`` of the symmetric adjacency as compact int32.

        Row ``i`` (``indices[indptr[i]:indptr[i + 1]]``) is the sorted, unique
        set of first neighbours of atom ``i``.  Stored as read-only ``int32``
        NumPy arrays (~10x smaller than Python ``list[int]`` on 50k+ atoms).
        """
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
        """Get the first neighbors of index `i`."""
        idx1 = self.source[self.target == i]
        idx2 = self.target[self.source == i]
        return np.unique(np.append(idx1, idx2))

    def _get_neighbor_igraph(
        self,
        i: int | list[int] | np.ndarray,
        *args,
        hop: int = 1,
        **kwargs,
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
        else:
            return np.unique(np.concatenate(result))

    def get_neighbors(
        self,
        i: int | list[int] | np.ndarray,
        exclude_i: bool = False,
        *,
        hop: int = 1,
    ) -> np.ndarray:
        """Get neighbours within ``hop`` bond hops of atom index(es) ``i``.

        Uses the compact symmetric CSR adjacency via :func:`k_hop_neighbors`
        so calling this method does not trigger lazy igraph construction.

        Args:
            i: Single atom index or sequence/array of seed indices.
            exclude_i: When True, remove the seed indices from the result.
            hop: Maximum bond-hop distance (must be ``>= 0``). Defaults to 1.

        Returns:
            Sorted 1D NumPy array of reachable atom indices.
        """
        from graphatoms.geometry.neighbors import k_hop_neighbors

        hop_int = int(hop)
        if hop_int < 0:
            raise ValueError(f"hop must be >= 0, got {hop}.")
        seeds = (
            np.asarray([i], dtype=np.intp)
            if isinstance(i, (int, np.integer))
            else np.asarray(i, dtype=np.intp).ravel()
        )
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
        """Return the connected components sorted by size in descending order.

        Each connected component is represented as a NumPy array containing the
        indices where the corresponding component label appears. The labels are
        taken from the internal connected-components result and range from ``0``
        to ``self.connected_components_number - 1``.

        Returns:
            list[np.ndarray]: A list of unique index arrays, one for each
                connected component, sorted from largest to smallest.
        """
        labels = np.asarray(self.__get_connected_components[1])
        n: int = self.connected_components_number
        # One stable sort instead of one `labels == i` scan per component:
        # members of each component stay in ascending index order.
        order = np.argsort(labels, kind="stable")
        bounds = np.cumsum(np.bincount(labels, minlength=n))[:-1]
        result = np.split(order, bounds)
        # Same tie-breaking as before: `sorted` is stable, so equal-sized
        # components keep their label order.
        return sorted(result, reverse=True, key=len)

    @cached_property
    def connected_components_biggest(self) -> np.ndarray:
        return self.connected_components[0]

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
        """Return hash string for each vertex by weisfeiler lehman algorithm.

        Reference:
            https://arxiv.org/pdf/1707.05005.pdf
            http://www.jmlr.org/papers/volume12/shervashidze11a/shervashidze11a.pdf
            https://www.cnblogs.com/cyz666/p/9167507.html

        Args:
            atomcolor (list[str] | list[ int] | np.ndarray | None, optional):
                The vertex color in interger or string type. Defaults to None.
                If it is None, the value will be set as atomic number.
            distance (np.ndarray | None, optional): one value per bond, row
                aligned with ``pair``.  When given, the quantized incident
                bond lengths join the vertex label.  Defaults to None, which
                keeps the plain topology-only label.
            distance_digits (int, optional): decimal places the bond lengths
                are rounded to.  Defaults to 2.

        Returns:
            np.ndarray | list[str]: the hash string for each vertex.
        """
        if atomcolor is None:
            colors: list[str] = [str(z) for z in self.numbers.tolist()]
        elif isinstance(atomcolor, list) and (
            not atomcolor or isinstance(atomcolor[0], str)
        ):
            colors = cast(list[str], atomcolor)
        else:
            colors = [str(x) for x in np.asarray(atomcolor).tolist()]
        assert len(colors) == self.natoms  # noqa: S101 - internal invariant
        if distance is None:
            # Python `sorted` on str orders by code point, like `np.sort` on
            # a numpy str array, so the labels match the per-atom version.
            # Convert small slices of the compact int32 CSR to Python lists
            # per block so we keep CPython list indexing speed in O(block) RAM.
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
                        + "".join(sorted(colors[j] for j in nbr_list[s0:s1]))
                    )
            return out
        quantized = np.round(
            np.asarray(distance, dtype="float64"), distance_digits
        )
        assert len(quantized) == self.nbonds, (  # noqa: S101 - internal invariant
            f"The `distance` should have {self.nbonds} values, "
            f"but {len(quantized)} got."
        )
        incident: list[list[tuple[int, str]]] = [[] for _ in range(self.natoms)]
        for (i, j), d in zip(self.P.tolist(), quantized.tolist(), strict=True):
            text = f"{d:08.{distance_digits}f}"
            incident[i].append((j, text))
            incident[j].append((i, text))
        return [
            _hash_text(
                "\x00".join(
                    [
                        label,
                        # Sorted multisets only: any atom/bond ordering
                        # must leave the label unchanged.
                        "|".join(sorted(colors[j] for j, _ in items)),
                        "|".join(sorted(text for _, text in items)),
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
        """Iterate the weisfeiler lehman step and return the final labels.

        This is a pure function of the graph: it never touches the cached
        topology-only :attr:`hashes`, so a distance-aware run cannot change
        :attr:`hash`.
        """
        if atomcolor is None:
            # Build initial "Z-CN-" strings directly without populating and
            # pinning the UCS-4 `__COLOR` NumPy cache.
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
        """Per-atom Weisfeiler-Lehman hashes (depth 3), computed once.

        This is a derived, read-only value. It is not a model field, so it is
        never serialized, never accepted from input data, and never written
        back into the (frozen) model.
        """
        return self._weisfeiler_lehman_labels(hash_depth=3)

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
        """Return the canonical key for the system.

        ``"bliss"`` (igraph) and ``"nauty"`` (optional ``pynauty``) are exact
        canonical labellings of the graph coloured by atomic number and
        coordination number; their keys differ from each other but each one
        is equal exactly for isomorphic coloured graphs.  ``"bliss_sparse"``
        is an exact BLISS canonical key hashed from the sorted canonical
        edge list in O(E log E) instead of the O(N^2) upper-triangle bitmap;
        it uses a ``b"GraphAtoms-v2"`` digest domain and is not
        interchangeable with ``"bliss"``.
        ``"weisfeiler_lehman"`` is a fast hash that can collide.
        """
        if method == "weisfeiler_lehman":
            return hash_string(",".join(sorted(self.hashes)))
        elif method == "bliss":
            return self._bliss_key
        elif method == "bliss_sparse":
            return self._bliss_sparse_key
        elif method == "nauty":
            return self._nauty_key
        else:
            raise ValueError(
                f"Unknown method for `get_canonical_key`: {method}"
            )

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
    def to_rdmol(self, **kw) -> "RDMol":
        from graphatoms.utils.rdutils import get_rdmol

        return get_rdmol(
            numbers=self.numbers,
            source=self.source,
            target=self.target,
            # order=self.order if self.order is not None else None,
            infer_order=False,
            charge=0,
            **kw,
        )

    @classmethod
    def from_rdmol(cls, rdmol: "RDMol", **kw) -> Self:
        raise NotImplementedError

    ###################################################
    # from/to igraph
    def to_igraph(self, **kw) -> "IGraph":
        from igraph import Graph as IGraph

        g = IGraph(n=self.natoms, edges=_iter_edges(self.P), directed=False)
        g.vs["numbers"] = np.asarray(self.numbers)
        g.es["source"] = np.asarray(self.source)
        g.es["target"] = np.asarray(self.target)
        return g

    @classmethod
    def from_igraph(cls, graph: "IGraph", **kw) -> Self:
        raise NotImplementedError

    ###################################################
    # from/to igraph
    def to_pygdata(self, **kw) -> "RDMol":
        raise NotImplementedError

    @classmethod
    def from_pygdata(cls, rdmol: "RDMol") -> Self:
        raise NotImplementedError


def _chordless_cycle_tuples(
    igraph: "IGraph",
    max_ncore: Literal[3, 4, 5, 6] = 3,
    batch: ArrayLike | list[int | bool] | int | None = None,
    batch_nbr_order: int = 3,
) -> list[tuple[int, ...]]:
    """Enumerate chordless cycles (C3..C6) as sorted vertex-id tuples.

    The search runs directly on the induced neighbourhood adjacency, using
    canonical cycle orientation (the minimum vertex is first and the second
    is smaller than the last) so every chordless cycle is found exactly once
    without LAD or full-graph isolated-vertex scans.
    """
    n = igraph.vcount()
    _batch = np.arange(n)
    if batch is None:
        batch_arr = _batch
    else:
        b_arr = np.asarray(batch)
        if b_arr.dtype in (bool, np.bool_):
            if b_arr.shape != (n,):
                raise ValueError(
                    f"Boolean `batch` must have length {n}, got {b_arr.shape}."
                )
            batch_arr = _batch[b_arr]
        elif np.isscalar(batch):
            batch_arr = np.asarray(b_arr, dtype=int).reshape(-1)
        else:
            batch_arr = np.asarray(batch, dtype=int).reshape(-1)
    if not np.all(np.isin(batch_arr, _batch)):
        raise ValueError("`batch` contains invalid atom indices.")
    if max_ncore not in (3, 4, 5, 6):
        raise ValueError(
            f"Invalid max_ncore value: {max_ncore}."
            " Only 3, 4, 5 and 6 are supported here."
        )
    if batch_arr.size == 0:
        raise TypeError("reduce() of empty iterable with no initial value")

    if int(batch_nbr_order) == 0:
        nbr = np.unique(batch_arr)
    else:
        nbr_list = igraph.neighborhood(
            batch_arr, order=batch_nbr_order, mindist=0
        )
        nbr = np.unique(
            np.concatenate([np.asarray(i, dtype=int) for i in nbr_list])
        )
    k_sub = len(nbr)
    if k_sub == 0:
        raise ValueError("Neighbourhood of `batch` is empty.")

    # Build local adjacency sets on the induced subgraph of `nbr`.
    sub = igraph.subgraph(nbr.tolist())
    adj: list[set[int]] = [set(a) for a in sub.get_adjlist()]
    # Map local vertices back to global ids for deterministic numbering.
    nbr_tolist = nbr.tolist()
    cycles: list[tuple[int, ...]] = []

    # C3: triangles u < v < w with edges among all three.
    for u in range(k_sub):
        nu = adj[u]
        if len(nu) < 2:
            continue
        for v in nu:
            if v <= u:
                continue
            common = nu & adj[v]
            for w in common:
                if w > v:
                    cycles.append((nbr_tolist[u], nbr_tolist[v], nbr_tolist[w]))

    if max_ncore >= 4:
        # C4, C5, C6: DFS restricted to vertices > u, with O(1) chord checks
        # against the visited prefix and closing edge back to u.

        def _search(
            path: list[int],
            path_set: set[int],
            start_v: int,
            length: int,
            u: int,
        ) -> None:
            cur = path[-1]
            depth = len(path)
            if depth == length:
                return
            for nxt in adj[cur]:
                if nxt <= u or nxt in path_set:
                    continue
                if depth == length - 1:
                    if nxt not in adj[u]:
                        continue
                    # chord from nxt to non-consecutive earlier
                    if any(prev in adj[nxt] for prev in path[1:-1]):
                        continue
                    # one orientation only: first vertex after u < last
                    if start_v > nxt:
                        continue
                    cyc = tuple(
                        sorted(
                            [nbr_tolist[p] for p in path] + [nbr_tolist[nxt]]
                        )
                    )
                    cycles.append(cyc)
                    continue
                # early chord check: nxt must not connect to any earlier
                # path vertex except cur (and not u unless this is the last
                # vertex; edge to u is only allowed at depth == length - 1).
                if nxt in adj[u]:
                    continue
                if any(prev in adj[nxt] for prev in path[:-1]):
                    continue
                path.append(nxt)
                path_set.add(nxt)
                _search(path, path_set, start_v, length, u)
                path.pop()
                path_set.remove(nxt)

        for length in range(4, max_ncore + 1):
            for u in range(k_sub):
                nu = adj[u]
                if len(nu) < 2:
                    continue
                for v in nu:
                    if v <= u:
                        continue
                    _search([u, v], {u, v}, v, length, u)
    cycles.sort()
    return cycles


def chordless_cycles(
    igraph: "IGraph",
    max_ncore: Literal[3, 4, 5, 6] = 3,
    batch: ArrayLike | list[int | bool] | int | None = None,
    batch_nbr_order: int = 3,
) -> np.ndarray:
    """Got chordless cycles mask array for specific core numbers.

    Args:
        igraph (igraph.Graph): The graph to calculate.
        max_ncore (Literal[3, 4, 5, 6], optional): The maximum
            number of core atoms in a site. Defaults to 3.
        batch (np.ndarray | list[int | bool] | None, optional):
            the batch atoms of calculation. Default to None.
        batch_nbr_order (int, optional): The order of neighborhood.
            Defaults to 3.

    Returns:
        np.ndarray: (n_site, n_atoms) boolean matrix
    """
    n = igraph.vcount()
    cycles = _chordless_cycle_tuples(
        igraph,
        max_ncore=max_ncore,
        batch=batch,
        batch_nbr_order=batch_nbr_order,
    )
    if not cycles:
        return np.zeros((0, n), dtype=bool)
    result = np.zeros((len(cycles), n), dtype=bool)
    for idx, cyc in enumerate(cycles):
        result[idx, list(cyc)] = True
    return result


def _subgraph_edges(
    igraph: "IGraph",
    active: np.ndarray | list[int] | list[bool] | None = None,
) -> "IGraph":
    """Return the edge subgraph only active bonds included."""
    active, n = np.asarray(active), igraph.vcount()
    if active.dtype in (bool, np.bool_):
        active = np.arange(n)[active]
    active = np.asarray(active, dtype=int)
    if not np.all(np.isin(active, np.arange(n))):
        raise ValueError("`active` contains invalid atom indices.")
    active_bonds = igraph.es.select(_within=active)
    return igraph.subgraph_edges(active_bonds, delete_vertices=False)


def subgraph_isomorphisms_between(
    pattern: BondGraph,
    target: BondGraph,
    *,
    backend: Backend = "igraph",
    algorithm: Algorithm | None = "lad",
    induced: bool = True,
    only_number_color: bool = False,
) -> np.ndarray:
    """Return ``(n_match, n_pattern)`` target indices of every embedding.

    Vertex colours combine the atomic number and the coordination number
    (see :func:`graphatoms.system.subiso.node_colors`); with
    ``only_number_color`` they are the atomic number alone.
    """
    if backend != "igraph" and algorithm == "lad":
        algorithm = "vf2"  # LAD is igraph-only; keep the default usable
    kw = {}
    if backend == "igraph":
        kw = {
            "target_graph": target.get_igraph(),
            "pattern_graph": pattern.get_igraph(),
        }
    return subgraph_isomorphisms(
        target.P,
        target.numbers if only_number_color else target.node_colors,
        pattern.P,
        pattern.numbers if only_number_color else pattern.node_colors,
        backend=backend,
        algorithm=algorithm,
        induced=induced,
        **kw,
    )


def match(
    pattern: BondGraph,
    pattern4match: BondGraph,  # big graph
    algorithm: Algorithm = "lad",
    return_match_target: bool | Literal["sparse"] = False,
    only_number_color: bool = False,
    only_count: bool = False,
    *,
    backend: Backend = "igraph",
    induced: bool = True,
    unique_sites: bool = False,
) -> int | np.ndarray | sp.csr_array | None:
    """Match two pattern by subisomorphisms algorithm.

    Args:
        pattern (AtomsPattern): the target pattern(small).
        pattern4match (AtomsPattern): the pattern(big) for matching.
        algorithm (Literal["lad", "vf2"], optional): the igraph algorithm;
            Other backends always use VF2.  See the README benchmark for
            timings. Defaults to "lad".
        return_match_target: ``False`` (default) returns compact
            ``(N_match, N_pattern)`` rows (zero ``-1`` padding).
            ``"sparse"`` returns a ``scipy.sparse.csr_array`` of shape
            ``(N_match, N_target)`` storing ``pattern_idx + 1`` with zero
            ``-1`` entries.  ``True`` returns the legacy dense
            ``(N_match, N_target)`` ``-1``-padded layout (deprecated because
            of O(N_match * N_target) memory).
        only_number_color (bool, optional): wether only color
            by numbers. Defaults to False.
        only_count (bool, optional): wether only return matching number.
            Defaults to False.
        backend: ``"igraph"``, ``"rustworkx"``, ``"networkx"`` or
            ``"rdkit"``.  All return the same matches.
        induced: Require induced subgraphs (default).  ``False`` also
            accepts embeddings with extra target bonds among the matched
            atoms (monomorphisms).
        unique_sites: If True, keep one lexicographically first
            representative row per unordered target-atom set.

    Returns:
        int | None | np.ndarray | sp.csr_array:
            If only_count is True, the result is the integer.
            Otherwise, the result is None when no matching found.
                If matched, a (N_match, N_pattern) shape numpy.ndarray will
                be outputed by default, a sparse CSR array when
                ``return_match_target="sparse"``, or (N_match, N_target) when
                ``return_match_target=True``.
    """
    cls: type = BondGraph
    msg = "The `{:s}` must be a `BondGraph` instance."
    if not isinstance(pattern, cls):
        raise TypeError(msg.format("pattern"))
    if not isinstance(pattern4match, cls):
        raise TypeError(msg.format("pattern4match"))
    if pattern.natoms > pattern4match.natoms:
        raise ValueError(
            f"Pattern(N={pattern.natoms}) is too big !!! "
            f"Target(N={pattern4match.natoms})."
        )
    if return_match_target not in (False, True, "sparse"):
        raise ValueError(
            "return_match_target must be False, True, or 'sparse'; "
            f"got {return_match_target!r}."
        )

    rows = subgraph_isomorphisms_between(
        pattern,
        pattern4match,
        backend=backend,
        algorithm=algorithm,
        induced=induced,
        only_number_color=only_number_color,
    )
    if len(rows) == 0:
        return None
    if only_count:
        # Count on the compact layout: every row is one pattern embedding.
        return count_match_sites(rows)
    if unique_sites:
        rows = deduplicate_match_sites(rows)
    if return_match_target is False:
        return rows
    if return_match_target == "sparse":
        return match_rows_to_sparse(rows, pattern4match.natoms)
    warnings.warn(
        "return_match_target=True returns a dense (N_match, N_system) array "
        "that uses O(N_match * N_system) memory and is incompatible with "
        "matchmode2nmatch; pass return_match_target=False for compact rows "
        "or return_match_target='sparse' for a zero-padding CSR view.",
        DeprecationWarning,
        stacklevel=2,
    )
    n_pattern = rows.shape[1]
    result = -np.ones(shape=(len(rows), pattern4match.natoms), dtype=int)
    result[np.arange(len(rows))[:, None], rows] = np.arange(
        n_pattern, dtype=int
    )
    return result


def _is_dense_target_layout(matchmode: np.ndarray) -> bool:
    """Whether ``matchmode`` looks like the dense ``(M, N_target)`` layout."""
    if matchmode.ndim != 2 or matchmode.size == 0 or matchmode.shape[1] == 0:
        return False
    if not np.any(matchmode < 0):
        return False
    k = int(np.sum(matchmode[0] >= 0))
    if k == 0 or k >= matchmode.shape[1]:
        return False
    expected = np.arange(k)
    for row in matchmode:
        valid = row[row >= 0]
        if valid.size != k or not np.array_equal(np.sort(valid), expected):
            return False
    return True


def deduplicate_match_sites(rows: np.ndarray) -> np.ndarray:
    """Keep the first representative row for each unordered target-atom set.

    Eliminates symmetry-equivalent permutations of the same physical site
    (e.g. reducing 60,000 rows to 5,000 sites on a 30k-atom fcc(111) slab
    with a 6-fold symmetric pattern) while preserving original row order.

    Args:
        rows: Compact ``(N_match, n_pattern)`` integer array of target indices.

    Returns:
        Compact ``(N_unique_sites, n_pattern)`` integer array.
    """
    arr = np.asarray(rows)
    if arr.ndim != 2:
        raise ValueError("rows must be 2D.")
    if arr.size == 0:
        return arr.copy()
    if np.any(arr < 0):
        raise ValueError(
            "rows must be a compact (N_match, n_pattern) index array."
        )
    canonical = np.sort(arr, axis=1)
    _, first = np.unique(canonical, axis=0, return_index=True)
    return arr[np.sort(first)]


def match_rows_to_sparse(rows: np.ndarray, n_target: int) -> sp.csr_array:
    """Convert compact ``(N_match, n_pattern)`` rows to a sparse target CSR.

    Entry ``(m, t)`` equals ``pattern_idx + 1`` when match ``m`` maps pattern
    atom ``pattern_idx`` to target atom ``t``, and is implicitly zero (absent)
    otherwise — storing zero ``-1`` padding entries and using O(N_match *
    n_pattern) memory even for 50k+ atom targets.

    Args:
        rows: Compact ``(N_match, n_pattern)`` non-negative target indices.
        n_target: Total number of atoms in the target system.

    Returns:
        ``scipy.sparse.csr_array`` of shape ``(N_match, n_target)`` with
        ``int32`` values equal to ``pattern_idx + 1``.
    """
    arr = np.asarray(rows, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError("rows must be 2D.")
    n_tgt = int(n_target)
    if n_tgt < 0:
        raise ValueError(f"n_target must be non-negative; got {n_target}.")
    n_match, n_pat = arr.shape
    if arr.size == 0:
        return sp.csr_array((n_match, n_tgt), dtype=np.int32)
    if int(arr.min()) < 0 or int(arr.max()) >= n_tgt:
        raise ValueError(f"rows contain target indices outside [0, {n_tgt}).")
    indptr = np.arange(0, (n_match + 1) * n_pat, n_pat, dtype=np.int64)
    # Sort each row's column indices so the resulting CSR is canonical.
    order = np.argsort(arr, axis=1)
    cols = np.take_along_axis(arr, order, axis=1).ravel()
    data = (order.astype(np.int32) + 1).ravel()
    csr = sp.csr_array((data, cols, indptr), shape=(n_match, n_tgt))
    csr.has_canonical_format = True
    return csr


def count_match_sites(
    rows: np.ndarray,
    active_cols: Sequence[int] | np.ndarray | None = None,
) -> int:
    """Return the number of distinct target-atom sets in compact matches.

    Each row of ``rows`` is a ``(n_pattern,)`` target-index tuple from a
    compact ``(N_match, n_pattern)`` layout (as returned by ``match`` /
    ``get_match_mode`` with the default ``return_match_target=False``).
    Two embeddings that cover the same unordered set of target atoms are
    counted once.

    Args:
        rows: ``(N_match, n_pattern)`` integer array of target indices.
        active_cols: Optional column indices (or boolean mask) of the pattern
            atoms that define the site (e.g. reaction core columns).  When
            ``None`` (default), all columns of ``rows`` are used.

    Returns:
        Number of distinct unordered target-atom sets.

    Raises:
        ValueError: If ``rows`` is not 2D or contains negative indices.
    """
    arr = np.asarray(rows)
    if arr.ndim != 2:
        raise ValueError("rows must be 2D.")
    if arr.size == 0:
        return 0
    if np.any(arr < 0):
        raise ValueError(
            "rows must be a compact (N_match, n_pattern) index array."
        )
    if active_cols is not None:
        arr = arr[:, active_cols]
        if arr.size == 0:
            return 0
    canonical = np.sort(arr, axis=1)
    return len(np.unique(canonical, axis=0))


count_distinct_sites = count_match_sites


def matchmode2nmatch(matchmode: np.ndarray) -> int:
    """Return the number of matching for matchmode.

    Kept for backward compatibility on compact ``(N_match, N_pattern)``
    arrays; raises ``ValueError`` for the legacy dense target layout where
    every row would otherwise collapse to 1.  For exact counting of distinct
    target-atom sets use :func:`count_match_sites`.

    original code:
        u = np.sort(matchmode, axis=1)
        return max([len(np.unique(row)) for row in u.T])

    """
    if matchmode.ndim != 2:
        raise ValueError("matchmode must be 2D.")
    if _is_dense_target_layout(matchmode):
        raise ValueError(
            "matchmode appears to use the dense (N_match, N_system) target "
            "layout, where distinct patterns collapse to count 1. Pass "
            "return_match_target=False for compact rows or use "
            "count_match_sites()."
        )
    if matchmode.size == 0:
        return 0
    s = np.sort(matchmode, axis=1)
    s = np.sort(s, axis=0)
    eq = s[1:] == s[:-1]
    if np.issubdtype(s.dtype, np.floating):
        eq |= np.isnan(s[1:]) & np.isnan(s[:-1])
    return int((1 + (~eq).sum(axis=0)).max())
