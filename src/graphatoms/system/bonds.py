import hashlib
from functools import cached_property, partial
from typing import Annotated, Literal, Self, override

import numpy as np
import pydantic
from igraph import Graph as IGraph
from numpy.typing import ArrayLike
from pandas import DataFrame
from rdkit.Chem import Mol as RDMol  # type: ignore
from scipy import sparse as sp

from graphatoms.base import NDArray, OurFrozenModel, numpy_validator
from graphatoms.system.atoms import Matter
from graphatoms.system.subiso import (
    Algorithm,
    Backend,
    subgraph_isomorphisms,
)
from graphatoms.system.subiso import node_colors as _node_colors
from graphatoms.utils.bytestool import hash_string
from graphatoms.utils.rdutils import get_rdmol

__all__ = ["BondGraph"]


def _hash_text(value: str) -> str:
    """Same digest as :func:`graphatoms.utils.bytestool.hash_string`.

    Used in the per-atom Weisfeiler-Lehman loop, where the
    ``pydantic.validate_call`` wrapper of ``hash_string`` dominates the cost.
    """
    return hashlib.blake2b(
        value.encode("utf-8"),
        digest_size=16,
        person=b"GraphAtoms",
    ).hexdigest()


def _canonicalize_pair(pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a bond pair array to canonical upper-triangular form.

    Any input shape (upper-triangular, lower-triangular, symmetric
    bidirectional (i, j)/(j, i), or mixed) is reduced to exactly one row
    per bond, with the convention ``(min(i, j), max(i, j))``.  Rows are
    then sorted ascending so the output is deterministic.

    The SysGraph contract is that ``pair`` stores one row per unique bond.
    Consumers that need a symmetric adjacency view build it locally (e.g.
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
    # Canonicalize each edge direction to (min, max).
    pair = np.sort(pair, axis=1)
    # Drop symmetric (i, j)/(j, i) and accidental duplicate rows, remembering
    # which input rows are equivalent afterwards.
    uniq, inverse = np.unique(pair, axis=0, return_inverse=True)
    # Ascending (i, j) order for deterministic serialization.
    order = np.lexsort((uniq[:, 1], uniq[:, 0]))
    rank = np.empty(order.size, dtype=int)
    rank[order] = np.arange(order.size)
    slots = rank[np.asarray(inverse).reshape(-1)]
    # First input row of every output slot keeps the job of supplying the
    # per-bond values, so duplicated input rows do not raise.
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
        do arithmetic on it (e.g. colour codes) without silent wraparound.
        """
        if self.coordination is not None:
            return self.coordination.astype(np.int64)
        else:
            return self.CN_MATRIX

    ###################################################
    # Some functions by `igraph`
    @cached_property
    def __IGRAPH(self) -> IGraph:
        edges = np.column_stack([self.source, self.target])
        g = IGraph(n=self.natoms, edges=edges, directed=True)
        # use directed graph for compatibility of full neighbor list
        assert not g.has_multiple(), "This graph has multiple edges."  # noqa: S101 - internal invariant
        return g.as_undirected()  # make sure it is undirected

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

    def get_igraph(self) -> IGraph:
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
        g1, g2 = self.__IGRAPH, other.get_igraph()
        break_bonds = [e.tuple for e in g1.difference(g2).es]
        make_bonds = [e.tuple for e in g2.difference(g1).es]
        return break_bonds, make_bonds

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
        algorithm: Literal["lad", "vf2"] = "lad",
        return_match_target: bool = True,
        only_number_color: bool = False,
        only_count: bool = False,
        *,
        backend: Backend = "igraph",
        induced: bool = True,
    ) -> int | np.ndarray | None:
        """Match two pattern by subisomorphisms algorithm.

        Args:
            pattern (AtomsPattern): the target pattern(small).
            algorithm (Literal["lad", "vf2"], optional): the igraph
                algorithm; other backends always use VF2.  Defaults to
                "lad".
            backend: Graph library for the search (see :func:`match`).
            induced: Require induced subgraphs. Defaults to True.
            return_match_target (bool, optional): wether return matched
                indexes for target pattern. Defaults to True.
            only_number_color (bool, optional): wether only color
                by numbers. Defaults to False.
            only_count (bool, optional): wether only return matching number.
                Defaults to False.

        Returns:
            int | None | np.ndarray:
                If only_count is True, the result is the integer.
                Otherwise, the result is None when no matching found.
                    If matched, a (N_match, N_pattern)
                    shape numpy.ndarray will be outputed.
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
        )

    ###################################################
    # Some functions by `scipy.sparse`
    @cached_property
    def CN_MATRIX(self) -> np.ndarray:
        m = self.MATRIX.astype(bool)
        m = sp.csr_array((m + m.T).astype(int))
        return np.asarray(m.sum(axis=1)).astype(np.int64)

    @cached_property
    def MATRIX(self) -> sp.csr_array:
        order = np.ones(self.nbonds, bool)
        # if ........:
        #     # scipy.sparse does not support dtype float16(self.order.dtype)
        #     # so we use single float numbers(float32) in the return statement
        #     order = np.asarray(self.order, dtype="f4")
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
    def __NEIGHBOR_CSR(self) -> tuple[list[int], list[int]]:
        """``(indptr, indices)`` of the symmetric adjacency as Python lists.

        Row ``i`` (``indices[indptr[i]:indptr[i + 1]]``) is the sorted, unique
        set of first neighbours of atom ``i``, i.e. ``_get_neighbors_numpy``.
        """
        m = sp.csr_array(self.MATRIX.astype(bool))
        sym = sp.csr_array(m + m.T)
        sym.sum_duplicates()
        sym.sort_indices()
        return sym.indptr.tolist(), sym.indices.tolist()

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
    ) -> np.ndarray:
        """Get the first neighbors of index `i`."""
        if isinstance(i, np.ndarray):
            i = i.astype(int).tolist()
        nbrs = self._get_neighbor_igraph(i, hop=1)  # type: ignore
        if exclude_i:
            nbrs = np.setdiff1d(nbrs, np.array(i))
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
        atomcolor: list[str | int] | np.ndarray | None = None,
        distance: np.ndarray | None = None,
        distance_digits: int = 2,
    ) -> np.ndarray | list[str]:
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
            atomcolor = self.numbers
        igcolor = np.asarray(atomcolor, dtype=str)
        assert len(igcolor) == self.natoms  # noqa: S101 - internal invariant
        if distance is None:
            # Python `sorted` on str orders by code point, like `np.sort` on
            # a numpy str array, so the labels match the per-atom version.
            colors: list[str] = igcolor.tolist()
            indptr, indices = self.__NEIGHBOR_CSR
            return np.asarray(
                [
                    _hash_text(
                        label
                        + "".join(
                            sorted(
                                [
                                    colors[j]
                                    for j in indices[indptr[i] : indptr[i + 1]]
                                ]
                            )
                        )
                    )
                    for i, label in enumerate(colors)
                ]
            )
        quantized = np.round(
            np.asarray(distance, dtype="float64"), distance_digits
        )
        assert len(quantized) == self.nbonds, (  # noqa: S101 - internal invariant
            f"The `distance` should have {self.nbonds} values, "
            f"but {len(quantized)} got."
        )
        incident: list[list[tuple[int, str]]] = [[] for _ in range(self.natoms)]
        for (i, j), d in zip(self.P, quantized, strict=True):
            text = f"{d:08.{distance_digits}f}"
            incident[int(i)].append((int(j), text))
            incident[int(j)].append((int(i), text))
        return np.asarray(
            [
                _hash_text(
                    "\x00".join(
                        [
                            label,
                            # Sorted multisets only: any atom/bond ordering
                            # must leave the label unchanged.
                            "|".join(sorted(igcolor[j] for j, _ in items)),
                            "|".join(sorted(text for _, text in items)),
                        ]
                    ),
                )
                for i, (label, items) in enumerate(
                    zip(igcolor, incident, strict=True)
                )
            ]
        )

    def _weisfeiler_lehman_labels(
        self,
        atomcolor: list[str | int] | np.ndarray | None = None,
        hash_depth: int = 3,
        distance: np.ndarray | None = None,
        distance_digits: int = 2,
    ) -> np.ndarray:
        """Iterate the weisfeiler lehman step and return the final labels.

        This is a pure function of the graph: it never touches the cached
        topology-only :attr:`hashes`, so a distance-aware run cannot change
        :attr:`hash`.
        """
        labels: np.ndarray = (
            np.asarray(self.__COLOR)
            if atomcolor is None
            else np.asarray(atomcolor, dtype=str)
        )
        for _ in range(hash_depth):
            labels = np.asarray(
                self._weisfeiler_lehman_step(
                    atomcolor=labels,
                    distance=distance,
                    distance_digits=distance_digits,
                )
            )
        return labels

    @cached_property
    def hashes(self) -> list[str]:
        """Per-atom Weisfeiler-Lehman hashes (depth 3), computed once.

        This is a derived, read-only value. It is not a model field, so it is
        never serialized, never accepted from input data, and never written
        back into the (frozen) model.
        """
        return [str(i) for i in self._weisfeiler_lehman_labels(hash_depth=3)]

    @pydantic.validate_call
    def get_weisfeiler_lehman_hashes(
        self,
        hash_depth: pydantic.PositiveInt = 3,
    ) -> list[str]:
        """Return hash value for each atom."""
        if hash_depth == 3:
            return list(self.hashes)
        return [
            str(i)
            for i in self._weisfeiler_lehman_labels(hash_depth=hash_depth)
        ]

    def get_canonical_key(
        self,
        method: Literal["bliss", "nauty", "weisfeiler_lehman"] | str = "bliss",
    ) -> str:
        """Return the canonical key for the system.

        ``"bliss"`` (igraph) and ``"nauty"`` (optional ``pynauty``) are exact
        canonical labellings of the graph coloured by atomic number and
        coordination number; their keys differ from each other but each one
        is equal exactly for isomorphic coloured graphs.
        ``"weisfeiler_lehman"`` is a fast hash that can collide.
        """
        if method == "weisfeiler_lehman":
            return hash_string(",".join(sorted(self.hashes)))
        elif method == "bliss":
            return self._bliss_key
        elif method == "nauty":
            return self._nauty_key
        else:
            raise ValueError(
                f"Unknown method for `get_canonical_key`: {method}"
            )

    @cached_property
    def _bliss_key(self) -> str:
        colors = self.get_igcolor(return_str=False)
        return canonical_key(self.__IGRAPH.copy(), colors)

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
    def to_rdmol(self, **kw) -> RDMol:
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
    def from_rdmol(cls, rdmol: RDMol, **kw) -> Self:
        raise NotImplementedError

    ###################################################
    # from/to igraph
    def to_igraph(self, **kw) -> IGraph:
        df_atoms = DataFrame({"numbers": self.numbers})
        df_bonds = DataFrame({"source": self.source})
        df_bonds["target"] = self.target
        # if self.order is not None:
        #     df_bonds["order"] = self.order
        # if self.distance is not None:
        #     df_bonds["distance"] = self.distance
        return IGraph.DataFrame(df_bonds, False, df_atoms, True)

    @classmethod
    def from_igraph(cls, graph: IGraph, **kw) -> Self:
        raise NotImplementedError

    ###################################################
    # from/to igraph
    # def to_networkx(self, **kw) -> RDMol:
    #     return ...
    # @classmethod
    # def from_networkx(cls, rdmol: RDMol) -> Self:
    #     raise NotImplementedError
    # ###################################################
    # # from/to igraph
    # def to_rustworkx(self, **kw) -> RDMol:
    #     return ...
    # @classmethod
    # def from_rustworkx(cls, rdmol: RDMol) -> Self:
    #     raise NotImplementedError
    ###################################################
    # from/to igraph
    def to_pygdata(self, **kw) -> RDMol:
        raise NotImplementedError

    @classmethod
    def from_pygdata(cls, rdmol: RDMol) -> Self:
        raise NotImplementedError


def chordless_cycles(
    igraph: IGraph,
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
    _batch = np.arange(igraph.vcount())
    if batch is not None:
        batch = np.asarray(batch)
        if batch.dtype in (bool, np.bool_):
            batch = _batch[batch]
    elif np.isscalar(batch):
        batch = [batch]  # type: ignore
    else:
        batch = _batch
    batch = np.asarray(batch, dtype=int)
    if not np.all(np.isin(batch, _batch)):
        raise ValueError("`batch` contains invalid atom indices.")
    if max_ncore not in (3, 4, 5, 6):
        raise ValueError(
            f"Invalid max_ncore value: {max_ncore}."
            " Only 3, 4, 5 and 6 are supported here."
        )
    nbr = igraph.neighborhood(batch, order=batch_nbr_order, mindist=0)
    if len(nbr) == 0:
        # Same error as the former `reduce(np.append, nbr)` on no batch atoms.
        raise TypeError("reduce() of empty iterable with no initial value")
    nbr = np.unique(np.concatenate([np.asarray(i, dtype=int) for i in nbr]))
    g: IGraph = _subgraph_edges(igraph, nbr)
    if not g.is_simple():
        g = g.simplify()
    subisomor = partial(g.get_subisomorphisms_lad, induced=True)
    nvertex = len(_batch)

    def _mask(x: list[int]) -> np.ndarray:
        # Equivalent to `np.isin(_batch, x)`; `_batch` is arange(nvertex).
        m = np.zeros(nvertex, dtype=bool)
        m[x] = True
        return m

    result: dict[int, np.ndarray] = {}
    for x in subisomor(IGraph(3, [(0, 1), (1, 2), (2, 0)])):
        i = hash(tuple(sorted(x)))
        if i not in result:
            result[i] = _mask(x)
    for n, edges in [
        (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        (5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
        (6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]),
    ]:
        if max_ncore >= n:
            for x in subisomor(IGraph(n, edges)):
                i = hash(tuple(sorted(x)))
                if i not in result:
                    bonds = igraph.es.select(_within=x)
                    if len(bonds) == n:
                        result[i] = _mask(x)
    return np.asarray([i for i in result.values()])


def _subgraph_edges(
    igraph: IGraph,
    active: np.ndarray | list[int] | list[bool] | None = None,
) -> IGraph:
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
    algorithm: Literal["lad", "vf2"] = "lad",
    return_match_target: bool = True,
    only_number_color: bool = False,
    only_count: bool = False,
    *,
    backend: Backend = "igraph",
    induced: bool = True,
) -> int | np.ndarray | None:
    """Match two pattern by subisomorphisms algorithm.

    Args:
        pattern (AtomsPattern): the target pattern(small).
        pattern4match (AtomsPattern): the pattern(big) for matching.
        algorithm (Literal["lad", "vf2"], optional): the igraph algorithm.
            Other backends always use VF2.  See the README benchmark for
            timings. Defaults to "lad".
        return_match_target (bool, optional): wether return matched
            indexes for target pattern. Defaults to True.
        only_number_color (bool, optional): wether only color
            by numbers. Defaults to False.
        only_count (bool, optional): wether only return matching number.
            Defaults to False.
        backend: ``"igraph"``, ``"rustworkx"``, ``"networkx"`` or
            ``"rdkit"``.  All return the same matches.
        induced: Require induced subgraphs (default).  ``False`` also
            accepts embeddings with extra target bonds among the matched
            atoms (monomorphisms).

    Returns:
        int | None | np.ndarray:
            If only_count is True, the result is the integer.
            Otherwise, the result is None when no matching found.
                If matched, a (N_match, N_pattern)
                shape numpy.ndarray will be outputed.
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
        # Count on this layout: the target layout below stores pattern
        # indices, which `matchmode2nmatch` cannot count.
        return matchmode2nmatch(rows)
    if not return_match_target:
        return rows
    n_pattern = rows.shape[1]
    result = -np.ones(shape=(len(rows), pattern4match.natoms), dtype=int)
    result[
        np.column_stack([np.arange(len(rows))] * n_pattern),
        rows,
    ] = np.arange(n_pattern, dtype=int)
    return result


def matchmode2nmatch(matchmode: np.ndarray) -> int:
    """Return the number of matching for matchmode.

    original code:
        u = np.sort(matchmode, axis=1)
        return max([len(np.unique(row)) for row in u.T])

    """
    if matchmode.ndim != 2:
        raise ValueError("matchmode must be 2D.")
    if matchmode.size == 0:
        return 0
    s = np.sort(matchmode, axis=1)
    s = np.sort(s, axis=0)
    eq = s[1:] == s[:-1]
    if np.issubdtype(s.dtype, np.floating):
        eq |= np.isnan(s[1:]) & np.isnan(s[:-1])
    return int((1 + (~eq).sum(axis=0)).max())


def canonical_key(g: IGraph, colors: list[int] | np.ndarray) -> str:
    """BLISS canonical key of a vertex-coloured graph."""
    perm = np.asarray(g.canonical_permutation(color=colors))
    gc = g.permute_vertices(perm.tolist())
    edges = np.asarray(gc.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    return _hash_canonical_form(edges, gc.vcount(), np.asarray(colors)[perm])


def canonical_key_nauty(
    n: int, pair: np.ndarray, colors: list[int] | np.ndarray
) -> str:
    """Nauty canonical key of a vertex-coloured graph (needs ``pynauty``).

    The vertex colouring is passed to nauty as an ordered partition sorted by
    colour value, so equal colourings give equal keys.  The digest uses the
    same encoding as :func:`canonical_key` but a different labelling, so the
    two keys are not interchangeable.
    """
    try:
        import pynauty
    except ImportError as e:
        raise ImportError(
            "method='nauty' needs `pip install graphatoms[nauty]`."
        ) from e
    c = np.asarray(colors, dtype=np.int64)
    p = np.asarray(pair, dtype=np.int64).reshape(-1, 2)
    if n == 0:
        return _hash_canonical_form(p, 0, c)
    adjacency: dict[int, list[int]] = {i: [] for i in range(n)}
    for i, j in p.tolist():
        adjacency[i].append(j)
    uniq, inv = np.unique(c, return_inverse=True)
    partition = [
        set(np.flatnonzero(inv == k).tolist()) for k in range(len(uniq))
    ]
    graph = pynauty.Graph(
        n, directed=False, adjacency_dict=adjacency, vertex_coloring=partition
    )
    lab = np.asarray(pynauty.canon_label(graph), dtype=np.int64)
    # `lab[k]` is the input vertex placed at canonical position `k`.
    pos = np.empty(n, dtype=np.int64)
    pos[lab] = np.arange(n)
    return _hash_canonical_form(pos[p], n, c[lab])


def _hash_canonical_form(edges: np.ndarray, n: int, colors: np.ndarray) -> str:
    """Hash a canonically labelled graph and its permuted colours."""
    nbits = n * (n - 1) // 2
    nbytes = (nbits + 7) // 8
    # The key hashes the little-endian `np.packbits` image of the upper
    # triangle bitmap followed by the permuted colours. Instead of one dense
    # (n(n-1)/2)-byte bit array, only the set bytes are computed and the
    # packed image is streamed into the hash in fixed-size blocks, so the
    # extra memory is O(E + block) and the digest is byte-for-byte the same.
    if edges.size:
        lo = np.minimum(edges[:, 0], edges[:, 1])
        hi = np.maximum(edges[:, 0], edges[:, 1])
        idx = np.unique(lo * n - lo * (lo + 1) // 2 + (hi - lo - 1))
        pos, start = np.unique(idx >> 3, return_index=True)
        bit = np.left_shift(1, idx & 7).astype(np.uint8)
        val = np.bitwise_or.reduceat(bit, start).astype(np.uint8)
    else:
        pos = np.empty(0, dtype=np.int64)
        val = np.empty(0, dtype=np.uint8)
    h = hashlib.blake2b(digest_size=16, person=b"GraphAtoms")
    block = 1 << 20
    bounds = np.searchsorted(pos, np.arange(0, nbytes + block, block))
    for k, b0 in enumerate(range(0, nbytes, block)):
        buf = np.zeros(min(block, nbytes - b0), dtype=np.uint8)
        sel = slice(bounds[k], bounds[k + 1])
        buf[pos[sel] - b0] = val[sel]
        h.update(buf.tobytes())
    h.update(np.asarray(colors, dtype=int).tobytes())
    return h.hexdigest()
