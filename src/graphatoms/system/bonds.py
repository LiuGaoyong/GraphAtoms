from functools import cached_property, partial, reduce
from typing import Annotated, Literal, Self, override

import numpy as np
import pydantic
from igraph import Graph as IGraph
from numpy.typing import ArrayLike
from pandas import DataFrame
from rdkit.Chem import Mol as RDMol  # type: ignore
from scipy import sparse as sp

from graphatoms.dataclasses import NDArray, OurFrozenModel, numpy_validator
from graphatoms.system.atoms import Matter
from graphatoms.utils.bytestool import hash_string
from graphatoms.utils.rdutils import get_rdmol

__all__ = ["BondGraph"]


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
    coordination: Annotated[NDArray, numpy_validator("uint8")] | None = None
    pair: Annotated[NDArray, numpy_validator("int32", (-1, 2))] | None = None
    hashes: list[str] | None = None

    @pydantic.model_validator(mode="after")
    def __check_atoms_and_bonds(self) -> Self:
        for k in ("coordination", "hashes"):
            v = getattr(self, k, None)
            if v is not None:
                assert len(v) == self.natoms, (
                    f"Invalid shape for `{k}`: Len({k})="
                    f"{len(v)} but natoms={self.natoms}."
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
            assert isinstance(self.pair, np.ndarray), (
                "The `pair` should be a numpy array if nbonds > 0."
            )
            assert self.pair.ndim == 2 and self.pair.shape[1] == 2, (
                "The `pair` should be a 2D array with shape (nbonds, 2)."
                f"But we got {self.pair.shape} instead."
            )
            if np.any(self.pair[:, 0] == self.pair[:, 1]):
                raise ValueError(
                    "The `pair` should not contain self-loop bonds. It "
                    "is typically caused by the structure is periodic "
                    "and contains too less atoms (bulk? surface? etc). "
                )
            for k in BondGraph.__pydantic_fields__.keys():
                if k in Matter.__pydantic_fields__.keys():
                    continue
                elif k in ("coordination", "hashes"):
                    continue
                else:
                    v = getattr(self, k, None)
                    if v is not None:
                        assert v.shape[0] == self.nbonds, (
                            f"Invalid shape for `{k}`: Len({k})="
                            f"{len(v)} but nbonds={self.nbonds}."
                        )
            assert self.__IGRAPH.is_simple(), "The graph should be simple."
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
        if self.coordination is not None:
            return self.coordination
        else:
            return self.CN_MATRIX

    ###################################################
    # Some functions by `igraph`
    @cached_property
    def __IGRAPH(self) -> IGraph:
        edges = np.column_stack([self.source, self.target])
        g = IGraph(n=self.natoms, edges=edges, directed=True)
        # use directed graph for compatibility of full neighbor list
        assert not g.has_multiple(), "This graph has multiple edges."
        return g.as_undirected()  # make sure it is undirected

    @cached_property
    def __COLOR(self) -> np.ndarray:
        z = np.char.mod("%d-", self.numbers)
        cn = np.char.mod("%d-", self.CN)
        return np.char.add(z, cn)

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
    def nsymmetry(self) -> int:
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
    ) -> int | None | np.ndarray:
        """Match two pattern by subisomorphisms algorithm.

        Args:
            pattern (AtomsPattern): the target pattern(small).
            algorithm (Literal["lad", "vf2"], optional): the algorithm of use.
                VF2 is optimal when max(nodes) < 10^3 and attach more attr.
                LAD is optimal when max(nodes) > 10^4 and sparse graph.
                    Defaults to "lad".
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
        assert not self.check_induced_graph(), (
            "Only non-CN instance of BondGraph can call this method."
        )
        assert pattern.check_induced_graph(), (
            "Only has-CN instance can be set as pattern."
        )
        return match(
            pattern=pattern,
            pattern4match=self,
            algorithm=algorithm,
            return_match_target=return_match_target,
            only_number_color=only_number_color,
            only_count=only_count,
        )

    ###################################################
    # Some functions by `scipy.sparse`
    @cached_property
    def CN_MATRIX(self) -> np.ndarray:
        m = self.MATRIX.astype(bool)
        m = sp.csr_array((m + m.T).astype(int))
        return np.asarray(m.sum(axis=1)).astype(int)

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
        labels = self.__get_connected_components[1]
        n: int = self.connected_components_number
        result = [np.unique(np.where(labels == i)) for i in range(n)]
        return sorted(result, reverse=True, key=lambda x: len(x))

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
        assert len(igcolor) == self.natoms
        if distance is None:
            return np.asarray(
                [
                    hash_string(
                        label
                        + "".join(
                            np.sort(igcolor[self._get_neighbors_numpy(i)])
                        ),
                    )
                    for i, label in enumerate(igcolor)
                ]
            )
        quantized = np.round(
            np.asarray(distance, dtype="float64"), distance_digits
        )
        assert len(quantized) == self.nbonds, (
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
                hash_string(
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

        Unlike :meth:`get_weisfeiler_lehman_hashes` this never writes the
        ``hashes`` field, so a distance-aware run cannot poison the cached
        topology-only hashes.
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

    @pydantic.validate_call
    def get_weisfeiler_lehman_hashes(
        self,
        hash_depth: pydantic.PositiveInt = 3,
    ) -> list[str]:
        """Return hash value for each atom."""
        result = [
            str(i)
            for i in self._weisfeiler_lehman_labels(hash_depth=hash_depth)
        ]
        object.__setattr__(self, "hashes", result)
        assert self.hashes is not None
        return self.hashes

    def get_canonical_key(
        self,
        method: Literal["bliss", "weisfeiler_lehman"] | str = "bliss",
    ) -> str:
        """Return the canonical key for the system."""
        if method == "weisfeiler_lehman":
            return hash_string(
                ",".join(
                    sorted(
                        self.hashes
                        if self.hashes is not None
                        else self.get_weisfeiler_lehman_hashes()
                    )
                )
            )
        elif method == "bliss":
            colors = self.get_igcolor(return_str=False)
            return canonical_key(self.__IGRAPH.copy(), colors)
        else:
            raise ValueError(
                f"Unknown method for `get_canonical_key`: {method}"
            )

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
    assert np.all(np.isin(batch, _batch))
    assert max_ncore in (3, 4, 5, 6), (
        f"Invalid max_ncore value: {max_ncore}."
        " Only 3, 4, 5 and 6 are supported here."
    )
    nbr = igraph.neighborhood(batch, order=batch_nbr_order, mindist=0)
    nbr = np.unique(reduce(np.append, nbr))
    g: IGraph = _subgraph_edges(igraph, nbr)
    if not g.is_simple():
        g = g.simplify()
    subisomor = partial(g.get_subisomorphisms_lad, induced=True)
    result: dict[int, np.ndarray] = {}
    for x in subisomor(IGraph(3, [(0, 1), (1, 2), (2, 0)])):
        i = hash(tuple(sorted(x)))
        if i not in result:
            result[i] = np.isin(_batch, x)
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
                        result[i] = np.isin(_batch, x)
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
    assert np.all(np.isin(active, np.arange(n)))
    active_bonds = igraph.es.select(_within=active)
    return igraph.subgraph_edges(active_bonds, delete_vertices=False)


def match(
    pattern: BondGraph,
    pattern4match: BondGraph,  # big graph
    algorithm: Literal["lad", "vf2"] = "lad",
    return_match_target: bool = True,
    only_number_color: bool = False,
    only_count: bool = False,
) -> int | None | np.ndarray:
    """Match two pattern by subisomorphisms algorithm.

    Args:
        pattern (AtomsPattern): the target pattern(small).
        pattern4match (AtomsPattern): the pattern(big) for matching.
        algorithm (Literal["lad", "vf2"], optional): the algorithm of use.
            VF2 is optimal when max(nodes) < 10^3 and attach more attr.
            LAD is optimal when max(nodes) > 10^4 and sparse graph.
                Defaults to "lad".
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
    cls: type = BondGraph
    msg = "The `{:s}` must be a `BondGraph` instance."
    assert isinstance(pattern, cls), msg.format("pattern")
    assert isinstance(pattern4match, cls), msg.format("pattern4match")
    assert algorithm in ["lad", "vf2"], "algorithm must be lad or vf2."

    graph: IGraph = getattr(pattern4match, f"_{cls.__name__}__IGRAPH")
    graph_small: IGraph = getattr(pattern, f"_{cls.__name__}__IGRAPH")
    if only_number_color:
        color, color_small = pattern4match.numbers, pattern.numbers
    else:
        color = getattr(pattern4match, f"_{cls.__name__}__COLOR")
        color_small = getattr(pattern, f"_{cls.__name__}__COLOR")
        color_small = np.vectorize(hash)(color_small)
        color = np.vectorize(hash)(color)
    assert color.shape[0] >= color_small.shape[0], (
        f"Pattern(N={color_small.shape[0]}) is "
        f"too big !!! Target(N={color.shape[0]})."
    )

    if not np.all(np.isin(color_small, color)):
        out = []
    elif algorithm == "lad":
        out = graph.get_subisomorphisms_lad(
            pattern=graph_small,
            domains=[
                np.argwhere(color == color_small[i]).flatten()
                for i in range(len(color_small))
            ],
            induced=True,
            # time_limit=2,
        )
    elif algorithm == "vf2":
        out = graph.get_subisomorphisms_vf2(
            other=graph_small,
            color1=color,
            color2=color_small,
        )
    else:
        raise RuntimeError("Impossible !!!")

    if len(out) == 0:
        return None
    elif return_match_target:
        result = -np.ones(shape=(len(out), len(color)), dtype=int)
        result[
            np.column_stack([np.arange(len(out))] * len(out[0])),
            np.asarray(out, dtype=int),
        ] = np.arange(len(color_small), dtype=int)
    else:
        result: np.ndarray = np.asarray(out, dtype=int)
    return matchmode2nmatch(result) if only_count else result


def matchmode2nmatch(matchmode: np.ndarray) -> int:
    """Return the number of matching for matchmode.

    original code:
        u = np.sort(matchmode, axis=1)
        return max([len(np.unique(row)) for row in u.T])

    """
    assert matchmode.ndim == 2, "matchmode must be 2D."
    if matchmode.size == 0:
        return 0
    s = np.sort(matchmode, axis=1)
    s = np.sort(s, axis=0)
    eq = s[1:] == s[:-1]
    if np.issubdtype(s.dtype, np.floating):
        eq |= np.isnan(s[1:]) & np.isnan(s[:-1])
    return int((1 + (~eq).sum(axis=0)).max())


def canonical_key(g: IGraph, colors: list[int] | np.ndarray) -> str:
    perm = np.asarray(g.canonical_permutation(color=colors))
    gc = g.permute_vertices(perm.tolist())
    n = gc.vcount()
    nbits = n * (n - 1) // 2
    bits = np.zeros(nbits, dtype=np.uint8)
    edges = np.asarray(gc.get_edgelist(), dtype=np.int64)
    if edges.size:
        i = edges[:, 0]
        j = edges[:, 1]
        lo = np.minimum(i, j)
        hi = np.maximum(i, j)
        idx = lo * n - lo * (lo + 1) // 2 + (hi - lo - 1)
        bits[idx] = 1
    packed = np.packbits(bits, bitorder="little").tobytes()
    cnew = np.asarray(colors[perm], dtype=int)
    payload = packed + cnew.tobytes()
    return hash_string(payload)


if __name__ == "__main__":
    g = IGraph(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
    colors = np.asarray(list(range(5)))
    perm = [2, 0, 4, 1, 3]
    g2 = g.permute_vertices(perm)
    colors2 = colors[perm]
    print(canonical_key(g, colors), canonical_key(g2, colors2))
