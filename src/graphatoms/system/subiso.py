"""Backend-agnostic coloured subgraph isomorphism.

Every backend answers the same question: list every injective map from the
pattern vertices into the target vertices that keeps vertex colours and
maps every pattern edge onto a target edge.  With ``induced=True`` a target
edge between two mapped vertices must also exist in the pattern (induced
subgraph isomorphism); with ``induced=False`` extra target edges are allowed
(monomorphism).

The colours are plain integers.  For atomic systems :func:`node_colors`
combines the atomic number and the coordination number, so two atoms share
a colour only when both agree.

Supported backends:

* ``"igraph"`` (default, always installed): LAD or VF2.
* ``"rustworkx"`` (extra ``rustworkx``): VF2 in Rust.
* ``"networkx"`` (extra ``networkx``): pure-Python VF2, for reference.
* ``"rdkit"`` (always installed): RDKit ``GetSubstructMatches``.  Colours
  are stored as isotope labels on dummy atoms, so it works for every
  element, metals included, without sanitization.

All backends return the same rows in the same (lexicographic) order.
"""

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from igraph import Graph as IGraph

_INDUCED_CHUNK = 8192


def _iter_edges(pair: np.ndarray, step: int = 8192):
    """Yield ``(u, v)`` integer pairs in small chunks for igraph."""
    for s in range(0, len(pair), step):
        sl = pair[s : s + step]
        yield from zip(sl[:, 0].tolist(), sl[:, 1].tolist(), strict=True)


__all__ = [
    "Algorithm",
    "Backend",
    "MatchSignature",
    "SubgraphMatcher",
    "available_backends",
    "node_colors",
    "select_subgraph_algorithm",
    "subgraph_isomorphisms",
]

Backend = Literal["igraph", "rustworkx", "networkx", "rdkit"]
Algorithm = Literal["lad", "vf2", "auto"]


def select_subgraph_algorithm(
    target_colors: np.ndarray,
    pattern_colors: np.ndarray,
    *,
    high_multiplicity_threshold: int = 256,
    has_anchor_constraint: bool = False,
) -> Literal["lad", "vf2"]:
    """Choose ``"vf2"`` or ``"lad"`` for igraph based on colour multiplicity.

    On large homogeneous slabs where every pattern colour has hundreds of
    target candidates, igraph VF2 avoids LAD's O(N^2) domain-pruning overhead.
    When an anchor constraint (e.g. ``must_intersect``) or rare colour limits
    the search domain, LAD remains preferable.
    """
    if has_anchor_constraint:
        return "lad"
    tc = np.asarray(target_colors, dtype=np.int64).ravel()
    pc = np.asarray(pattern_colors, dtype=np.int64).ravel()
    if pc.size == 0 or tc.size < high_multiplicity_threshold:
        return "lad"
    uniq, counts = np.unique(tc, return_counts=True)
    p_uniq = np.unique(pc)
    idx = np.searchsorted(uniq, p_uniq)
    if np.any(idx >= len(uniq)) or np.any(uniq[idx] != p_uniq):
        return "lad"
    min_dom = int(counts[idx].min())
    return "vf2" if min_dom >= int(high_multiplicity_threshold) else "lad"


@dataclass(frozen=True, slots=True)
class MatchSignature:
    """Zero-false-negative multiset signature for subgraph pre-filtering."""

    natoms: int
    nbonds: int
    number_counts: tuple[tuple[int, int], ...]
    color_counts: tuple[tuple[int, int], ...]
    only_number_color: bool = False

    @classmethod
    def from_graph(
        cls,
        graph: Any,
        *,
        only_number_color: bool = False,
    ) -> "MatchSignature":
        """Build a signature from any ``BondGraph`` / ``SysGraph``."""
        nums = np.asarray(graph.numbers, dtype=np.int64).ravel()
        cols = (
            nums
            if only_number_color
            else np.asarray(graph.node_colors, dtype=np.int64).ravel()
        )
        return cls(
            natoms=int(graph.natoms),
            nbonds=int(graph.nbonds),
            number_counts=tuple(sorted(Counter(nums.tolist()).items())),
            color_counts=tuple(sorted(Counter(cols.tolist()).items())),
            only_number_color=bool(only_number_color),
        )

    def can_match(self, pattern: "MatchSignature") -> bool:
        """Return False only when ``pattern`` is provably unmatchable."""
        if pattern.natoms > self.natoms or pattern.nbonds > self.nbonds:
            return False
        t_nums = dict(self.number_counts)
        for z, cnt in pattern.number_counts:
            if t_nums.get(z, 0) < cnt:
                return False
        if not self.only_number_color and not pattern.only_number_color:
            t_cols = dict(self.color_counts)
            for c, cnt in pattern.color_counts:
                if t_cols.get(c, 0) < cnt:
                    return False
        return True


# Z <= 118 fits in one byte and CN is stored as uint8, so `Z * 256 + CN`
# is injective over every valid (Z, CN) pair.
_CN_BASE = 256


def node_colors(
    numbers: np.ndarray, cn: np.ndarray | None = None
) -> np.ndarray:
    """Return integer vertex colours from atomic numbers and CN.

    Args:
        numbers: Atomic numbers, shape ``(n,)``.
        cn: Coordination numbers, shape ``(n,)``.  ``None`` colours by the
            atomic number only.

    Returns:
        np.ndarray: ``Z * 256 + CN`` (or ``Z``) as int64.
    """
    z = np.asarray(numbers, dtype=np.int64)
    if cn is None:
        return z
    c = np.asarray(cn, dtype=np.int64)
    if c.shape != z.shape:
        raise ValueError(
            f"numbers {z.shape} and cn {c.shape} must have the same shape."
        )
    if c.size and (c.min() < 0 or c.max() >= _CN_BASE):
        raise ValueError(f"Coordination numbers must lie in [0, {_CN_BASE}).")
    return z * _CN_BASE + c


def available_backends() -> tuple[str, ...]:
    """Return the backends whose libraries can be imported."""
    out = []
    for name in get_args(Backend):
        try:
            _import_backend(name)
        except ImportError:
            continue
        out.append(name)
    return tuple(out)


def _import_backend(name: str):
    if name == "igraph":
        import igraph

        return igraph
    if name == "rdkit":
        from rdkit import Chem

        return Chem
    extra = {"rustworkx": "rustworkx", "networkx": "networkx"}.get(name)
    if extra is None:
        raise ValueError(
            f"Unknown backend {name!r}; choose one of {get_args(Backend)}."
        )
    try:
        return __import__(name)
    except ImportError as e:
        raise ImportError(
            f"The {name!r} backend needs `pip install graphatoms[{extra}]`."
        ) from e


def _as_pair(pair, n: int, name: str) -> np.ndarray:
    p = np.asarray(pair if pair is not None else [], dtype=np.int64)
    p = p.reshape(-1, 2)
    if p.size and (p.min() < 0 or p.max() >= n):
        raise ValueError(f"{name} has vertex indices outside [0, {n}).")
    return p


def _edge_keys(pair: np.ndarray, n: int) -> np.ndarray:
    lo = np.minimum(pair[:, 0], pair[:, 1])
    hi = np.maximum(pair[:, 0], pair[:, 1])
    return np.unique(lo * n + hi)


def _induced_filter(
    rows: np.ndarray,
    target_pair: np.ndarray,
    n_target: int,
    pattern_pair: np.ndarray,
) -> np.ndarray:
    """Keep the monomorphisms whose image has no extra target edge.

    Every pattern edge already maps onto a target edge, so a row is induced
    exactly when the number of target edges among its image equals the
    number of pattern edges.  Processed in row chunks so large match counts
    (e.g. 60k+ rows on 30k-atom slabs) stay in bounded memory.
    """
    k = rows.shape[1]
    if len(rows) == 0 or k < 2:
        return rows
    keys = _edge_keys(target_pair, n_target)
    return _induced_filter_with_keys(rows, keys, n_target, pattern_pair, k)


def _prune_target_for_pattern(
    tp: np.ndarray,
    tc: np.ndarray,
    pp: np.ndarray,
    pc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Exactly prune target vertices that cannot belong to any embedding.

    Two 100%-exact reductions (valid for both induced and non-induced
    coloured subgraph isomorphism):

    1. **Colour + min-degree pruning**: drop any target vertex whose colour
       is absent from ``pc``, then drop vertices whose degree inside the
       colour-eligible subgraph is below the minimum pattern degree for that
       colour.
    2. **Rarest-colour D-hop BFS pruning**: when the pattern is connected and
       its rarest colour hits very few target vertices, every matched vertex
       must lie within ``ecc = max_{p} dist_P(p, rarest_color_vertices)``
       hops of those seeds inside the colour-eligible subgraph.

    Returns:
        ``(pruned_pair, pruned_colors, orig_indices)`` where ``orig_indices``
        is ``None`` when no pruning was worth doing (small/dense targets).
    """
    n = len(tc)
    k = len(pc)
    if n < 64 or k == 0:
        return tp, tc, None

    u_pc = np.unique(pc)
    elig_mask = np.isin(tc, u_pc)
    n_elig = int(np.sum(elig_mask))
    if n_elig < k:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    # Skip remapping overhead if almost all target vertices are eligible and
    # no rare colour can trigger BFS pruning.
    c_counts = np.array([int(np.sum(tc == c)) for c in u_pc], dtype=np.int64)
    min_seed_count = int(c_counts.min())
    want_bfs = (
        n_elig >= 128
        and len(pp) >= k - 1
        and min_seed_count <= max(32, n_elig // 20)
    )
    if n_elig >= int(0.75 * n) and not want_bfs:
        return tp, tc, None

    elig = np.flatnonzero(elig_mask)
    sub_map = np.full(n, -1, dtype=np.int32)
    sub_map[elig] = np.arange(n_elig, dtype=np.int32)
    if tp.size:
        u = sub_map[tp[:, 0]]
        v = sub_map[tp[:, 1]]
        keep_e = (u >= 0) & (v >= 0)
        sub_tp = np.column_stack([u[keep_e], v[keep_e]]).astype(
            np.int64, copy=False
        )
    else:
        sub_tp = np.empty((0, 2), dtype=np.int64)
    sub_tc = tc[elig]

    # Degree filter inside the colour-eligible subgraph.
    if pp.size and sub_tp.size:
        pat_deg = np.bincount(pp.ravel(), minlength=k)
        sub_deg = np.bincount(sub_tp.ravel(), minlength=n_elig)
        min_req = np.empty(len(u_pc), dtype=np.int64)
        for idx_c, col in enumerate(u_pc):
            min_req[idx_c] = int(pat_deg[pc == col].min())
        req_per_v = min_req[np.searchsorted(u_pc, sub_tc)]
        deg_ok = sub_deg >= req_per_v
        if not np.all(deg_ok):
            if int(np.sum(deg_ok)) < k:
                return (
                    np.empty((0, 2), dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                )
            keep_v = np.flatnonzero(deg_ok)
            elig = elig[keep_v]
            remap = np.full(n_elig, -1, dtype=np.int32)
            remap[keep_v] = np.arange(len(keep_v), dtype=np.int32)
            ru = remap[sub_tp[:, 0]]
            rv = remap[sub_tp[:, 1]]
            ke = (ru >= 0) & (rv >= 0)
            sub_tp = np.column_stack([ru[ke], rv[ke]]).astype(
                np.int64, copy=False
            )
            sub_tc = sub_tc[keep_v]
            n_elig = len(elig)

    # Rarest-colour D-hop BFS pruning for connected patterns.
    if want_bfs and sub_tp.size and n_elig >= 128:
        pat_adj: list[list[int]] = [[] for _ in range(k)]
        for a, b in pp.tolist():
            pat_adj[a].append(b)
            pat_adj[b].append(a)
        # Check pattern connectivity and compute eccentricity from rarest color.
        rarest_col = u_pc[int(np.argmin(c_counts))]
        pat_seeds = np.flatnonzero(pc == rarest_col).tolist()
        dist_p = [-1] * k
        q_p: deque[int] = deque()
        for s in pat_seeds:
            dist_p[s] = 0
            q_p.append(s)
        while q_p:
            cur = q_p.popleft()
            d_next = dist_p[cur] + 1
            for nb in pat_adj[cur]:
                if dist_p[nb] == -1:
                    dist_p[nb] = d_next
                    q_p.append(nb)
        if all(d >= 0 for d in dist_p):
            ecc = max(dist_p)
            target_seeds = np.flatnonzero(sub_tc == rarest_col).tolist()
            if not target_seeds:
                return (
                    np.empty((0, 2), dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                )
            # Build CSR adjacency on sub_tp for fast bounded-hop BFS.
            from scipy import sparse as sp

            rows_s = np.concatenate([sub_tp[:, 0], sub_tp[:, 1]])
            cols_s = np.concatenate([sub_tp[:, 1], sub_tp[:, 0]])
            csr = sp.csr_array(
                (np.ones(len(rows_s), dtype=bool), (rows_s, cols_s)),
                shape=(n_elig, n_elig),
            )
            indptr = csr.indptr
            indices = csr.indices
            visited = np.zeros(n_elig, dtype=bool)
            frontier = np.asarray(target_seeds, dtype=np.intp)
            visited[frontier] = True
            for _ in range(ecc):
                if frontier.size == 0:
                    break
                nxt_list: list[np.ndarray] = []
                for v_cur in frontier.tolist():
                    nbrs = indices[int(indptr[v_cur]) : int(indptr[v_cur + 1])]
                    unvis = nbrs[~visited[nbrs]]
                    if unvis.size:
                        visited[unvis] = True
                        nxt_list.append(unvis)
                frontier = (
                    np.concatenate(nxt_list)
                    if nxt_list
                    else np.empty(0, dtype=np.intp)
                )
            reached = np.flatnonzero(visited)
            if len(reached) < k:
                return (
                    np.empty((0, 2), dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                )
            if len(reached) < n_elig:
                elig = elig[reached]
                remap2 = np.full(n_elig, -1, dtype=np.int32)
                remap2[reached] = np.arange(len(reached), dtype=np.int32)
                ru2 = remap2[sub_tp[:, 0]]
                rv2 = remap2[sub_tp[:, 1]]
                ke2 = (ru2 >= 0) & (rv2 >= 0)
                sub_tp = np.column_stack([ru2[ke2], rv2[ke2]]).astype(
                    np.int64, copy=False
                )
                sub_tc = sub_tc[reached]

    return sub_tp, sub_tc, elig


def _colors_fit(target_colors: np.ndarray, pattern_colors: np.ndarray) -> bool:
    """Whether every pattern colour occurs at least as often in the target."""
    pc, pn = np.unique(pattern_colors, return_counts=True)
    tc, tn = np.unique(target_colors, return_counts=True)
    pos = np.searchsorted(tc, pc)
    if np.any(pos >= len(tc)):
        return False
    return bool(np.all(tc[pos] == pc) and np.all(tn[pos] >= pn))


def _run_igraph(
    tp, tc, pp, pc, algorithm, induced, target_graph, pattern_graph
) -> tuple[list, bool]:
    from igraph import Graph as IGraph

    g = (
        target_graph
        if target_graph is not None
        else IGraph(len(tc), _iter_edges(tp), directed=False)
    )
    gs = (
        pattern_graph
        if pattern_graph is not None
        else IGraph(len(pc), _iter_edges(pp), directed=False)
    )
    if algorithm == "lad":
        uniq, inv = np.unique(tc, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        groups = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))]
        where = np.searchsorted(uniq, pc)
        domains = [groups[w].tolist() for w in where]
        out = g.get_subisomorphisms_lad(
            pattern=gs, domains=domains, induced=induced
        )
        return out, True
    out = g.get_subisomorphisms_vf2(
        other=gs, color1=tc.tolist(), color2=pc.tolist()
    )
    return out, False


def _run_rustworkx(tp, tc, pp, pc, induced) -> tuple[list, bool]:
    import operator

    import rustworkx as rx

    def build(colors, pair):
        g = rx.PyGraph(multigraph=False)
        g.add_nodes_from(colors.tolist())
        g.add_edges_from_no_data([tuple(e) for e in pair.tolist()])
        return g

    g, gs = build(tc, tp), build(pc, pp)
    k = len(pc)
    rows = []
    for mapping in rx.vf2_mapping(
        g,
        gs,
        subgraph=True,
        induced=induced,
        node_matcher=operator.eq,
        id_order=False,
    ):
        row = [0] * k
        for t, p in mapping.items():
            row[p] = t
        rows.append(row)
    return rows, True


def _run_networkx(tp, tc, pp, pc, induced) -> tuple[list, bool]:
    import networkx as nx
    from networkx.algorithms import isomorphism as iso

    def build(colors, pair):
        g = nx.Graph()
        g.add_nodes_from((i, {"c": int(c)}) for i, c in enumerate(colors))
        g.add_edges_from(pair.tolist())
        return g

    gm = iso.GraphMatcher(
        build(tc, tp),
        build(pc, pp),
        node_match=iso.categorical_node_match("c", None),
    )
    it = (
        gm.subgraph_isomorphisms_iter()
        if induced
        else gm.subgraph_monomorphisms_iter()
    )
    k = len(pc)
    rows = []
    for mapping in it:
        row = [0] * k
        for t, p in mapping.items():
            row[p] = t
        rows.append(row)
    return rows, True


def _run_rdkit(tp, tc, pp, pc) -> tuple[list, bool]:
    from rdkit import Chem
    from rdkit.Chem import rdqueries

    # RDKit isotopes are small unsigned ints; relabel colours densely.
    uniq = np.unique(np.concatenate([tc, pc]))
    t_lab = np.searchsorted(uniq, tc) + 1
    p_lab = np.searchsorted(uniq, pc) + 1

    target = Chem.RWMol()
    for lab in t_lab.tolist():
        atom = Chem.Atom(0)
        atom.SetIsotope(lab)
        atom.SetNoImplicit(True)
        target.AddAtom(atom)
    for i, j in tp.tolist():
        target.AddBond(i, j, Chem.BondType.SINGLE)
    tmol = target.GetMol()
    tmol.UpdatePropertyCache(strict=False)

    query = Chem.RWMol()
    for lab in p_lab.tolist():
        query.AddAtom(rdqueries.IsotopeEqualsQueryAtom(lab))
    for i, j in pp.tolist():
        query.AddBond(i, j, Chem.BondType.SINGLE)
    qmol = query.GetMol()

    params = Chem.SubstructMatchParameters()
    params.uniquify = False
    params.useChirality = False
    params.maxMatches = 2**31 - 1
    return list(tmol.GetSubstructMatches(qmol, params)), False


def subgraph_isomorphisms(
    target_pair: ArrayLike,
    target_colors: ArrayLike,
    pattern_pair: ArrayLike,
    pattern_colors: ArrayLike,
    *,
    backend: Backend = "igraph",
    algorithm: Algorithm | None = None,
    induced: bool = True,
    target_graph: "IGraph | None" = None,
    pattern_graph: "IGraph | None" = None,
) -> np.ndarray:
    """Return every coloured subgraph isomorphism of a pattern in a target.

    Args:
        target_pair: Target edges, shape ``(E, 2)``.
        target_colors: Integer vertex colours of the target, shape ``(n,)``.
            The number of target vertices is ``len(target_colors)``.
        pattern_pair: Pattern edges, shape ``(e, 2)``.
        pattern_colors: Integer vertex colours of the pattern, ``(k,)``.
        backend: Graph library used for the search.
        algorithm: ``"lad"`` or ``"vf2"``.  Only igraph offers LAD; the
            default is ``"lad"`` for igraph and ``"vf2"`` otherwise.
        induced: Require an induced subgraph (no extra target edges among
            the mapped vertices).  ``False`` returns monomorphisms.
        target_graph: Optional prebuilt igraph target (igraph backend only).
        pattern_graph: Optional prebuilt igraph pattern (igraph backend only).

    Returns:
        np.ndarray: ``(n_match, k)`` int64 array; row ``r`` maps pattern
        vertex ``i`` to target vertex ``out[r, i]``.  Rows are sorted
        lexicographically.
    """
    tc = np.asarray(target_colors, dtype=np.int64).ravel()
    pc = np.asarray(pattern_colors, dtype=np.int64).ravel()
    n, k = len(tc), len(pc)
    tp = _as_pair(target_pair, n, "target_pair")
    pp = _as_pair(pattern_pair, k, "pattern_pair")
    if backend not in get_args(Backend):
        raise ValueError(
            f"Unknown backend {backend!r}; choose one of {get_args(Backend)}."
        )
    if algorithm is None:
        algorithm = "lad" if backend == "igraph" else "vf2"
    if algorithm not in get_args(Algorithm):
        raise ValueError(
            f"algorithm must be 'lad', 'vf2' or 'auto', got {algorithm!r}."
        )
    if algorithm == "auto":
        resolved_algo: Literal["lad", "vf2"] = (
            select_subgraph_algorithm(tc, pc) if backend == "igraph" else "vf2"
        )
    else:
        resolved_algo = algorithm
    if resolved_algo == "lad" and backend != "igraph":
        raise ValueError("Only the igraph backend implements LAD.")
    if backend != "igraph" and (
        target_graph is not None or pattern_graph is not None
    ):
        raise ValueError("Prebuilt graphs are only used by the igraph backend.")
    _import_backend(backend)

    row_dtype = np.int32 if n < (1 << 31) else np.int64
    empty = np.empty((0, k), dtype=row_dtype)
    if k == 0 or k > n or not _colors_fit(tc, pc):
        return empty

    run_tp, run_tc, orig_idx = _prune_target_for_pattern(tp, tc, pp, pc)
    if orig_idx is not None:
        if len(run_tc) < k or not _colors_fit(run_tc, pc):
            return empty
        run_target_graph = None
        run_n = len(run_tc)
    else:
        run_target_graph = target_graph
        run_n = n

    runners: dict[str, Callable[[], tuple[list, bool]]] = {
        "igraph": lambda: _run_igraph(
            run_tp,
            run_tc,
            pp,
            pc,
            resolved_algo,
            induced,
            run_target_graph,
            pattern_graph,
        ),
        "rustworkx": lambda: _run_rustworkx(run_tp, run_tc, pp, pc, induced),
        "networkx": lambda: _run_networkx(run_tp, run_tc, pp, pc, induced),
        "rdkit": lambda: _run_rdkit(run_tp, run_tc, pp, pc),
    }
    out, honours_induced = runners[backend]()
    if len(out) == 0:
        return empty
    rows = np.asarray(out, dtype=np.int64).reshape(-1, k)
    if induced and not honours_induced:
        rows = _induced_filter(rows, run_tp, run_n, pp)
    if len(rows) == 0:
        return empty
    if orig_idx is not None:
        rows = orig_idx[rows]
    if len(rows) > 1:
        rows = rows[np.lexsort(rows.T[::-1])]
    return rows.astype(row_dtype, copy=False)


class SubgraphMatcher:
    """Reusable target graph representation for repeated pattern matching.

    Building the target-side graph (especially an unsanitised RDKit ``RWMol``
    with isotope colour labels, or an igraph ``Graph`` with LAD colour
    domains) on every query is expensive for high-throughput workflows that
    match many reaction patterns against one large system.  This class caches
    the target-side state once per backend and exposes :meth:`match` with
    the same return layout as :func:`subgraph_isomorphisms`.
    """

    def __init__(
        self,
        target_pair,
        target_colors,
        *,
        backend: Backend = "igraph",
        algorithm: Algorithm | None = None,
        induced: bool = True,
    ) -> None:
        if backend not in get_args(Backend):
            raise ValueError(
                f"Unknown backend {backend!r}; "
                f"choose one of {get_args(Backend)}."
            )
        if algorithm is None or algorithm == "auto":
            resolved: Literal["lad", "vf2"] = (
                "lad" if backend == "igraph" else "vf2"
            )
        elif algorithm in ("lad", "vf2"):
            resolved = algorithm
        else:
            raise ValueError(
                f"algorithm must be 'lad', 'vf2' or 'auto', got {algorithm!r}."
            )
        if resolved == "lad" and backend != "igraph":
            raise ValueError("Only the igraph backend implements LAD.")
        _import_backend(backend)
        self.backend: Backend = backend
        self.algorithm: Literal["lad", "vf2"] = resolved
        self.induced = bool(induced)
        self.tc = np.asarray(target_colors, dtype=np.int64).ravel()
        self.n = len(self.tc)
        self.tp = _as_pair(target_pair, self.n, "target_pair")
        self._tc_list = self.tc.tolist()
        self._target_edge_keys: np.ndarray | None = None
        self._igraph_g = None
        self._igraph_groups: list[np.ndarray] = []
        self._igraph_uniq: np.ndarray | None = None
        self._igraph_tc_inv_order: np.ndarray | None = None
        self._rx_g = None
        self._nx_g = None
        self._rdmol = None

        if backend == "igraph":
            from igraph import Graph as IGraph

            self._igraph_g = IGraph(
                self.n, _iter_edges(self.tp), directed=False
            )
            if self.algorithm == "lad":
                uniq, inv = np.unique(self.tc, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
                self._igraph_uniq = uniq
                self._igraph_tc_inv_order = order
                self._igraph_groups = [
                    order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))
                ]
        elif backend == "rustworkx":
            import rustworkx as rx

            g = rx.PyGraph(multigraph=False)
            g.add_nodes_from(self._tc_list)
            g.add_edges_from_no_data([tuple(e) for e in self.tp.tolist()])
            self._rx_g = g
        elif backend == "networkx":
            import networkx as nx

            g = nx.Graph()
            g.add_nodes_from(
                (i, {"c": int(c)}) for i, c in enumerate(self._tc_list)
            )
            g.add_edges_from(self.tp.tolist())
            self._nx_g = g
        else:  # rdkit
            from rdkit import Chem

            uniq = np.unique(self.tc)
            self._rdkit_uniq = uniq
            t_lab = np.searchsorted(uniq, self.tc) + 1
            target = Chem.RWMol()
            for lab in t_lab.tolist():
                atom = Chem.Atom(0)
                atom.SetIsotope(lab)
                atom.SetNoImplicit(True)
                target.AddAtom(atom)
            for i, j in self.tp.tolist():
                target.AddBond(i, j, Chem.BondType.SINGLE)
            tmol = target.GetMol()
            tmol.UpdatePropertyCache(strict=False)
            self._rdmol = tmol

    def _pattern_edge_keys(self, pp: np.ndarray, k: int) -> np.ndarray:
        return _edge_keys(pp, k)

    def match(
        self,
        pattern_pair: ArrayLike,
        pattern_colors: ArrayLike,
        *,
        induced: bool | None = None,
    ) -> np.ndarray:
        """Return every coloured embedding of the pattern in the target.

        Args:
            pattern_pair: ``(e, 2)`` pattern edges.
            pattern_colors: ``(k,)`` integer vertex colours.
            induced: Override for whether induced subgraphs are required.

        Returns:
            ``(n_match, k)`` int64 array sorted lexicographically.
        """
        use_induced = self.induced if induced is None else bool(induced)
        pc = np.asarray(pattern_colors, dtype=np.int64).ravel()
        k = len(pc)
        pp = _as_pair(pattern_pair, k, "pattern_pair")
        row_dtype = np.int32 if self.n < (1 << 31) else np.int64
        empty = np.empty((0, k), dtype=row_dtype)
        if k == 0 or k > self.n or not _colors_fit(self.tc, pc):
            return empty

        if self.backend == "igraph":
            from igraph import Graph as IGraph

            assert self._igraph_g is not None  # noqa: S101
            if self.algorithm == "lad":
                assert self._igraph_uniq is not None  # noqa: S101
                where = np.searchsorted(self._igraph_uniq, pc)
                domains = [self._igraph_groups[w].tolist() for w in where]
                gs = IGraph(k, pp)
                out = self._igraph_g.get_subisomorphisms_lad(
                    pattern=gs, domains=domains, induced=use_induced
                )
                honours = True
            else:
                gs = IGraph(k, pp)
                out = self._igraph_g.get_subisomorphisms_vf2(
                    other=gs, color1=self._tc_list, color2=pc.tolist()
                )
                honours = False
        elif self.backend == "rustworkx":
            import operator

            import rustworkx as rx

            assert self._rx_g is not None  # noqa: S101
            gs = rx.PyGraph(multigraph=False)
            gs.add_nodes_from(pc.tolist())
            gs.add_edges_from_no_data([tuple(e) for e in pp.tolist()])
            out = []
            for mapping in rx.vf2_mapping(
                self._rx_g,
                gs,
                subgraph=True,
                induced=use_induced,
                node_matcher=operator.eq,
                id_order=False,
            ):
                row = [0] * k
                for t, p in mapping.items():
                    row[p] = t
                out.append(row)
            honours = True
        elif self.backend == "networkx":
            from networkx.algorithms import isomorphism as iso

            gs = _nx_pattern(pc, pp)
            gm = iso.GraphMatcher(
                self._nx_g,
                gs,
                node_match=iso.categorical_node_match("c", None),
            )
            it = (
                gm.subgraph_isomorphisms_iter()
                if use_induced
                else gm.subgraph_monomorphisms_iter()
            )
            out = []
            for mapping in it:
                row = [0] * k
                for t, p in mapping.items():
                    row[p] = t
                out.append(row)
            honours = True
        else:  # rdkit
            from rdkit import Chem
            from rdkit.Chem import rdqueries

            p_lab = np.searchsorted(self._rdkit_uniq, pc) + 1
            query = Chem.RWMol()
            for lab in p_lab.tolist():
                query.AddAtom(rdqueries.IsotopeEqualsQueryAtom(lab))
            for i, j in pp.tolist():
                query.AddBond(i, j, Chem.BondType.SINGLE)
            qmol = query.GetMol()
            params = Chem.SubstructMatchParameters()
            params.uniquify = False
            params.useChirality = False
            params.maxMatches = 2**31 - 1
            assert self._rdmol is not None  # noqa: S101
            out = list(self._rdmol.GetSubstructMatches(qmol, params))
            honours = False

        if len(out) == 0:
            return empty
        rows = np.asarray(out, dtype=np.int64).reshape(-1, k)
        if use_induced and not honours:
            if self._target_edge_keys is None:
                self._target_edge_keys = _edge_keys(self.tp, self.n)
            rows = _induced_filter_with_keys(
                rows,
                self._target_edge_keys,
                self.n,
                pp,
                k,
            )
        if len(rows) > 1:
            rows = rows[np.lexsort(rows.T[::-1])]
        return rows.astype(row_dtype, copy=False)


def _induced_filter_with_keys(
    rows: np.ndarray,
    keys: np.ndarray,
    n_target: int,
    pattern_pair: np.ndarray,
    k: int,
) -> np.ndarray:
    if len(rows) == 0 or k < 2:
        return rows
    n_pattern_edges = len(_edge_keys(pattern_pair, k))
    ii, jj = np.triu_indices(k, 1)
    n_keys = len(keys)
    max_pos = max(n_keys - 1, 0)
    m = len(rows)
    if m <= _INDUCED_CHUNK:
        a, b = rows[:, ii], rows[:, jj]
        q = np.minimum(a, b) * n_target + np.maximum(a, b)
        pos = np.searchsorted(keys, q)
        hit = (pos < n_keys) & (keys[np.minimum(pos, max_pos)] == q)
        return rows[hit.sum(axis=1) == n_pattern_edges]
    keep_mask = np.zeros(m, dtype=bool)
    for s in range(0, m, _INDUCED_CHUNK):
        e = min(s + _INDUCED_CHUNK, m)
        blk = rows[s:e]
        a, b = blk[:, ii], blk[:, jj]
        q = np.minimum(a, b) * n_target + np.maximum(a, b)
        pos = np.searchsorted(keys, q)
        hit = (pos < n_keys) & (keys[np.minimum(pos, max_pos)] == q)
        keep_mask[s:e] = hit.sum(axis=1) == n_pattern_edges
    return rows[keep_mask]


def _nx_pattern(pattern_colors: np.ndarray, pattern_pair: np.ndarray):
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from((i, {"c": int(c)}) for i, c in enumerate(pattern_colors))
    g.add_edges_from(pattern_pair.tolist())
    return g
