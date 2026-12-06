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

from collections.abc import Callable
from typing import Literal, get_args

import numpy as np
from igraph import Graph as IGraph

__all__ = [
    "Algorithm",
    "Backend",
    "available_backends",
    "node_colors",
    "subgraph_isomorphisms",
]

Backend = Literal["igraph", "rustworkx", "networkx", "rdkit"]
Algorithm = Literal["lad", "vf2"]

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
    number of pattern edges.
    """
    k = rows.shape[1]
    if len(rows) == 0 or k < 2:
        return rows
    keys = _edge_keys(target_pair, n_target)
    n_pattern_edges = len(_edge_keys(pattern_pair, k))
    ii, jj = np.triu_indices(k, 1)
    a, b = rows[:, ii], rows[:, jj]
    q = np.minimum(a, b) * n_target + np.maximum(a, b)
    pos = np.searchsorted(keys, q)
    hit = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == q)
    return rows[hit.sum(axis=1) == n_pattern_edges]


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
    g = target_graph if target_graph is not None else IGraph(len(tc), tp)
    gs = pattern_graph if pattern_graph is not None else IGraph(len(pc), pp)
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
    target_pair,
    target_colors,
    pattern_pair,
    pattern_colors,
    *,
    backend: Backend = "igraph",
    algorithm: Algorithm | None = None,
    induced: bool = True,
    target_graph: IGraph | None = None,
    pattern_graph: IGraph | None = None,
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
            f"algorithm must be 'lad' or 'vf2', got {algorithm!r}."
        )
    if algorithm == "lad" and backend != "igraph":
        raise ValueError("Only the igraph backend implements LAD.")
    if backend != "igraph" and (
        target_graph is not None or pattern_graph is not None
    ):
        raise ValueError("Prebuilt graphs are only used by the igraph backend.")
    _import_backend(backend)

    empty = np.empty((0, k), dtype=np.int64)
    if k == 0 or k > n or not _colors_fit(tc, pc):
        return empty

    runners: dict[str, Callable[[], tuple[list, bool]]] = {
        "igraph": lambda: _run_igraph(
            tp, tc, pp, pc, algorithm, induced, target_graph, pattern_graph
        ),
        "rustworkx": lambda: _run_rustworkx(tp, tc, pp, pc, induced),
        "networkx": lambda: _run_networkx(tp, tc, pp, pc, induced),
        "rdkit": lambda: _run_rdkit(tp, tc, pp, pc),
    }
    out, honours_induced = runners[backend]()
    if len(out) == 0:
        return empty
    rows = np.asarray(out, dtype=np.int64).reshape(-1, k)
    if induced and not honours_induced:
        rows = _induced_filter(rows, tp, n, pp)
    if len(rows) > 1:
        rows = rows[np.lexsort(rows.T[::-1])]
    return rows
