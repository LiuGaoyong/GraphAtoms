"""Backend adapters for subgraph isomorphism search.

Shared by :func:`subgraph_isomorphisms` and :class:`SubgraphMatcher`. Isolates
the 4 optional/core graph libraries (``igraph``, ``rustworkx``, ``networkx``,
``rdkit``) so both one-shot and reusable matchers execute the exact same graph
construction and search code paths.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from igraph import Graph as IGraph


def iter_edges(pair: np.ndarray, step: int = 8192):
    """Yield ``(u, v)`` integer pairs in small chunks for igraph."""
    for s in range(0, len(pair), step):
        sl = pair[s : s + step]
        yield from zip(sl[:, 0].tolist(), sl[:, 1].tolist(), strict=True)


def build_igraph(n: int, pair: np.ndarray) -> IGraph:
    from igraph import Graph as IGraph

    return IGraph(n, iter_edges(pair), directed=False)


def build_igraph_lad_groups(
    tc: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    uniq, inv = np.unique(tc, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    groups = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))]
    return uniq, groups


def query_igraph(
    target_g: IGraph,
    tc_list: list[int],
    pattern_g: IGraph,
    pc: np.ndarray,
    *,
    algorithm: Literal["lad", "vf2"],
    induced: bool,
    lad_uniq: np.ndarray | None = None,
    lad_groups: list[np.ndarray] | None = None,
    must_local_set: frozenset[int] | None = None,
) -> tuple[list[Any], bool]:
    if algorithm == "lad":
        assert lad_uniq is not None and lad_groups is not None  # noqa: S101
        where = np.searchsorted(lad_uniq, pc)
        if must_local_set is None:
            domains = [lad_groups[w].tolist() for w in where]
            out = target_g.get_subisomorphisms_lad(
                pattern=pattern_g, domains=domains, induced=induced
            )
            return out, True
        if not must_local_set:
            return [], True
        # Exact disjoint partition over the smallest pattern vertex mapped into
        # `must_local_set`: pushes the intersection constraint straight into
        # LAD's domain pruning with zero duplicate embeddings.
        k = len(pc)
        base_lists = [lad_groups[w].tolist() for w in where]
        in_lists = [
            [v for v in dom if v in must_local_set] for dom in base_lists
        ]
        out_lists = [
            [v for v in dom if v not in must_local_set] for dom in base_lists
        ]
        all_rows: list[Any] = []
        for anchor_p in range(k):
            if not in_lists[anchor_p]:
                continue
            domains_p: list[list[int]] = []
            possible = True
            for q in range(k):
                if q < anchor_p:
                    dq = out_lists[q]
                elif q == anchor_p:
                    dq = in_lists[q]
                else:
                    dq = base_lists[q]
                if not dq:
                    possible = False
                    break
                domains_p.append(dq)
            if not possible:
                continue
            all_rows.extend(
                target_g.get_subisomorphisms_lad(
                    pattern=pattern_g, domains=domains_p, induced=induced
                )
            )
        return all_rows, True
    out = target_g.get_subisomorphisms_vf2(
        other=pattern_g, color1=tc_list, color2=pc.tolist()
    )
    return out, False


def build_rustworkx(colors: np.ndarray, pair: np.ndarray) -> Any:
    import rustworkx as rx

    g = rx.PyGraph(multigraph=False)
    g.add_nodes_from(colors.tolist())
    g.add_edges_from_no_data([tuple(e) for e in pair.tolist()])
    return g


def query_rustworkx(
    target_g: Any,
    pattern_g: Any,
    k: int,
    *,
    induced: bool,
) -> tuple[list[list[int]], bool]:
    import rustworkx as rx

    rows: list[list[int]] = []
    for mapping in rx.vf2_mapping(
        target_g,
        pattern_g,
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


def build_networkx(colors: np.ndarray, pair: np.ndarray) -> Any:
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from((i, {"c": int(c)}) for i, c in enumerate(colors.tolist()))
    g.add_edges_from(pair.tolist())
    return g


def query_networkx(
    target_g: Any,
    pattern_g: Any,
    k: int,
    *,
    induced: bool,
) -> tuple[list[list[int]], bool]:
    from networkx.algorithms import isomorphism as iso

    gm = iso.GraphMatcher(
        target_g,
        pattern_g,
        node_match=iso.categorical_node_match("c", None),
    )
    it = (
        gm.subgraph_isomorphisms_iter()
        if induced
        else gm.subgraph_monomorphisms_iter()
    )
    rows: list[list[int]] = []
    for mapping in it:
        row = [0] * k
        for t, p in mapping.items():
            row[p] = t
        rows.append(row)
    return rows, True


def build_rdkit_target(
    tc: np.ndarray, tp: np.ndarray
) -> tuple[Any, np.ndarray]:
    from rdkit import Chem

    uniq = np.unique(tc)
    t_lab = np.searchsorted(uniq, tc) + 1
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
    return tmol, uniq


def query_rdkit(
    tmol: Any,
    uniq: np.ndarray,
    pc: np.ndarray,
    pp: np.ndarray,
) -> tuple[list[Any], bool]:
    from rdkit import Chem
    from rdkit.Chem import rdqueries

    p_lab = np.searchsorted(uniq, pc) + 1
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
