"""Backend-agnostic coloured subgraph isomorphism.

Every backend answers the same question: list every injective map from the
pattern vertices into the target vertices that keeps vertex colours and
maps every pattern edge onto a target edge.  With ``induced=True`` a target
edge between two mapped vertices must also exist in the pattern (induced
subgraph isomorphism); with ``induced=False`` extra target edges are allowed
(monomorphism).

Supported backends:

* ``"igraph"`` (default, always installed): LAD or VF2.
* ``"rustworkx"`` (extra ``rustworkx``): VF2 in Rust.
* ``"networkx"`` (extra ``networkx``): pure-Python VF2, for reference.
* ``"rdkit"`` (always installed): RDKit ``GetSubstructMatches``.

All backends return the same rows in the same (lexicographic) order.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from graphatoms.system._subiso_backends import (
    build_igraph,
    build_igraph_lad_groups,
    build_networkx,
    build_rdkit_target,
    build_rustworkx,
    iter_edges as _iter_edges,
    query_igraph,
    query_networkx,
    query_rdkit,
    query_rustworkx,
)

if TYPE_CHECKING:
    from igraph import Graph as IGraph

_INDUCED_CHUNK = 8192

__all__ = [
    "Algorithm",
    "Backend",
    "CatalogMatcher",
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
    """Choose ``"vf2"`` or ``"lad"`` for igraph based on colour multiplicity."""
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
    ) -> MatchSignature:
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

    def can_match(self, pattern: MatchSignature) -> bool:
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
    """Return integer vertex colours from atomic numbers and CN."""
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


def _as_pair(pair: Any, n: int, name: str) -> np.ndarray:
    """Validate and canonicalize an undirected simple-graph edge array.

    Rejects out-of-range indices and self-loops, and deduplicates parallel
    undirected edges ``(u, v)`` / ``(v, u)`` so every backend operates on the
    exact same simple undirected graph.
    """
    p = np.asarray(pair if pair is not None else [], dtype=np.int64)
    p = p.reshape(-1, 2)
    if p.size == 0:
        return p
    if p.min() < 0 or p.max() >= n:
        raise ValueError(f"{name} has vertex indices outside [0, {n}).")
    if np.any(p[:, 0] == p[:, 1]):
        raise ValueError(
            f"{name} contains self-loop edges, which are not supported in "
            "simple-graph matching."
        )
    lo = np.minimum(p[:, 0], p[:, 1])
    hi = np.maximum(p[:, 0], p[:, 1])
    if n < (1 << 31):
        packed = np.unique((lo << 32) | hi)
        if len(packed) == len(p) and np.array_equal(p[:, 0], lo):
            return p
        return np.column_stack([packed >> 32, packed & 0xFFFFFFFF])
    return np.unique(np.column_stack([lo, hi]), axis=0)


def _edge_keys(pair: np.ndarray, n: int) -> np.ndarray:
    if pair.size == 0:
        return np.empty(0, dtype=np.int64)
    lo = np.minimum(pair[:, 0], pair[:, 1])
    hi = np.maximum(pair[:, 0], pair[:, 1])
    return np.unique(lo * n + hi)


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
    n_keys = len(keys)
    if n_keys == 0:
        return rows if n_pattern_edges == 0 else rows[:0]
    ii, jj = np.triu_indices(k, 1)
    max_pos = n_keys - 1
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


def _induced_filter(
    rows: np.ndarray,
    target_pair: np.ndarray,
    n_target: int,
    pattern_pair: np.ndarray,
) -> np.ndarray:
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
    """Exactly prune target vertices that cannot belong to any embedding."""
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

    if want_bfs and sub_tp.size and n_elig >= 128:
        pat_adj: list[list[int]] = [[] for _ in range(k)]
        for a, b in pp.tolist():
            pat_adj[a].append(b)
            pat_adj[b].append(a)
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


def subgraph_isomorphisms(
    target_pair: ArrayLike,
    target_colors: ArrayLike,
    pattern_pair: ArrayLike,
    pattern_colors: ArrayLike,
    *,
    backend: Backend = "igraph",
    algorithm: Algorithm | None = None,
    induced: bool = True,
    target_graph: IGraph | None = None,
    pattern_graph: IGraph | None = None,
    must_intersect: ArrayLike | None = None,
) -> np.ndarray:
    """Return every coloured subgraph isomorphism of a pattern in a target."""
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
    has_anchor = must_intersect is not None
    if algorithm == "auto":
        resolved_algo: Literal["lad", "vf2"] = (
            select_subgraph_algorithm(tc, pc, has_anchor_constraint=has_anchor)
            if backend == "igraph"
            else "vf2"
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

    must_set_global: frozenset[int] | None = None
    if must_intersect is not None:
        mi = np.asarray(must_intersect, dtype=np.intp).ravel()
        if mi.size == 0:
            return empty
        if int(mi.min()) < 0 or int(mi.max()) >= n:
            raise IndexError(
                f"must_intersect indices out of bounds for target size {n}."
            )
        must_set_global = frozenset(int(x) for x in mi.tolist())

    run_tp, run_tc, orig_idx = _prune_target_for_pattern(tp, tc, pp, pc)
    if orig_idx is not None:
        if len(run_tc) < k or not _colors_fit(run_tc, pc):
            return empty
        run_target_graph = None
        run_n = len(run_tc)
        if must_set_global is not None:
            must_local: frozenset[int] | None = frozenset(
                i
                for i, g_id in enumerate(orig_idx.tolist())
                if g_id in must_set_global
            )
            if not must_local:
                return empty
        else:
            must_local = None
    else:
        run_target_graph = target_graph
        run_n = n
        must_local = must_set_global

    def _run_ig() -> tuple[list[Any], bool]:
        g = (
            run_target_graph
            if run_target_graph is not None
            else build_igraph(run_n, run_tp)
        )
        gs = pattern_graph if pattern_graph is not None else build_igraph(k, pp)
        uniq, groups = (
            build_igraph_lad_groups(run_tc)
            if resolved_algo == "lad"
            else (None, None)
        )
        return query_igraph(
            g,
            run_tc.tolist(),
            gs,
            pc,
            algorithm=resolved_algo,
            induced=induced,
            lad_uniq=uniq,
            lad_groups=groups,
            must_local_set=must_local if resolved_algo == "lad" else None,
        )

    def _run_rx() -> tuple[list[Any], bool]:
        return query_rustworkx(
            build_rustworkx(run_tc, run_tp),
            build_rustworkx(pc, pp),
            k,
            induced=induced,
        )

    def _run_nx() -> tuple[list[Any], bool]:
        return query_networkx(
            build_networkx(run_tc, run_tp),
            build_networkx(pc, pp),
            k,
            induced=induced,
        )

    def _run_rd() -> tuple[list[Any], bool]:
        tmol, uniq = build_rdkit_target(run_tc, run_tp)
        return query_rdkit(tmol, uniq, pc, pp)

    runners: dict[str, Callable[[], tuple[list[Any], bool]]] = {
        "igraph": _run_ig,
        "rustworkx": _run_rx,
        "networkx": _run_nx,
        "rdkit": _run_rd,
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
    if must_set_global is not None and not (
        backend == "igraph" and resolved_algo == "lad"
    ):
        must_mask = np.zeros(n, dtype=bool)
        must_mask[list(must_set_global)] = True
        rows = rows[np.any(must_mask[rows], axis=1)]
        if len(rows) == 0:
            return empty
    if len(rows) > 1:
        rows = rows[np.lexsort(rows.T[::-1])]
    return rows.astype(row_dtype, copy=False)


class SubgraphMatcher:
    """Reusable target graph representation for repeated pattern matching."""

    def __init__(
        self,
        target_pair: ArrayLike,
        target_colors: ArrayLike,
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
        if algorithm is None:
            resolved_mode: Algorithm = "lad" if backend == "igraph" else "vf2"
        elif algorithm in ("lad", "vf2", "auto"):
            resolved_mode = algorithm
        else:
            raise ValueError(
                f"algorithm must be 'lad', 'vf2' or 'auto', got {algorithm!r}."
            )
        if resolved_mode == "lad" and backend != "igraph":
            raise ValueError("Only the igraph backend implements LAD.")
        _import_backend(backend)
        self.backend: Backend = backend
        self._algorithm_mode: Algorithm = resolved_mode
        self.algorithm: Literal["lad", "vf2"] = (
            "lad"
            if (backend == "igraph" and resolved_mode in ("lad", "auto"))
            else "vf2"
        )
        self.induced = bool(induced)
        self.tc = np.asarray(target_colors, dtype=np.int64).ravel()
        self.n = len(self.tc)
        self.tp = _as_pair(target_pair, self.n, "target_pair")
        self._tc_list = self.tc.tolist()
        self._lock = threading.Lock()
        self._target_edge_keys: np.ndarray | None = (
            _edge_keys(self.tp, self.n)
            if (backend == "rdkit" or resolved_mode in ("vf2", "auto"))
            else None
        )
        self._igraph_g = None
        self._igraph_groups: list[np.ndarray] | None = None
        self._igraph_uniq: np.ndarray | None = None
        self._rx_g = None
        self._nx_g = None
        self._rdmol = None
        self._rdkit_uniq: np.ndarray | None = None

        if backend == "igraph":
            self._igraph_g = build_igraph(self.n, self.tp)
            if resolved_mode in ("lad", "auto"):
                self._igraph_uniq, self._igraph_groups = (
                    build_igraph_lad_groups(self.tc)
                )
        elif backend == "rustworkx":
            self._rx_g = build_rustworkx(self.tc, self.tp)
        elif backend == "networkx":
            self._nx_g = build_networkx(self.tc, self.tp)
        else:  # rdkit
            self._rdmol, self._rdkit_uniq = build_rdkit_target(self.tc, self.tp)

    def _pattern_edge_keys(self, pp: np.ndarray, k: int) -> np.ndarray:
        return _edge_keys(pp, k)

    def match(
        self,
        pattern_pair: ArrayLike,
        pattern_colors: ArrayLike,
        *,
        induced: bool | None = None,
    ) -> np.ndarray:
        """Return every coloured embedding of the pattern in the target."""
        use_induced = self.induced if induced is None else bool(induced)
        pc = np.asarray(pattern_colors, dtype=np.int64).ravel()
        k = len(pc)
        pp = _as_pair(pattern_pair, k, "pattern_pair")
        row_dtype = np.int32 if self.n < (1 << 31) else np.int64
        empty = np.empty((0, k), dtype=row_dtype)
        if k == 0 or k > self.n or not _colors_fit(self.tc, pc):
            return empty

        if self.backend == "igraph":
            assert self._igraph_g is not None  # noqa: S101
            algo: Literal["lad", "vf2"] = (
                select_subgraph_algorithm(self.tc, pc)
                if self._algorithm_mode == "auto"
                else self.algorithm
            )
            out, honours = query_igraph(
                self._igraph_g,
                self._tc_list,
                build_igraph(k, pp),
                pc,
                algorithm=algo,
                induced=use_induced,
                lad_uniq=self._igraph_uniq,
                lad_groups=self._igraph_groups,
            )
        elif self.backend == "rustworkx":
            assert self._rx_g is not None  # noqa: S101
            out, honours = query_rustworkx(
                self._rx_g, build_rustworkx(pc, pp), k, induced=use_induced
            )
        elif self.backend == "networkx":
            out, honours = query_networkx(
                self._nx_g, build_networkx(pc, pp), k, induced=use_induced
            )
        else:  # rdkit
            assert self._rdmol is not None and self._rdkit_uniq is not None  # noqa: S101
            out, honours = query_rdkit(self._rdmol, self._rdkit_uniq, pc, pp)

        if len(out) == 0:
            return empty
        rows = np.asarray(out, dtype=np.int64).reshape(-1, k)
        if use_induced and not honours:
            keys = self._target_edge_keys
            if keys is None:
                with self._lock:
                    if self._target_edge_keys is None:
                        self._target_edge_keys = _edge_keys(self.tp, self.n)
                    keys = self._target_edge_keys
            rows = _induced_filter_with_keys(rows, keys, self.n, pp, k)
        if len(rows) == 0:
            return empty
        if len(rows) > 1:
            rows = rows[np.lexsort(rows.T[::-1])]
        return rows.astype(row_dtype, copy=False)


@dataclass(frozen=True, slots=True)
class _CatalogEntry:
    key: str
    pattern: Any
    igraph_g: Any
    pair: np.ndarray
    colors_cn: np.ndarray
    colors_z: np.ndarray
    sig_cn: MatchSignature
    sig_z: MatchSignature
    is_connected: bool
    diameter: int
    spatial_span: float
    rarest_z: int
    rarest_cn: int


class CatalogMatcher:
    """High-throughput matcher for matching many catalog patterns on a target.

    Prebuilds pattern igraphs, :class:`MatchSignature` filters, and an inverted
    index over required atomic numbers/colours.  During :meth:`match_target`,
    builds the shared local target subgraph and LAD domain tables once per
    query step, pushes ``must_intersect`` directly into LAD domain anchoring,
    and scopes disconnected co-adsorbate patterns with a shared
    :class:`~graphatoms.geometry.neighbors.MICKDTree`.
    """

    def __init__(
        self,
        patterns: dict[str, Any] | None = None,
        *,
        induced: bool = True,
    ) -> None:
        self.induced = bool(induced)
        self._entries: dict[str, _CatalogEntry] = {}
        self._by_z: dict[int, set[str]] = {}
        self._by_cn: dict[int, set[str]] = {}
        if patterns is not None:
            for k, pat in patterns.items():
                self.add(k, pat)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def keys(self) -> tuple[str, ...]:
        """Return registered pattern keys."""
        return tuple(self._entries)

    def add(self, key: str, pattern: Any) -> None:
        """Register or replace a catalog pattern (``Cluster``/``SysGraph``)."""
        if key in self._entries:
            self.remove(key)
        k = int(pattern.natoms)
        pp = _as_pair(pattern.P, k, "pattern_pair")
        ig = build_igraph(k, pp)
        cols_cn = np.asarray(pattern.node_colors, dtype=np.int64).ravel()
        cols_z = np.asarray(pattern.numbers, dtype=np.int64).ravel()
        sig_cn = MatchSignature.from_graph(pattern, only_number_color=False)
        sig_z = MatchSignature.from_graph(pattern, only_number_color=True)
        is_conn = bool(pattern.is_connected) if k > 0 else True
        if is_conn and k > 1 and len(pp) > 0:
            from graphatoms.system._match_dispatch import (
                _pattern_diameter_bound,
            )

            diam = _pattern_diameter_bound(pattern)
        else:
            diam = max(0, k - 1)

        span = 0.0
        pos = getattr(pattern, "positions", None)
        if pos is not None and k >= 2:
            pos_arr = np.asarray(pos, dtype=float).reshape(k, 3)
            raw_pbc = getattr(pattern, "pbc", None)
            raw_cell = getattr(pattern, "cell", None)
            if raw_pbc is not None and raw_cell is not None:
                pbc_a = np.asarray(raw_pbc, dtype=bool).reshape(3)
                cell_a = (
                    np.asarray(raw_cell.array, dtype=float)
                    if hasattr(raw_cell, "array")
                    else np.asarray(raw_cell, dtype=float)
                )
                if np.any(pbc_a & np.any(cell_a != 0.0, axis=1)):
                    from graphatoms.geometry.neighbors import displacements_mic

                    pos_arr = pos_arr[0] + displacements_mic(
                        pos_arr - pos_arr[0], cell_a, pbc_a
                    )
            diff = pos_arr[:, None, :] - pos_arr[None, :, :]
            span = float(np.max(np.linalg.norm(diff, axis=-1)))

        rarest_z = (
            min(sig_z.number_counts, key=lambda kv: (kv[1], kv[0]))[0]
            if sig_z.number_counts
            else -1
        )
        rarest_cn = (
            min(sig_cn.color_counts, key=lambda kv: (kv[1], kv[0]))[0]
            if sig_cn.color_counts
            else -1
        )
        entry = _CatalogEntry(
            key=key,
            pattern=pattern,
            igraph_g=ig,
            pair=pp,
            colors_cn=cols_cn,
            colors_z=cols_z,
            sig_cn=sig_cn,
            sig_z=sig_z,
            is_connected=is_conn,
            diameter=diam,
            spatial_span=span,
            rarest_z=rarest_z,
            rarest_cn=rarest_cn,
        )
        self._entries[key] = entry
        self._by_z.setdefault(rarest_z, set()).add(key)
        self._by_cn.setdefault(rarest_cn, set()).add(key)

    def remove(self, key: str) -> None:
        """Remove ``key`` from the catalog if present."""
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        bucket_z = self._by_z.get(entry.rarest_z)
        if bucket_z is not None:
            bucket_z.discard(key)
        bucket_cn = self._by_cn.get(entry.rarest_cn)
        if bucket_cn is not None:
            bucket_cn.discard(key)

    def _candidate_entries(
        self,
        target: Any,
        *,
        only_number_color: bool,
        relax_coordination: bool,
        use_itlee: bool,
    ) -> list[_CatalogEntry]:
        use_z_index = only_number_color or (use_itlee and relax_coordination)
        sig_z = MatchSignature.from_graph(target, only_number_color=True)
        sig_cn = (
            None
            if use_z_index
            else MatchSignature.from_graph(target, only_number_color=False)
        )
        if use_z_index:
            present = {z for z, _ in sig_z.number_counts}
            keys: set[str] = set()
            for z in present:
                keys.update(self._by_z.get(z, ()))
            if -1 in self._by_z:
                keys.update(self._by_z[-1])
            return [
                self._entries[k]
                for k in keys
                if sig_z.can_match(self._entries[k].sig_z)
            ]
        assert sig_cn is not None  # noqa: S101
        present_c = {c for c, _ in sig_cn.color_counts}
        keys_c: set[str] = set()
        for c in present_c:
            keys_c.update(self._by_cn.get(c, ()))
        if -1 in self._by_cn:
            keys_c.update(self._by_cn[-1])
        return [
            self._entries[k]
            for k in keys_c
            if sig_cn.can_match(self._entries[k].sig_cn)
        ]

    def match_target(
        self,
        target: Any,
        *,
        must_intersect: ArrayLike | None = None,
        changed_atoms: ArrayLike | None = None,
        nbr_hops: int | None = None,
        only_number_color: bool = False,
        induced: bool | None = None,
        use_itlee: bool = False,
        tolerance: float | None = None,
        other_tolerance: float | None = None,
        verify_exact: bool = True,
        relax_coordination: bool = True,
        allow_reflection: bool = False,
        return_metrics: bool = False,
        only_count: bool = False,
        unique_sites: bool = False,
        spatial_margin: float = 2.5,
    ) -> dict[str, Any]:
        """Match all registered catalog patterns against ``target``.

        Returns a dictionary ``{pattern_key: match_result}`` containing only
        patterns that matched at least one site.
        """
        from graphatoms.geometry.neighbors import MICKDTree, k_hop_neighbors
        from graphatoms.system._match_dispatch import (
            _dedup_metric_sites,
            _format_match_result,
            _restrict_target_sysgraph,
        )
        from graphatoms.system.graph import SysGraph
        from graphatoms.system.itlee_match import _filter_matches_by_itlee

        use_ind = self.induced if induced is None else bool(induced)
        cands = self._candidate_entries(
            target,
            only_number_color=only_number_color,
            relax_coordination=relax_coordination,
            use_itlee=use_itlee,
        )
        if not cands:
            return {}

        n_t = int(target.natoms)
        row_dtype = np.int32 if n_t < (1 << 31) else np.int64
        must_idxs: np.ndarray | None = None
        if must_intersect is not None:
            must_idxs = target.get_index(must_intersect, n_t)
            if must_idxs is None or must_idxs.size == 0:
                return {}
        chg_idxs: np.ndarray | None = None
        if changed_atoms is not None:
            chg_idxs = target.get_index(changed_atoms, n_t)
            if chg_idxs is None or chg_idxs.size == 0:
                return {}

        # Effective ITLEE delta.
        delta: float | None = None
        if use_itlee and tolerance is not None and float(tolerance) > 0.0:
            delta = (
                min(float(tolerance), float(other_tolerance))
                if other_tolerance is not None
                else float(tolerance)
            )

        # Cache shared local target subgraphs & LAD structures per query step.
        indptr, csr_idx = target._neighbor_csr()
        full_cn = np.asarray(target.node_colors, dtype=np.int64)
        full_z = np.asarray(target.numbers, dtype=np.int64)
        sub_cache: dict[
            tuple[str, int],
            tuple[
                np.ndarray,
                Any,
                Any,
                np.ndarray,
                np.ndarray,
                list[int],
                list[int],
                tuple[np.ndarray, list[np.ndarray]],
                tuple[np.ndarray, list[np.ndarray]],
                frozenset[int] | None,
            ],
        ] = {}
        mic_tree: MICKDTree | None = None

        def _get_scope(entry: _CatalogEntry):
            if chg_idxs is not None:
                rad = int(nbr_hops) if nbr_hops is not None else entry.diameter
                cache_key = ("chg", rad)
                if cache_key not in sub_cache:
                    idxs = (
                        chg_idxs
                        if rad == 0
                        else k_hop_neighbors(chg_idxs, rad, indptr, csr_idx)[0]
                    )
                    sub_cache[cache_key] = _build_scope(idxs)
                return sub_cache[cache_key]
            if must_idxs is not None:
                if entry.is_connected:
                    cache_key = ("hop", entry.diameter)
                    if cache_key not in sub_cache:
                        idxs = k_hop_neighbors(
                            must_idxs, entry.diameter, indptr, csr_idx
                        )[0]
                        sub_cache[cache_key] = _build_scope(idxs)
                    return sub_cache[cache_key]
                if not (use_itlee and delta is not None):
                    cache_key = ("full_must", 0)
                    if cache_key not in sub_cache:
                        idxs = np.arange(n_t, dtype=row_dtype)
                        sub_g = target.get_igraph()
                        tc_cn = full_cn
                        tc_z = full_z
                        lad_cn = build_igraph_lad_groups(tc_cn)
                        lad_z = build_igraph_lad_groups(tc_z)
                        must_local = frozenset(
                            int(x) for x in must_idxs.tolist()
                        )
                        sub_cache[cache_key] = (
                            idxs,
                            target,
                            sub_g,
                            tc_cn,
                            tc_z,
                            tc_cn.tolist(),
                            tc_z.tolist(),
                            lad_cn,
                            lad_z,
                            must_local,
                        )
                    return sub_cache[cache_key]
                # Disconnected co-adsorbate pattern under ITLEE: spatial MIC!
                nonlocal mic_tree
                sp_r = max(
                    entry.spatial_span + float(spatial_margin),
                    float(delta or 0.0) + 4.0,
                )
                r_bucket = int(np.ceil(sp_r))
                cache_key = ("spatial", r_bucket)
                if cache_key not in sub_cache:
                    max_sp = max(
                        (
                            e.spatial_span + float(spatial_margin)
                            for e in cands
                            if not e.is_connected
                        ),
                        default=float(r_bucket),
                    )
                    build_r = max(float(r_bucket), max_sp)
                    if mic_tree is None or mic_tree.cutoff < float(r_bucket):
                        is_per = bool(target.is_periodic)
                        mic_tree = MICKDTree(
                            np.asarray(target.positions, dtype=float),
                            cell=target.ase_cell.array if is_per else None,
                            pbc=target.ase_pbc if is_per else False,
                            cutoff=build_r,
                        )
                    _, hit_j, _ = mic_tree.query_points(
                        np.asarray(target.positions, dtype=float)[must_idxs],
                        cutoff=float(r_bucket),
                    )
                    idxs = np.unique(np.concatenate([must_idxs, hit_j]))
                    sub_cache[cache_key] = _build_scope(idxs)
                return sub_cache[cache_key]
            cache_key = ("full", 0)
            if cache_key not in sub_cache:
                idxs = np.arange(n_t, dtype=row_dtype)
                sub_g = target.get_igraph()
                tc_cn = full_cn
                tc_z = full_z
                lad_cn = build_igraph_lad_groups(tc_cn)
                lad_z = build_igraph_lad_groups(tc_z)
                sub_cache[cache_key] = (
                    idxs,
                    target,
                    sub_g,
                    tc_cn,
                    tc_z,
                    tc_cn.tolist(),
                    tc_z.tolist(),
                    lad_cn,
                    lad_z,
                    None,
                )
            return sub_cache[cache_key]

        def _build_scope(idxs_raw: np.ndarray):
            idxs = np.asarray(idxs_raw, dtype=row_dtype)
            sub_sys = _restrict_target_sysgraph(
                target, idxs, sysgraph_cls=SysGraph
            )
            sub_g = sub_sys.get_igraph()
            tc_cn = full_cn[idxs]
            tc_z = full_z[idxs]
            lad_cn = build_igraph_lad_groups(tc_cn)
            lad_z = build_igraph_lad_groups(tc_z)
            must_local: frozenset[int] | None = None
            if must_idxs is not None:
                m_set = set(must_idxs.tolist())
                must_local = frozenset(
                    i for i, g_id in enumerate(idxs.tolist()) if g_id in m_set
                )
            return (
                idxs,
                sub_sys,
                sub_g,
                tc_cn,
                tc_z,
                tc_cn.tolist(),
                tc_z.tolist(),
                lad_cn,
                lad_z,
                must_local,
            )

        results: dict[str, Any] = {}
        for entry in cands:
            (
                idxs,
                sub_sys,
                sub_g,
                tc_cn,
                tc_z,
                tc_cn_list,
                tc_z_list,
                lad_cn,
                lad_z,
                must_local,
            ) = _get_scope(entry)
            k = int(entry.pattern.natoms)
            if len(idxs) < k:
                continue

            def _run_pass(
                number_only: bool,
                *,
                _entry: _CatalogEntry = entry,
                _idxs: np.ndarray = idxs,
                _sub_sys: Any = sub_sys,
                _sub_g: Any = sub_g,
                _tc_cn: np.ndarray = tc_cn,
                _tc_z: np.ndarray = tc_z,
                _tc_cn_list: list[int] = tc_cn_list,
                _tc_z_list: list[int] = tc_z_list,
                _lad_cn: tuple[np.ndarray, list[np.ndarray]] = lad_cn,
                _lad_z: tuple[np.ndarray, list[np.ndarray]] = lad_z,
                _must_local: frozenset[int] | None = must_local,
                _k: int = k,
            ) -> np.ndarray:
                tc_cur = _tc_z if number_only else _tc_cn
                tc_list = _tc_z_list if number_only else _tc_cn_list
                pc_cur = _entry.colors_z if number_only else _entry.colors_cn
                if not _colors_fit(tc_cur, pc_cur):
                    return np.empty((0, _k), dtype=row_dtype)
                algo = select_subgraph_algorithm(
                    tc_cur,
                    pc_cur,
                    has_anchor_constraint=_must_local is not None,
                )
                uniq, groups = _lad_z if number_only else _lad_cn
                raw_out, honours_induced = query_igraph(
                    _sub_g,
                    tc_list,
                    _entry.igraph_g,
                    pc_cur,
                    algorithm=algo,
                    induced=use_ind,
                    lad_uniq=uniq if algo == "lad" else None,
                    lad_groups=groups if algo == "lad" else None,
                    must_local_set=_must_local if algo == "lad" else None,
                )
                if not raw_out:
                    return np.empty((0, _k), dtype=row_dtype)
                rows_loc = np.asarray(raw_out, dtype=np.int64).reshape(-1, _k)
                if use_ind and not honours_induced:
                    rows_loc = _induced_filter(
                        rows_loc,
                        _as_pair(_sub_sys.P, len(_idxs), "sub_pair"),
                        len(_idxs),
                        _entry.pair,
                    )
                    if len(rows_loc) == 0:
                        return np.empty((0, _k), dtype=row_dtype)
                rows_g = _idxs[rows_loc]
                if len(rows_g) > 1:
                    rows_g = rows_g[np.lexsort(rows_g.T[::-1])]
                return rows_g.astype(row_dtype, copy=False)

            if not use_itlee or delta is None:
                rows_g = _run_pass(only_number_color)
                if len(rows_g) == 0:
                    continue
                if use_itlee and return_metrics:
                    if unique_sites:
                        from graphatoms.system.bonds import (
                            deduplicate_match_sites,
                        )

                        rows_g = deduplicate_match_sites(rows_g)
                    results[entry.key] = [
                        (r.copy(), float("nan")) for r in rows_g
                    ]
                else:
                    formatted = _format_match_result(
                        rows_g,
                        natoms=n_t,
                        n_pattern=k,
                        only_count=only_count,
                        unique_sites=unique_sites,
                        return_match_target=False,
                    )
                    if formatted is not None:
                        results[entry.key] = formatted
                continue

            passes: list[tuple[bool, bool]] = [(True, only_number_color)]
            if (not only_number_color) and relax_coordination:
                passes.append((False, True))
            metrics: list[tuple[np.ndarray, float]] = []
            for is_exact, num_only in passes:
                rows_g = _run_pass(num_only)
                if len(rows_g) == 0:
                    continue
                if (not is_exact) or verify_exact:
                    metrics = _filter_matches_by_itlee(
                        entry.pattern,
                        target,
                        rows_g,
                        delta,
                        allow_reflection=allow_reflection,
                        keep_all=False,
                    )
                elif return_metrics:
                    metrics = _filter_matches_by_itlee(
                        entry.pattern,
                        target,
                        rows_g,
                        delta,
                        allow_reflection=allow_reflection,
                        keep_all=True,
                    )
                else:
                    metrics = [(r.copy(), float("nan")) for r in rows_g]
                if metrics:
                    break
            if not metrics:
                continue
            if unique_sites:
                metrics = _dedup_metric_sites(metrics)
            if return_metrics:
                results[entry.key] = metrics
            else:
                rows_m = np.asarray(
                    [m for m, _ in metrics], dtype=row_dtype
                ).reshape(-1, k)
                formatted = _format_match_result(
                    rows_m,
                    natoms=n_t,
                    n_pattern=k,
                    only_count=only_count,
                    unique_sites=False,
                    return_match_target=False,
                )
                if formatted is not None:
                    results[entry.key] = formatted
        return results


__all_internal__ = (_iter_edges,)
