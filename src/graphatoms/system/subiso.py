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


__all_internal__ = (_iter_edges,)
