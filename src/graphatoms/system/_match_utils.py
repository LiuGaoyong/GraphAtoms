"""Subgraph match wrappers, site counting, deduplication, and sparse layouts."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import sparse as sp

from graphatoms.system.subiso import (
    Algorithm,
    Backend,
    subgraph_isomorphisms,
)

if TYPE_CHECKING:
    from graphatoms.system.bonds import BondGraph

__all__ = [
    "count_distinct_sites",
    "count_match_sites",
    "deduplicate_match_sites",
    "match",
    "match_rows_to_sparse",
    "matchmode2nmatch",
    "subgraph_isomorphisms_between",
]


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
    pattern4match: BondGraph,
    algorithm: Algorithm = "lad",
    return_match_target: bool | Literal["sparse"] = False,
    only_number_color: bool = False,
    only_count: bool = False,
    *,
    backend: Backend = "igraph",
    induced: bool = True,
    unique_sites: bool = False,
    _expected_cls: type[Any] | None = None,
) -> int | np.ndarray | sp.csr_array | None:
    """Match two BondGraphs by coloured subgraph isomorphism."""
    msg = "The `{:s}` must be a `BondGraph` instance."
    if _expected_cls is not None:
        if not isinstance(pattern, _expected_cls):
            raise TypeError(msg.format("pattern"))
        if not isinstance(pattern4match, _expected_cls):
            raise TypeError(msg.format("pattern4match"))
    else:
        for name, obj in (
            ("pattern", pattern),
            ("pattern4match", pattern4match),
        ):
            if not (
                hasattr(obj, "P")
                and hasattr(obj, "node_colors")
                and hasattr(obj, "natoms")
            ):
                raise TypeError(msg.format(name))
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
    """Keep the first representative row for each unordered target-atom set."""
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
    """Convert compact ``(N_match, n_pattern)`` rows to a sparse target CSR."""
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
    """Return the number of distinct target-atom sets in compact matches."""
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
    """Return legacy per-column match count (prefer ``count_match_sites``)."""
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
