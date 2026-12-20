"""Zero-Pydantic pure-array canonical hashing and WL kernels.

Kept free of Pydantic, ASE and SciPy imports so lightweight entry points such
as :mod:`graphatoms.system.local_key` can import canonicalization helpers with
minimal startup latency and resident memory.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from igraph import Graph as IGraph

__all__ = [
    "_hash_canonical_form",
    "_hash_text",
    "_iter_edges",
    "canonical_key",
    "canonical_key_from_arrays",
    "canonical_key_nauty",
    "canonical_key_sparse",
    "distance_signature_from_arrays",
    "wl_hashes_from_arrays",
]

_ZERO_BLOCK = bytes(1 << 20)


def _iter_edges(pair: np.ndarray, step: int = 8192):
    """Yield ``(u, v)`` integer edge pairs in small chunks for ``igraph``."""
    for start in range(0, len(pair), step):
        sl = pair[start : start + step]
        yield from zip(sl[:, 0].tolist(), sl[:, 1].tolist(), strict=True)


def _hash_text(value: str) -> str:
    """BLAKE2b-128 hex digest with the ``GraphAtoms`` personalisation tag."""
    return hashlib.blake2b(
        value.encode("utf-8"),
        digest_size=16,
        person=b"GraphAtoms",
    ).hexdigest()


def _hash_canonical_form(edges: np.ndarray, n: int, colors: np.ndarray) -> str:
    """Hash a canonically labelled graph and its permuted colours."""
    nbits = n * (n - 1) // 2
    nbytes = (nbits + 7) // 8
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
    if nbytes:
        block = 1 << 20
        buf = np.zeros(block, dtype=np.uint8)
        view = memoryview(buf)
        zero_view = memoryview(_ZERO_BLOCK)
        bounds = np.searchsorted(pos, np.arange(0, nbytes + block, block))
        for k, b0 in enumerate(range(0, nbytes, block)):
            length = min(block, nbytes - b0)
            b_start = int(bounds[k])
            b_end = int(bounds[k + 1])
            if b_start == b_end:
                h.update(zero_view[:length])
            else:
                rel = pos[b_start:b_end] - b0
                buf[rel] = val[b_start:b_end]
                h.update(view[:length])
                buf[rel] = 0
    h.update(np.asarray(colors, dtype=int).tobytes())
    return h.hexdigest()


def canonical_key(
    g: IGraph,
    colors: list[int] | np.ndarray,
    *,
    edges: np.ndarray | None = None,
) -> str:
    """BLISS canonical key of a vertex-coloured graph."""
    color_arr = np.asarray(colors)
    perm = np.asarray(g.canonical_permutation(color=color_arr), dtype=np.int64)
    n = g.vcount()
    if edges is None:
        raw_edges = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    else:
        raw_edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if raw_edges.size:
        inv_perm = np.empty(n, dtype=np.int64)
        inv_perm[perm] = np.arange(n, dtype=np.int64)
        canon_edges = inv_perm[raw_edges]
    else:
        canon_edges = np.empty((0, 2), dtype=np.int64)
    return _hash_canonical_form(canon_edges, n, color_arr[perm])


def canonical_key_sparse(
    g: IGraph,
    colors: list[int] | np.ndarray,
    *,
    edges: np.ndarray | None = None,
) -> str:
    """O(E log E) BLISS canonical key hashed from the sorted canonical edges."""
    color_arr = np.asarray(colors)
    perm = np.asarray(g.canonical_permutation(color=color_arr), dtype=np.int64)
    n = g.vcount()
    if edges is None:
        raw_edges = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    else:
        raw_edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)
    if raw_edges.size:
        canon_edges = inv_perm[raw_edges]
        lo = np.minimum(canon_edges[:, 0], canon_edges[:, 1])
        hi = np.maximum(canon_edges[:, 0], canon_edges[:, 1])
        if n < (1 << 31):
            packed = (lo << 32) | hi
            packed.sort()
            canon_edges = np.column_stack([packed >> 32, packed & 0xFFFFFFFF])
        else:
            canon_edges = np.column_stack([lo, hi])
            order = np.lexsort((canon_edges[:, 1], canon_edges[:, 0]))
            canon_edges = canon_edges[order]
    else:
        canon_edges = np.empty((0, 2), dtype=np.int64)
    h = hashlib.blake2b(digest_size=16, person=b"GraphAtoms-v2")
    h.update(struct.pack("<Q", n))
    h.update(np.asarray(color_arr[perm], dtype="<i8").tobytes())
    h.update(canon_edges.astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def canonical_key_nauty(
    n: int, pair: np.ndarray, colors: list[int] | np.ndarray
) -> str:
    """Nauty canonical key of a vertex-coloured graph (needs ``pynauty``)."""
    try:
        import pynauty  # type: ignore[import-not-found]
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
    pos = np.empty(n, dtype=np.int64)
    pos[lab] = np.arange(n)
    return _hash_canonical_form(pos[p], n, c[lab])


def wl_hashes_from_arrays(
    numbers: np.ndarray,
    pair: np.ndarray | None,
    *,
    hash_depth: int = 3,
    atomcolor: Sequence[str | int] | np.ndarray | None = None,
) -> list[str]:
    """Compute per-atom Weisfeiler-Lehman hashes directly from NumPy arrays.

    Matches :meth:`BondGraph.get_weisfeiler_lehman_hashes` bit-for-bit without
    constructing a Pydantic model or an ``igraph.Graph``.
    """
    nums = np.asarray(numbers, dtype=np.int64).ravel()
    n = len(nums)
    if n == 0:
        return []
    edges = (
        np.empty((0, 2), dtype=np.int64)
        if pair is None or np.asarray(pair).size == 0
        else np.asarray(pair, dtype=np.int64).reshape(-1, 2)
    )
    if atomcolor is None:
        cn = (
            np.bincount(edges.ravel(), minlength=n)
            if edges.size
            else np.zeros(n, dtype=np.int64)
        )
        labels = [
            f"{z}-{c}-" for z, c in zip(nums.tolist(), cn.tolist(), strict=True)
        ]
    else:
        col_list = (
            atomcolor.tolist()
            if isinstance(atomcolor, np.ndarray)
            else list(atomcolor)
        )
        if len(col_list) != n:
            raise ValueError(
                f"atomcolor length {len(col_list)} != natoms ({n})."
            )
        labels = [str(c) for c in col_list]

    if hash_depth <= 0 or edges.size == 0:
        return [_hash_text(s) for s in labels]

    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges.tolist():
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    for _ in range(int(hash_depth)):
        labels = [
            _hash_text(labels[u] + "".join(sorted(labels[v] for v in adj[u])))
            for u in range(n)
        ]
    return labels


def distance_signature_from_arrays(
    numbers: np.ndarray,
    cn: np.ndarray,
    pair: np.ndarray,
    distance: np.ndarray,
    distance_digits: int = 2,
) -> str:
    """Pure-array bond-length signature byte-identical to ``SysGraph``."""
    if not isinstance(distance_digits, int) or isinstance(
        distance_digits, bool
    ):
        raise ValueError("`distance_digits` must be an integer.")
    if distance_digits < 0:
        raise ValueError(
            f"`distance_digits` must be non-negative, got {distance_digits}."
        )
    nums = np.asarray(numbers, dtype=np.int64).ravel()
    cn_arr = np.asarray(cn, dtype=np.int64).ravel()
    n = len(nums)
    colour_list = [
        f"{z}-{c}-" for z, c in zip(nums.tolist(), cn_arr.tolist(), strict=True)
    ]
    edges = np.asarray(pair, dtype=np.int32).reshape(-1, 2)
    if len(edges) == 0:
        lines = [f"{col}#" for col in colour_list]
        return _hash_text("\n".join(sorted(lines)))

    quantized = np.round(
        np.asarray(distance, dtype=np.float64).ravel(), distance_digits
    )
    uniq_cols = sorted(set(colour_list))
    scale = 10**distance_digits
    q_min = float(quantized.min())
    q_max = float(quantized.max())
    use_fast_int = (
        distance_digits <= 6
        and len(uniq_cols) < 65_536
        and q_min >= 0.0
        and not bool(np.any(np.signbit(quantized)))
        and q_max * scale < (1 << 32)
        and q_max
        < 10 ** (8 - (distance_digits + 1 if distance_digits > 0 else 0))
    )
    i = edges[:, 0]
    j = edges[:, 1]
    if use_fast_int:
        col_to_rank = {c: idx for idx, c in enumerate(uniq_cols)}
        rank = np.fromiter(
            (col_to_rank[c] for c in colour_list),
            dtype=np.int32,
            count=n,
        )
        ri = rank[i]
        rj = rank[j]
        lo_r = np.minimum(ri, rj).astype(np.int64)
        hi_r = np.maximum(ri, rj).astype(np.int64)
        q_int = np.rint(quantized * scale).astype(np.int64)
        bkey = (lo_r << 48) | (hi_r << 32) | q_int
        uniq_bkeys = np.unique(bkey)
        fmt = f"{{}}~{{}}:{{:08.{distance_digits}f}}"
        u_lo = (uniq_bkeys >> 48).tolist()
        u_hi = ((uniq_bkeys >> 32) & 0xFFFF).tolist()
        u_q = (uniq_bkeys & 0xFFFFFFFF).tolist()
        inv_scale = 1.0 / scale
        uniq_texts = [
            fmt.format(uniq_cols[a], uniq_cols[b], q * inv_scale)
            for a, b, q in zip(u_lo, u_hi, u_q, strict=True)
        ]
        text_order = sorted(range(len(uniq_texts)), key=uniq_texts.__getitem__)
        text_rank_of_uniq = np.empty(len(uniq_texts), dtype=np.int32)
        for new_r, old_r in enumerate(text_order):
            text_rank_of_uniq[old_r] = new_r
        sorted_texts = [uniq_texts[old_r] for old_r in text_order]
        bond_rank = text_rank_of_uniq[np.searchsorted(uniq_bkeys, bkey)]

        owner = np.concatenate([i, j])
        ranks_all = np.concatenate([bond_rank, bond_rank])
        order = np.lexsort((ranks_all, owner))
        owner = owner[order]
        ranks_all = ranks_all[order]
        bounds = np.searchsorted(owner, np.arange(n + 1, dtype=np.int32))
        line_counts: dict[str, int] = {}
        block = 4096
        for a0 in range(0, n, block):
            a1 = min(a0 + block, n)
            p0 = int(bounds[a0])
            p1 = int(bounds[a1])
            b_blk = bounds[a0 : a1 + 1].tolist()
            r_blk = ranks_all[p0:p1].tolist()
            for local_k in range(a1 - a0):
                k = a0 + local_k
                s0 = b_blk[local_k] - p0
                s1 = b_blk[local_k + 1] - p0
                line = f"{colour_list[k]}#" + "|".join(
                    sorted_texts[r] for r in r_blk[s0:s1]
                )
                line_counts[line] = line_counts.get(line, 0) + 1
        h = hashlib.blake2b(digest_size=16, person=b"GraphAtoms")
        first_line = True
        for line in sorted(line_counts):
            payload = line.encode("utf-8")
            cnt = line_counts[line]
            if first_line:
                h.update(payload)
                first_line = False
                cnt -= 1
            if cnt:
                nl_payload = b"\n" + payload
                for _ in range(cnt):
                    h.update(nl_payload)
        return h.hexdigest()

    colour = np.asarray(colour_list, dtype=str)
    ci, cj = colour[i], colour[j]
    swap = ci > cj
    lo, hi = np.where(swap, cj, ci), np.where(swap, ci, cj)
    dist = np.char.mod(f"%08.{distance_digits}f", quantized)
    text = np.char.add(np.char.add(np.char.add(lo, "~"), hi), ":")
    text = np.char.add(text, dist).astype(object)
    owner = np.concatenate([i, j])
    texts = np.concatenate([text, text])
    order = np.lexsort((texts, owner))
    owner, texts = owner[order], texts[order]
    bounds = np.searchsorted(owner, np.arange(n + 1))
    lines = [
        f"{colour[k]}#" + "|".join(texts[bounds[k] : bounds[k + 1]])
        for k in range(n)
    ]
    return _hash_text("\n".join(sorted(lines)))


def canonical_key_from_arrays(
    numbers: np.ndarray,
    pair: np.ndarray | None,
    *,
    coordination: np.ndarray | None = None,
    method: Literal[
        "bliss", "bliss_sparse", "nauty", "weisfeiler_lehman"
    ] = "bliss",
    distances: np.ndarray | None = None,
    distance_digits: int | None = None,
) -> str:
    """Compute a canonical graph key directly from NumPy arrays.

    Produces a digest byte-identical to :meth:`SysGraph.get_canonical_key`
    without constructing a Pydantic model.
    """
    nums = np.asarray(numbers, dtype=np.int64).ravel()
    n = len(nums)
    edges = (
        np.empty((0, 2), dtype=np.int32)
        if pair is None or np.asarray(pair).size == 0
        else np.asarray(pair, dtype=np.int32).reshape(-1, 2)
    )
    if coordination is None:
        cn = (
            np.bincount(edges.ravel(), minlength=n).astype(np.int64)
            if edges.size
            else np.zeros(n, dtype=np.int64)
        )
    else:
        cn = np.asarray(coordination, dtype=np.int64).ravel()
        if len(cn) != n:
            raise ValueError(f"coordination length {len(cn)} != natoms ({n}).")
    colors = cn * 200 + nums

    if method == "weisfeiler_lehman":
        if distance_digits is not None:
            raise ValueError(
                "distance_digits with method='weisfeiler_lehman' requires "
                "SysGraph.get_canonical_key."
            )
        labels = wl_hashes_from_arrays(nums, edges, hash_depth=3)
        return _hash_text(",".join(sorted(labels)))

    if method in ("bliss", "bliss_sparse"):
        from igraph import Graph as IGraph

        g = IGraph(n=n, edges=_iter_edges(edges), directed=False)
        base = (
            canonical_key(g, colors, edges=edges)
            if method == "bliss"
            else canonical_key_sparse(g, colors, edges=edges)
        )
    elif method == "nauty":
        base = canonical_key_nauty(n, edges, colors)
    else:
        raise ValueError(f"Unknown method for canonical key: {method!r}")

    if distance_digits is None:
        return base
    if distances is None:
        raise ValueError("`distances` is required when `distance_digits` set.")
    sig = distance_signature_from_arrays(
        nums, cn, edges, distances, distance_digits=distance_digits
    )
    return _hash_text(base + sig)
