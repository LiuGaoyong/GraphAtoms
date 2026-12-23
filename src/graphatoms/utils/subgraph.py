from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import array_api_extra as xpx

from graphatoms.arrayapi import get_namespace

if TYPE_CHECKING:
    from graphatoms.arrayapi.typing import Array, ArrayNamespace

__all__ = ["index_to_mask", "map_index", "maybe_num_nodes", "subgraph"]


def maybe_num_nodes(edge_index: Array, num_nodes: int | None = None) -> int:
    """Return ``num_nodes`` or infer it as ``max(edge_index) + 1``."""
    if num_nodes is not None:
        return num_nodes
    if 0 in edge_index.shape:
        return 0
    xp: ArrayNamespace = get_namespace(edge_index)
    return int(xp.max(edge_index)) + 1


def index_to_mask(index: Array, size: int) -> Array:
    """Return a boolean mask of length ``size`` that is True at ``index``."""
    xp: ArrayNamespace = get_namespace(index)
    if index.shape[0] and int(xp.min(index)) < 0:
        raise ValueError("Index values must be non-negative.")
    mask = xp.zeros((size,), dtype=xp.bool)
    return xpx.at(mask, index).set(True)  # type: ignore


def map_index(
    src: Array,
    index: Array,
    max_index: int | Array | None = None,
    inclusive: bool = False,
) -> tuple[Array, Array | None]:
    r"""Map indices in :obj:`src` to their position in :obj:`index`.

    Indices must be strictly non-negative integers.

    This implementation uses only Array API standard functions, making it
    backend-agnostic (NumPy, PyTorch, JAX, CuPy, etc.).

    Args:
        src (Array): The source integer array to map.
        index (Array): The integer index array that denotes the new mapping.
        max_index (int, optional): The maximum index value.
            (default :obj:`None`)
        inclusive (bool, optional): If set to :obj:`True`, it is assumed that
            every entry in :obj:`src` has a valid entry in :obj:`index`.
            Can speed-up computation. (default :obj:`False`)

    Returns:
        Tuple of ``(mapped_indices, valid_mask_or_None)``.
    """
    xp: ArrayNamespace = get_namespace(src, index)

    # 1. Strict integer type checks (reject float, complex, and bool).
    if not xp.isdtype(src.dtype, "integral"):
        raise ValueError(f"Expected 'src' to be an index (got '{src.dtype}')")
    if not xp.isdtype(index.dtype, "integral"):
        raise ValueError(
            f"Expected 'index' to be an index (got '{index.dtype}')"
        )
    if src.shape[0] and int(xp.min(src)) < 0:
        raise ValueError("Expected non-negative values in 'src'.")
    if index.shape[0] and int(xp.min(index)) < 0:
        raise ValueError("Expected non-negative values in 'index'.")

    # 2. Determine table size using signed int64 so -1 never overflows uint8.
    max_src = int(xp.max(src)) if src.shape[0] else 0
    max_idx = int(xp.max(index)) if index.shape[0] else 0
    if max_index is None:
        table_max = max(max_src, max_idx)
    else:
        table_max = int(max_index)
        if table_max < max_idx:
            raise ValueError(
                f"max_index ({table_max}) is smaller than "
                f"max(index) ({max_idx})."
            )
    effective_max = max(table_max, max_src)

    # 3. Build lookup table via direct indexing (hash-map style).
    assoc: Array = xp.full((effective_max + 1,), -1, dtype=xp.int64)
    if index.shape[0]:
        assoc = xpx.at(assoc, index).set(  # type: ignore[arg-type]
            xp.arange(index.shape[0], dtype=xp.int64)  # type: ignore
        )  # type: ignore[assignment]

    # 4. Map src indices (values > table_max stay -1).
    out = assoc[src]

    # 5. Handle inclusive flag and mask. Avoid silent integer narrowing
    # overflow when src has a narrow integer dtype (e.g. int8) and mapped
    # indices exceed its maximum representable value.
    target_dtype = src.dtype
    try:
        info = xp.iinfo(src.dtype)
        idx_len = index.shape[0]
        if idx_len is not None and int(idx_len) > int(info.max):
            target_dtype = xp.int64
    except (ValueError, TypeError):
        pass

    if inclusive:
        if xp.any(out == -1):
            raise ValueError(
                "Found invalid entries in 'src' that do not have "
                "a corresponding entry in 'index'. Set `inclusive=False` "
                "to ignore these entries."
            )
        return xp.astype(out, target_dtype), None
    mask = out != -1
    return xp.astype(out[mask], target_dtype), mask


def subgraph(
    subset: Array | list[int],
    edge_index: Array,
    edge_attr: Array | None = None,
    relabel_nodes: bool = False,
    num_nodes: int | None = None,
    *,
    return_edge_mask: bool = False,
    edge_layout: Literal["2xE", "Ex2"] | None = None,
) -> tuple[Array, Array | None, Array | None]:
    r"""Return the induced subgraph of the nodes in :obj:`subset`.

    The subgraph is taken from :obj:`(edge_index, edge_attr)`.

    Args:
        subset: Nodes to keep (integer indices or boolean mask).
        edge_index: Edge indices of shape ``(2, E)`` or ``(E, 2)``. The result
            preserves the input layout.
        edge_attr: Optional per-edge features aligned along the edge axis.
        relabel_nodes: If ``True``, relabel kept nodes to consecutive
            ``0..k-1`` indices.
        num_nodes: Optional total node count (inferred if omitted).
        return_edge_mask: If ``True``, return the boolean edge mask as the
            third element of the tuple; otherwise the third element is ``None``.
        edge_layout: Explicit ``"2xE"`` or ``"Ex2"`` layout. Required when
            ``edge_index.shape == (2, 2)``.

    Returns:
        3-tuple ``(edge_index, edge_attr, edge_mask)``.
    """
    xp: ArrayNamespace = get_namespace(edge_index)
    shape = tuple(edge_index.shape)
    if len(shape) != 2 or 2 not in shape:
        raise ValueError(f"edge_index must be (2, E) or (E, 2), got {shape}.")
    if edge_layout is None:
        if shape == (2, 2):
            raise ValueError(
                "edge_index has shape (2, 2), so its layout is ambiguous; "
                'pass edge_layout="2xE" or edge_layout="Ex2".'
            )
        edge_layout = "2xE" if shape[0] == 2 else "Ex2"
    elif edge_layout == "2xE":
        if shape[0] != 2:
            raise ValueError(
                f"edge_layout='2xE' requires shape (2, E), got {shape}."
            )
    elif edge_layout == "Ex2":
        if shape[1] != 2:
            raise ValueError(
                f"edge_layout='Ex2' requires shape (E, 2), got {shape}."
            )
    else:
        raise ValueError(f"Unknown edge_layout {edge_layout!r}.")
    _CONVERT = edge_layout == "Ex2"
    if _CONVERT:
        edge_index = edge_index.T

    n_edges = edge_index.shape[1]
    if n_edges is None:
        raise ValueError("edge_index must have a known edge count.")
    if edge_attr is not None and edge_attr.shape[0] != n_edges:
        raise ValueError(
            f"edge_attr length ({edge_attr.shape[0]}) does not match "
            f"number of edges ({n_edges})."
        )

    if isinstance(subset, list | tuple):
        if len(subset) > 0 and all(
            isinstance(x, bool) or type(x).__name__ == "bool_" for x in subset
        ):
            subset = xp.asarray(subset, dtype=xp.bool)
        else:
            subset = xp.asarray(subset, dtype=xp.int64)

    if n_edges == 0:
        empty_attr = edge_attr[:0] if edge_attr is not None else None
        out_edges = edge_index.T if _CONVERT else edge_index
        if return_edge_mask:
            empty_mask = xp.zeros((0,), dtype=xp.bool)
            return out_edges, empty_attr, empty_mask  # type: ignore
        return out_edges, empty_attr, None

    if subset.dtype != xp.bool:  # type: ignore
        if subset.shape[0] and int(xp.min(subset)) < 0:  # type: ignore[union-attr,arg-type]
            raise ValueError("subset node indices must be non-negative.")
        inferred = maybe_num_nodes(edge_index, num_nodes)
        if num_nodes is None and subset.shape[0]:  # type: ignore[union-attr]
            inferred = max(inferred, int(xp.max(subset)) + 1)  # type: ignore[arg-type]
        num_nodes = inferred
        node_mask = index_to_mask(subset, size=num_nodes)  # type: ignore
        # Deduplicate subset in order so relabeling produces contiguous 0..k-1.
        if relabel_nodes and subset.shape[0] > 1:  # type: ignore[union-attr]
            seen: dict[int, None] = {}
            for i in range(int(subset.shape[0])):  # type: ignore[union-attr]
                seen.setdefault(int(subset[i]), None)  # type: ignore[index]
            subset = xp.asarray(list(seen.keys()), dtype=subset.dtype)  # type: ignore[union-attr]
    else:
        if num_nodes is not None and int(subset.shape[0]) != num_nodes:  # type: ignore[union-attr]
            raise ValueError(
                f"Boolean subset length ({subset.shape[0]}) does not match "  # type: ignore[union-attr]
                f"num_nodes ({num_nodes})."
            )
        num_nodes = subset.shape[0]  # type: ignore
        node_mask = subset
        subset = xp.where(node_mask)[0]  # type: ignore

    edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    edge_index = edge_index[:, edge_mask]
    edge_attr = edge_attr[edge_mask] if edge_attr is not None else None

    if relabel_nodes:
        edge_index_flat, _ = map_index(
            xp.reshape(edge_index, (-1,)),
            subset,  # type: ignore
            max_index=num_nodes,
            inclusive=True,
        )
        edge_index = xp.reshape(edge_index_flat, (2, -1))

    if _CONVERT:
        edge_index = edge_index.T
    if return_edge_mask:
        return edge_index, edge_attr, edge_mask  # type: ignore
    return edge_index, edge_attr, None
