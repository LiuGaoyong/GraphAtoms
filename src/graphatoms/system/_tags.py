"""Atom tags, gas mixin, and periodic cluster unwrapping helpers."""

from __future__ import annotations

from abc import abstractmethod
from collections import deque
from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Self, override

import numpy as np
from ase.geometry import find_mic
from pydantic import Field, model_validator
from scipy import sparse as sp

from graphatoms.base import NDArray, OurFrozenModel, numpy_validator

if TYPE_CHECKING:
    from graphatoms.system.graph import SysGraph

__all__ = [
    "_DEFAULT_PARSE_BONDS",
    "AtomTag",
    "GasMixin",
    "_build_symmetric_csr",
    "_unwrap_periodic_cluster_positions",
]

_DEFAULT_PARSE_BONDS: Mapping[str, Any] = MappingProxyType({"method": "raw"})


class GasMixin(OurFrozenModel):
    """Marks a gas-phase species through its sticking coefficient."""

    sticking: float | None = Field(default=None, ge=0.0, le=1.0, strict=True)

    @property
    def is_gas(self) -> bool:
        return self.sticking is not None

    @override
    def _string(self) -> str:
        return "GAS" if self.is_gas else ""


class AtomTag(OurFrozenModel):
    """Per-atom boolean tags (adsorbate, outer, core, fixed)."""

    is_adsorbate: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_outer: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_core: Annotated[NDArray, numpy_validator(bool)] | None = None
    is_fix: Annotated[NDArray, numpy_validator(bool)] | None = None

    @model_validator(mode="after")
    def __check_atoms(self) -> Self:
        for k in AtomTag.__pydantic_fields__:
            v = getattr(self, k, None)
            if v is not None and len(v) != self.natoms:
                raise ValueError(
                    f"Invalid shape for `{k}`: Len({k})="
                    f"{len(v)} but natoms={self.natoms}."
                )
        if self.is_core is not None and self.is_fix is not None:
            both = np.intersect1d(self.idx_core, self.idx_fix)
            if both.size:
                raise ValueError(
                    "Core atoms cannot be fixed, but atoms "
                    f"{both.tolist()} are in both `is_core` and `is_fix`."
                )
        if self.natoms and self.nfix == self.natoms:
            raise ValueError("All atoms are fixed.")
        return self

    @cached_property
    def idx_core(self) -> np.ndarray:
        arr = (
            np.empty(0, dtype=int)
            if self.is_core is None
            else np.unique(np.where(self.is_core))
        )
        arr.setflags(write=False)
        return arr

    @cached_property
    def idx_fix(self) -> np.ndarray:
        arr = (
            np.empty(0, dtype=int)
            if self.is_fix is None
            else np.unique(np.where(self.is_fix))
        )
        arr.setflags(write=False)
        return arr

    @cached_property
    def idx_outer(self) -> np.ndarray:
        arr = (
            np.empty(0, dtype=int)
            if self.is_outer is None
            else np.unique(np.where(self.is_outer))
        )
        arr.setflags(write=False)
        return arr

    @cached_property
    def idx_adsorbate(self) -> np.ndarray:
        arr = (
            np.empty(0, dtype=int)
            if self.is_adsorbate is None
            else np.unique(np.where(self.is_adsorbate))
        )
        arr.setflags(write=False)
        return arr

    @override
    def _string(self) -> str:
        return ",".join(
            [
                f"#C={self.ncore}",
                f"#F={self.nfix}",
                f"#A={len(self.idx_adsorbate)}",
                f"#O={len(self.idx_outer)}",
            ]
        )

    @cached_property
    @abstractmethod
    def natoms(self) -> int: ...

    @property
    def nfix(self) -> int:
        return len(self.idx_fix)

    @property
    def ncore(self) -> int:
        return len(self.idx_core)

    @property
    def nmoved(self) -> int:
        return self.natoms - self.nfix


def _build_symmetric_csr(pair: np.ndarray, n: int) -> sp.csr_array:
    """Build a canonical symmetric boolean CSR adjacency array."""
    if pair.size:
        p_u = pair[:, 0]
        p_v = pair[:, 1]
        rows = np.concatenate([p_u, p_v])
        cols = np.concatenate([p_v, p_u])
        sym = sp.csr_array(
            (np.ones(len(rows), dtype=bool), (rows, cols)),
            shape=(n, n),
        )
        sym.sum_duplicates()
        sym.sort_indices()
        return sym
    return sp.csr_array((n, n), dtype=bool)


def _unwrap_component(
    root: int,
    raw: np.ndarray,
    out: np.ndarray,
    visited: np.ndarray,
    adj: list[list[int]],
    cell: Any,
    pbc: np.ndarray,
) -> list[int]:
    """Unwrap one connected component along its bond spanning tree via MIC."""
    visited[root] = True
    out[root] = raw[root]
    members = [root]
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            delta, _ = find_mic(
                raw[v] - raw[u],
                cell,
                pbc=pbc,  # type: ignore[arg-type]
            )
            out[v] = out[u] + delta
            members.append(v)
            queue.append(v)
    return members


def _unwrap_periodic_cluster_positions(obj: SysGraph) -> np.ndarray:
    """Unwrap a local periodic cluster into one contiguous point cloud.

    Connected components are unwrapped along the bond graph with the minimum
    image convention.  When ``is_core`` is present, the core atoms are first
    MIC-unwrapped around ``core_idx[0]`` before computing the reference core
    centroid so a core straddling a periodic cell boundary never produces a
    misplaced mid-box reference point.
    """
    raw = np.asarray(obj.positions, dtype=float)
    if not obj.is_periodic or obj.natoms == 0:
        return raw
    n = obj.natoms
    cell = obj.ase_cell
    pbc = obj.ase_pbc
    out = raw.copy()
    visited = np.zeros(n, dtype=bool)
    adj: list[list[int]] = [[] for _ in range(n)]
    if obj.pair is not None and len(obj.pair):
        for u, v in obj.pair.tolist():
            adj[int(u)].append(int(v))
            adj[int(v)].append(int(u))

    if obj.is_core is not None and obj.ncore > 0:
        core_idx = np.flatnonzero(obj.is_core)
        first_core = int(core_idx[0])
        _unwrap_component(first_core, raw, out, visited, adj, cell, pbc)
        anchor = out[first_core]
        core_unwrapped = np.empty((len(core_idx), 3), dtype=float)
        for k, ci in enumerate(core_idx.tolist()):
            if visited[ci]:
                core_unwrapped[k] = out[ci]
            else:
                delta, _ = find_mic(
                    raw[ci] - anchor,
                    cell,
                    pbc=pbc,  # type: ignore[arg-type]
                )
                core_unwrapped[k] = anchor + delta
        ref_pt = core_unwrapped.mean(axis=0)
        roots = core_idx.tolist() + list(range(n))
        for root in roots:
            if visited[root]:
                continue
            members = _unwrap_component(root, raw, out, visited, adj, cell, pbc)
            centroid = out[members].mean(axis=0)
            diff, _ = find_mic(
                centroid - ref_pt,
                cell,
                pbc=pbc,  # type: ignore[arg-type]
            )
            shift = ref_pt + diff - centroid
            if np.any(shift != 0.0):
                out[members] += shift
        return out

    # Permutation-invariant unwrapping when is_core is None:
    # unwrap every connected component independently, choose the largest
    # component (breaking ties by sorted element composition) as anchor, and
    # wrap remaining components relative to the anchor component's centroid
    # rather than index 0.
    comps: list[list[int]] = []
    for root in range(n):
        if visited[root]:
            continue
        comps.append(_unwrap_component(root, raw, out, visited, adj, cell, pbc))
    if len(comps) <= 1:
        return out
    nums = np.asarray(obj.numbers, dtype=int)
    anchor_idx = max(
        range(len(comps)),
        key=lambda c_i: (
            len(comps[c_i]),
            tuple(sorted(int(nums[a]) for a in comps[c_i])),
        ),
    )
    ref_pt = out[comps[anchor_idx]].mean(axis=0)
    for c_i, members in enumerate(comps):
        if c_i == anchor_idx:
            continue
        centroid = out[members].mean(axis=0)
        diff, _ = find_mic(
            centroid - ref_pt,
            cell,
            pbc=pbc,  # type: ignore[arg-type]
        )
        shift = ref_pt + diff - centroid
        if np.any(shift != 0.0):
            out[members] += shift
    return out
