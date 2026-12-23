"""Local adsorption bond-graph canonical keys and marked-core orbit keys.

Designed as a lightweight entry point: importing this module loads only
``numpy``, ``ase.data.covalent_radii`` and pure-array helpers without pulling
in Pydantic, pymatgen, RDKit, pandas, PyArrow or networkx.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self, overload

import numpy as np
from ase.data import covalent_radii as COV_R

from graphatoms.geometry.bond_list import (
    _apply_pair_overrides,
    _bond_pairs_raw,
    _normalize_pair_overrides,
    bond_list,
)
from graphatoms.system._canonical import (
    _hash_text,
    _iter_edges,
    canonical_key,
    canonical_key_from_arrays,
    canonical_key_nauty,
    wl_hashes_from_arrays,
)

if TYPE_CHECKING:
    from ase import Atoms

    from graphatoms.geometry.neighbors import MICKDTree
    from graphatoms.system.graph import SysGraph

__all__ = [
    "LocalAdsorptionMotif",
    "SubstrateReference",
    "local_adsorption_key",
    "local_adsorption_keys",
    "marked_core_key",
    "rigid_substrate_bliss_key",
]

_WL_STRIDE = 10_000
_CN_STRIDE = 200
_ADS_OFFSET = 500_000_000
_HBOND_COLOR = 1_000_000_000
_CORE_OFFSET = 100_000_000
_HBOND_ELEMENTS = frozenset({7, 8, 9})


@dataclass(frozen=True, slots=True)
class LocalAdsorptionMotif:
    """Structured local adsorption motif returned with ``return_details=True``.

    Attributes:
        key: 32-character hexadecimal canonical key of the local motif graph.
        binding_ads: Sorted adsorbate atom indices covalently bound to the
            substrate.
        binding_sub: Sorted substrate atom indices covalently bound to the
            adsorbate.
        hbond_pairs: Sorted ``(h_atom, acceptor_atom)`` hydrogen-bond pairs.
        n_ads_components: Number of connected components among adsorbate
            atoms (``> 1`` indicates dissociation or multi-adsorbate state).
        is_desorbed: ``True`` when the adsorbate has no covalent or
            substrate-bridging hydrogen bonds to the substrate.
    """

    key: str
    binding_ads: tuple[int, ...]
    binding_sub: tuple[int, ...]
    hbond_pairs: tuple[tuple[int, int], ...]
    n_ads_components: int
    is_desorbed: bool


def _extract_arrays(
    obj: Atoms | SysGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read ``(numbers, positions, cell_3x3, pbc_3)`` without copying Atoms."""
    numbers = np.asarray(obj.numbers, dtype=np.int64)
    positions = np.asarray(obj.positions, dtype=float)
    raw_pbc = getattr(obj, "pbc", None)
    raw_cell = getattr(obj, "cell", None)
    if raw_pbc is None:
        pbc = np.zeros(3, dtype=bool)
    else:
        pbc = np.asarray(raw_pbc, dtype=bool).reshape(3)
    if raw_cell is None:
        cell = np.zeros((3, 3), dtype=float)
    elif hasattr(raw_cell, "array"):
        cell = np.asarray(raw_cell.array, dtype=float)
    else:
        cell = np.asarray(raw_cell, dtype=float)
    return numbers, positions, cell, pbc


def _strip_to_atoms(obj: Atoms | SysGraph) -> Atoms:
    """Convert an ``Atoms`` or ``SysGraph`` into a plain ``ase.Atoms``."""
    from ase import Atoms

    numbers, positions, cell, pbc = _extract_arrays(obj)
    return Atoms(
        numbers=numbers.astype(int, copy=False),
        positions=positions,
        cell=cell,
        pbc=pbc,
    )


def _extract_raw_cfg(
    parse_bonds: Mapping[str, Any] | None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
) -> tuple[bool, float, float, dict[tuple[int, int], float], int]:
    """Check whether ``parse_bonds`` uses ``method='raw'`` and unpack params."""
    if parse_bonds is None:
        return True, 0.3, 1.0, _normalize_pair_overrides(pair_overrides), 1
    method = str(parse_bonds.get("method", "raw"))
    if method != "raw" or parse_bonds.get("infer_order", False):
        return False, 0.3, 1.0, _normalize_pair_overrides(pair_overrides), 1
    cfg = parse_bonds.get("cfg")
    plus = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))
    mul = 1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))
    cfg_ov = None if cfg is None else cfg.get("pair_overrides")
    overrides = _normalize_pair_overrides(
        pair_overrides if pair_overrides is not None else cfg_ov
    )
    workers = int(parse_bonds.get("workers", 1))
    return True, plus, mul, overrides, workers


@overload
def _bond_pairs_general(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: Literal[False] = False,
) -> np.ndarray: ...


@overload
def _bond_pairs_general(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def _bond_pairs_general(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute sorted undirected ``(i, j)`` bond pairs and optional dists."""
    n = len(numbers)
    if n == 0:
        empty = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty, np.empty(0, dtype=np.float32)
        return empty
    is_raw, plus, mul, overrides, workers = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    if is_raw:
        cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
        if return_distances:
            pairs, dists = _bond_pairs_raw(
                numbers,
                positions,
                cell,
                pbc,
                cfg=cfg_raw,
                workers=workers,
                pair_overrides=overrides,
                return_distances=True,
            )
            if pairs.size and np.any(pairs[:, 0] == pairs[:, 1]):
                raise RuntimeError(
                    "The `pair` should not contain self-loop bonds."
                )
            return pairs, dists
        pairs = _bond_pairs_raw(
            numbers,
            positions,
            cell,
            pbc,
            cfg=cfg_raw,
            workers=workers,
            pair_overrides=overrides,
            return_distances=False,
        )
        if pairs.size and np.any(pairs[:, 0] == pairs[:, 1]):
            raise RuntimeError("The `pair` should not contain self-loop bonds.")
        return pairs

    # Non-raw backend (e.g. pymatgen): fall back to bond_list via Atoms.
    from ase import Atoms

    plain = Atoms(
        numbers=numbers.astype(int, copy=False),
        positions=positions,
        cell=cell,
        pbc=pbc,
    )
    spec = dict(parse_bonds or {})
    method = str(spec.get("method", "raw"))
    cfg = spec.get("cfg")
    if cfg is None:
        cfg_obj: Any = None
    else:
        from omegaconf import DictConfig as _DictConfig

        if isinstance(cfg, _DictConfig) or type(cfg).__name__ == "DictConfig":
            cfg_obj = cfg
        elif isinstance(cfg, Mapping):
            cfg_obj = _DictConfig(dict(cfg))
        else:
            raise TypeError(
                "cfg must be None, Mapping or DictConfig, "
                f"got {type(cfg).__name__}."
            )
    mat = bond_list(atoms=plain, method=method, cfg=cfg_obj).tocoo()
    if mat.nnz == 0:
        empty = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty, np.empty(0, dtype=np.float32)
        return empty
    lo = np.minimum(mat.row, mat.col)
    hi = np.maximum(mat.row, mat.col)
    keep = lo != hi
    if n > 1 and bool(np.any(pbc)) and np.any(mat.row == mat.col):
        raise RuntimeError("The `pair` should not contain self-loop bonds.")
    if not np.any(keep):
        empty = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty, np.empty(0, dtype=np.float32)
        return empty
    lo_k, hi_k = lo[keep].astype(np.int32), hi[keep].astype(np.int32)
    key = lo_k.astype(np.int64) * n + hi_k.astype(np.int64)
    _, first = np.unique(key, return_index=True)
    pairs = np.column_stack([lo_k[first], hi_k[first]])
    if not return_distances:
        return pairs
    dists = _mic_pair_distances(
        positions[pairs[:, 0]], positions[pairs[:, 1]], cell, pbc
    ).astype(np.float32)
    return pairs, dists


def _mic_vectors(
    vecs: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    full: np.ndarray | None = None,
    inv_full: np.ndarray | None = None,
    is_ortho: bool | None = None,
    shift_vecs: np.ndarray | None = None,
    shift_reach: float = 0.0,
    half_h_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact minimum-image vectors and lengths for ``(M, 3)`` vecs."""
    v = np.asarray(vecs, dtype=float).reshape(-1, 3)
    if len(v) == 0:
        return v, np.empty(0, dtype=float)
    periodic = np.asarray(pbc, dtype=bool).reshape(3) & np.any(
        cell != 0.0, axis=1
    )
    if not np.any(periodic):
        return v, np.linalg.norm(v, axis=1)
    if full is None or inv_full is None:
        from graphatoms.geometry.neighbors import complete_cell

        try:
            f_cell = complete_cell(cell, periodic)
            inv_f = np.linalg.inv(f_cell)
        except (ValueError, np.linalg.LinAlgError):
            from ase.geometry import find_mic

            vmin, vlen = find_mic(v, cell, pbc=periodic)  # type: ignore[arg-type]
            return np.asarray(vmin, dtype=float), np.asarray(vlen, dtype=float)
    else:
        f_cell = full
        inv_f = inv_full
    frac = v @ inv_f
    frac = np.where(periodic, frac - np.round(frac), frac)
    v0 = frac @ f_cell
    d0 = np.linalg.norm(v0, axis=1)
    if is_ortho is None:
        p_axes = f_cell[periodic]
        gram = p_axes @ p_axes.T
        off_diag = gram - np.diag(np.diag(gram))
        is_ortho = bool(np.all(np.abs(off_diag) < 1e-9))
    if is_ortho:
        return v0, d0
    max_d = float(np.max(d0))
    if max_d <= 1e-12 or (half_h_min > 0.0 and max_d < half_h_min):
        return v0, d0
    if shift_vecs is not None and max_d <= shift_reach:
        s_vecs = shift_vecs
    else:
        from graphatoms.geometry.neighbors import lattice_shifts

        shifts = lattice_shifts(f_cell, periodic, max_d + 1e-6)
        s_vecs = shifts[np.any(shifts != 0.0, axis=1)] @ f_cell
    if len(s_vecs) == 0:
        return v0, d0
    best_v = v0.copy()
    best_d2 = d0 * d0
    for sv in s_vecs:
        cand = v0 + sv
        d2 = np.einsum("ij,ij->i", cand, cand)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            best_v[better] = cand[better]
    return best_v, np.sqrt(best_d2)


def _mic_pair_distances(
    p1: np.ndarray,
    p2: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    full: np.ndarray | None = None,
    inv_full: np.ndarray | None = None,
    is_ortho: bool | None = None,
    shift_vecs: np.ndarray | None = None,
    shift_reach: float = 0.0,
    half_h_min: float = 0.0,
) -> np.ndarray:
    """Exact MIC distances between matched rows of ``p1`` and ``p2``."""
    _, dists = _mic_vectors(
        p2 - p1,
        cell,
        pbc,
        full=full,
        inv_full=inv_full,
        is_ortho=is_ortho,
        shift_vecs=shift_vecs,
        shift_reach=shift_reach,
        half_h_min=half_h_min,
    )
    return dists


def _wl_ranks(
    numbers: np.ndarray,
    pairs: np.ndarray,
    depth: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute coordination numbers and 1-based WL class ranks."""
    n = len(numbers)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    cn = (
        np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
        if pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    hashes = wl_hashes_from_arrays(numbers, pairs, hash_depth=depth)
    uniq = {h: idx + 1 for idx, h in enumerate(sorted(set(hashes)))}
    ranks = np.fromiter((uniq[h] for h in hashes), dtype=np.int64, count=n)
    return cn, ranks


def _canonical_digest(
    n_vertices: int,
    edges: list[tuple[int, int]] | np.ndarray,
    colors: np.ndarray,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
) -> str:
    """Compute the canonical graph digest using BLISS, Nauty, or WL."""
    edge_arr = (
        np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if len(edges)
        else np.empty((0, 2), dtype=np.int64)
    )
    if edge_arr.size:
        lo = np.minimum(edge_arr[:, 0], edge_arr[:, 1])
        hi = np.maximum(edge_arr[:, 0], edge_arr[:, 1])
        keep = lo != hi
        if np.any(keep):
            lo, hi = lo[keep], hi[keep]
            key = lo * int(n_vertices) + hi
            _, first = np.unique(key, return_index=True)
            simple = np.column_stack([lo[first], hi[first]])
        else:
            simple = np.empty((0, 2), dtype=np.int64)
    else:
        simple = edge_arr

    if method == "bliss":
        from igraph import Graph as IGraph

        graph = IGraph(
            n=n_vertices,
            edges=_iter_edges(simple),
            directed=False,
        )
        return canonical_key(graph, colors, edges=simple)
    if method == "nauty":
        return canonical_key_nauty(n_vertices, simple, colors)
    if method == "wl":
        labels = wl_hashes_from_arrays(
            np.zeros(n_vertices, dtype=np.int64),
            simple,
            hash_depth=3,
            atomcolor=colors,
        )
        return _hash_text(",".join(sorted(labels)))
    raise ValueError(f"Unknown method for canonical key: {method!r}")


@dataclass(frozen=True)
class SubstrateReference:
    """Precomputed clean-substrate coordination, WL ranks and bond cache.

    Attributes:
        numbers: Atomic numbers of the clean substrate ``(n_sub,)``.
        positions: Cartesian coordinates of the clean substrate ``(n_sub, 3)``.
        cell: ``(3, 3)`` cell matrix or ``None`` if non-periodic.
        pbc: ``(3,)`` boolean periodicity flags.
        cn0: Clean-substrate coordination numbers ``q_a^(0)``.
        wl_rank: 1-based lexicographic rank ``w_a^(0)`` of 3-hop WL hashes.
        pairs0: Optional clean-substrate bond pairs ``int32 (E_0, 2)``.
        dist0: Optional clean-substrate bond lengths ``float32 (E_0,)``.
    """

    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray | None
    pbc: np.ndarray
    cn0: np.ndarray
    wl_rank: np.ndarray
    pairs0: np.ndarray | None = None
    dist0: np.ndarray | None = None
    _cache: dict[str, Any] = field(
        default_factory=dict, repr=False, compare=False, hash=False
    )

    def __getstate__(self) -> dict[str, Any]:
        """Drop non-serializable derived KD-tree caches on pickle."""
        return {
            "numbers": self.numbers,
            "positions": self.positions,
            "cell": self.cell,
            "pbc": self.pbc,
            "cn0": self.cn0,
            "wl_rank": self.wl_rank,
            "pairs0": self.pairs0,
            "dist0": self.dist0,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            object.__setattr__(self, k, v)
        object.__setattr__(self, "_cache", {})

    @classmethod
    def from_substrate(
        cls,
        substrate: Atoms | SysGraph,
        *,
        parse_bonds: Mapping[str, Any] | None = None,
        pair_overrides: Mapping[tuple[int, int], float] | None = None,
        wl_depth: int = 3,
    ) -> Self:
        """Build a ``SubstrateReference`` from a clean substrate structure."""
        numbers, positions, cell_arr, pbc = _extract_arrays(substrate)
        periodic = bool(np.any(pbc & np.any(cell_arr != 0.0, axis=1)))
        cell = cell_arr.copy() if periodic else None
        pairs, dists = _bond_pairs_general(
            numbers,
            positions,
            cell_arr,
            pbc,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            return_distances=True,
        )
        cn0, wl_rank = _wl_ranks(numbers, pairs, depth=wl_depth)
        return cls(
            numbers=numbers.copy(),
            positions=positions.copy(),
            cell=cell,
            pbc=pbc.copy(),
            cn0=cn0,
            wl_rank=wl_rank,
            pairs0=pairs,
            dist0=dists,
        )

    def _get_cell_info(
        self,
    ) -> tuple[
        np.ndarray | None,
        np.ndarray | None,
        bool,
        np.ndarray | None,
        float,
        float,
    ]:
        cached = self._cache.get("cell_info")
        if cached is not None:
            return cached
        if self.cell is None or not bool(np.any(self.pbc)):
            res = (None, None, True, None, 0.0, 0.0)
        else:
            from graphatoms.geometry.neighbors import (
                complete_cell,
                lattice_shifts,
            )

            try:
                full = complete_cell(self.cell, self.pbc)
                inv_full = np.linalg.inv(full)
                p_axes = full[self.pbc]
                gram = p_axes @ p_axes.T
                off_diag = gram - np.diag(np.diag(gram))
                is_ortho = bool(np.all(np.abs(off_diag) < 1e-9))
                recip_norms = np.linalg.norm(inv_full[:, self.pbc], axis=0)
                half_h_min = float(0.5 / np.max(recip_norms)) - 1e-7
                if is_ortho:
                    shift_vecs = None
                    shift_reach = 0.0
                else:
                    shift_reach = 8.0
                    shifts = lattice_shifts(full, self.pbc, shift_reach + 1e-6)
                    shift_vecs = shifts[np.any(shifts != 0.0, axis=1)] @ full
                res = (
                    full,
                    inv_full,
                    is_ortho,
                    shift_vecs,
                    shift_reach,
                    max(0.0, half_h_min),
                )
            except (ValueError, np.linalg.LinAlgError):
                res = (None, None, True, None, 0.0, 0.0)
        self._cache["cell_info"] = res
        return res

    def _get_kdtree(self, min_cutoff: float) -> MICKDTree:
        tree: MICKDTree | None = self._cache.get("tree")
        if tree is not None and tree.cutoff >= min_cutoff:
            return tree
        from graphatoms.geometry.neighbors import MICKDTree

        build_cut = max(float(min_cutoff), 5.0)
        tree = MICKDTree(
            self.positions,
            cell=self.cell,
            pbc=self.pbc if self.cell is not None else False,
            cutoff=build_cut,
        )
        self._cache["tree"] = tree
        return tree

    def _map_indices_with_disp(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, float, bool]:
        """Return ``(mapping, max_disp, is_direct_order)``."""
        n_sub = len(self.numbers)
        nums = np.asarray(numbers, dtype=np.int64)
        pos = np.asarray(positions, dtype=float)
        if len(nums) != n_sub:
            raise ValueError(
                "Substrate composition does not match SubstrateReference."
            )
        if n_sub == 0:
            return np.empty(0, dtype=np.int64), 0.0, True

        periodic = self.cell is not None and bool(np.any(self.pbc))
        same_order = np.array_equal(nums, self.numbers)
        if not same_order and not np.array_equal(
            np.sort(nums), np.sort(self.numbers)
        ):
            raise ValueError(
                "Substrate composition does not match SubstrateReference."
            )

        if same_order:
            diff = pos - self.positions
            # Fast L_inf check avoids find_mic for rigid/relaxed frames.
            max_abs = float(np.max(np.abs(diff)))
            if max_abs < 0.35:
                max_d = float(
                    np.sqrt(np.max(np.einsum("ij,ij->i", diff, diff)))
                )
                return np.arange(n_sub, dtype=np.int64), max_d, True
            if periodic:
                full, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
                    self._get_cell_info()
                )
                assert self.cell is not None  # noqa: S101
                _, diag0 = _mic_vectors(
                    diff,
                    self.cell,
                    self.pbc,
                    full=full,
                    inv_full=inv_full,
                    is_ortho=is_ortho,
                    shift_vecs=s_vecs,
                    shift_reach=s_reach,
                    half_h_min=hh_min,
                )
            else:
                diag0 = np.linalg.norm(diff, axis=1)
            max_d0 = float(np.max(diag0))
            if max_d0 < 1.8:
                return np.arange(n_sub, dtype=np.int64), max_d0, True

            # Fast path 2: same atom ordering shifted by a global translation.
            shift_direct = (self.positions - pos).mean(axis=0)
            diff1 = (pos + shift_direct) - self.positions
            if periodic:
                full, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
                    self._get_cell_info()
                )
                assert self.cell is not None  # noqa: S101
                _, diag1 = _mic_vectors(
                    diff1,
                    self.cell,
                    self.pbc,
                    full=full,
                    inv_full=inv_full,
                    is_ortho=is_ortho,
                    shift_vecs=s_vecs,
                    shift_reach=s_reach,
                    half_h_min=hh_min,
                )
            else:
                diag1 = np.linalg.norm(diff1, axis=1)
            max_d1 = float(np.max(diag1))
            if max_d1 < 1.8:
                return np.arange(n_sub, dtype=np.int64), float("inf"), False

        # Fallback: arbitrary numbering and/or supercell shifts.
        from ase.geometry import get_distances
        from scipy.optimize import linear_sum_assignment

        aligned = pos.copy()
        non_pbc = ~self.pbc
        if np.any(non_pbc):
            aligned[:, non_pbc] += self.positions[:, non_pbc].mean(
                axis=0
            ) - aligned[:, non_pbc].mean(axis=0)
        if periodic:
            z_axis = int(np.flatnonzero(non_pbc)[0]) if np.any(non_pbc) else 2
            anchor = int(np.argmax(aligned[:, z_axis]))
            z_anc = aligned[anchor, z_axis]
            cand_ref = np.flatnonzero(
                (self.numbers == nums[anchor])
                & (
                    np.abs(self.positions[:, z_axis] - z_anc) < 1.5
                    if np.any(non_pbc)
                    else np.ones(n_sub, dtype=bool)
                )
            )
            if len(cand_ref) > 0:
                best_shift = np.zeros(3, dtype=float)
                best_score = float("inf")
                for r_idx in cand_ref:
                    trial_shift = self.positions[r_idx] - aligned[anchor]
                    if np.any(non_pbc):
                        trial_shift = np.where(self.pbc, trial_shift, 0.0)
                    _, d_trial = get_distances(
                        aligned + trial_shift,
                        self.positions,
                        cell=self.cell,
                        pbc=self.pbc,
                    )
                    score = 0.0
                    for z_el in np.unique(nums):
                        s_m = nums == z_el
                        r_m = self.numbers == z_el
                        d_sub = d_trial[np.ix_(s_m, r_m)]
                        min_sq = np.min(d_sub, axis=1) ** 2
                        score += float(np.mean(min_sq))
                    if score < best_score:
                        best_score = score
                        best_shift = trial_shift
                aligned = aligned + best_shift

        mapping = np.empty(n_sub, dtype=np.int64)
        for z in np.unique(nums):
            sub_idx = np.flatnonzero(nums == z)
            ref_idx = np.flatnonzero(self.numbers == z)
            _, dist_mat = get_distances(
                aligned[sub_idx],
                self.positions[ref_idx],
                cell=self.cell if periodic else None,
                pbc=self.pbc if periodic else None,
            )
            row_ind, col_ind = linear_sum_assignment(dist_mat * dist_mat)
            mapping[sub_idx[row_ind]] = ref_idx[col_ind]
        return mapping, float("inf"), False

    def map_indices(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
    ) -> np.ndarray:
        """Map each substrate atom onto its matching clean-substrate index."""
        mapping, _, _ = self._map_indices_with_disp(numbers, positions)
        return mapping


def _resolve_adsorbate_mask(
    atoms: Atoms | SysGraph,
    is_adsorbate: np.ndarray | Sequence[bool] | Sequence[int] | int | None,
) -> np.ndarray:
    """Resolve ``is_adsorbate`` from mask, indices, ``n_substrate``, or info."""
    n = len(atoms)
    if isinstance(is_adsorbate, (int, np.integer)) and not isinstance(
        is_adsorbate, (bool, np.bool_)
    ):
        n_sub = int(is_adsorbate)
        if not 0 <= n_sub <= n:
            raise ValueError(f"n_substrate must be in [0, {n}], got {n_sub}.")
        mask = np.zeros(n, dtype=bool)
        mask[n_sub:] = True
        return mask
    if is_adsorbate is not None:
        arr = np.asarray(is_adsorbate)
        if arr.dtype == np.bool_:
            if arr.shape != (n,):
                raise ValueError(
                    f"is_adsorbate has shape {arr.shape}, expected ({n},)."
                )
            return arr.astype(bool, copy=False)
        if np.issubdtype(arr.dtype, np.integer):
            idx = arr.ravel()
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= n):
                raise ValueError(
                    f"is_adsorbate indices out of bounds for size {n}."
                )
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            return mask
        # Empty list/tuple -> no adsorbate atoms.
        if arr.size == 0:
            return np.zeros(n, dtype=bool)
        raise ValueError(
            "is_adsorbate must be an integer n_substrate, a boolean mask of "
            f"length {n}, or integer atom indices; got dtype {arr.dtype}."
        )
    ads_attr = getattr(atoms, "is_adsorbate", None)
    if ads_attr is not None:
        return np.asarray(ads_attr, dtype=bool)
    info = getattr(atoms, "info", None)
    if isinstance(info, Mapping) and "n_substrate" in info:
        return _resolve_adsorbate_mask(atoms, int(info["n_substrate"]))
    raise ValueError(
        "Adsorbate atoms must be specified via `is_adsorbate`, integer "
        "`n_substrate`, `SysGraph.is_adsorbate`, or "
        "`atoms.info['n_substrate']`."
    )


def _fast_ads_and_cross_bonds(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    ads_indices: np.ndarray,
    sub_indices: np.ndarray,
    *,
    plus: float,
    mul: float,
    overrides: dict[tuple[int, int], float],
    ref_obj: SubstrateReference | None,
    ref_direct: bool,
    ref_max_disp: float,
    return_distances: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute adsorbate-adsorbate and adsorbate-substrate bonds directly.

    Skips substrate-substrate bond perception completely.
    Returns ``(ads_pairs, cross_pairs, ads_dists, cross_dists)`` in global
    atom indices, with ``lo < hi``.
    """
    n_ads = len(ads_indices)
    n_sub = len(sub_indices)
    periodic = bool(np.any(pbc & np.any(cell != 0.0, axis=1)))
    full_cell: np.ndarray | None = None
    inv_full: np.ndarray | None = None
    is_ortho: bool | None = None
    s_vecs: np.ndarray | None = None
    s_reach = 0.0
    hh_min = 0.0
    if ref_obj is not None and ref_direct:
        full_cell, inv_full, is_ortho, s_vecs, s_reach, hh_min = (
            ref_obj._get_cell_info()
        )
    elif periodic:
        from graphatoms.geometry.neighbors import complete_cell

        try:
            full_cell = complete_cell(cell, pbc)
            inv_full = np.linalg.inv(full_cell)
        except (ValueError, np.linalg.LinAlgError):
            full_cell, inv_full = None, None

    # 1. Adsorbate-adsorbate internal bonds.
    ads_pos = positions[ads_indices]
    ads_num = numbers[ads_indices]
    ads_dists: np.ndarray | None = None
    if n_ads <= 1:
        ads_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            ads_dists = np.empty(0, dtype=np.float32)
    elif n_ads <= 64:
        ii, jj = np.triu_indices(n_ads, k=1)
        d = _mic_pair_distances(
            ads_pos[ii],
            ads_pos[jj],
            cell,
            pbc,
            full=full_cell,
            inv_full=inv_full,
            is_ortho=is_ortho,
            shift_vecs=s_vecs,
            shift_reach=s_reach,
            half_h_min=hh_min,
        )
        z_i = ads_num[ii]
        z_j = ads_num[jj]
        deq = (COV_R[z_i] + COV_R[z_j]) * mul + plus
        if overrides:
            deq = _apply_pair_overrides(deq, z_i, z_j, overrides)
        keep = (d > 1e-3) & (d < deq)
        if np.any(keep):
            ga = ads_indices[ii[keep]]
            gb = ads_indices[jj[keep]]
            lo = np.minimum(ga, gb).astype(np.int32)
            hi = np.maximum(ga, gb).astype(np.int32)
            ads_pairs = np.column_stack([lo, hi])
            if return_distances:
                ads_dists = d[keep].astype(np.float32)
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)
            if return_distances:
                ads_dists = np.empty(0, dtype=np.float32)
    else:
        cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
        if return_distances:
            ap_loc, ads_dists = _bond_pairs_raw(
                ads_num,
                ads_pos,
                cell,
                pbc,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=True,
            )
        else:
            ap_loc = _bond_pairs_raw(
                ads_num,
                ads_pos,
                cell,
                pbc,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=False,
            )
        if ap_loc.size:
            ga = ads_indices[ap_loc[:, 0]]
            gb = ads_indices[ap_loc[:, 1]]
            ads_pairs = np.column_stack(
                [np.minimum(ga, gb), np.maximum(ga, gb)]
            ).astype(np.int32)
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)

    # 2. Adsorbate-substrate cross bonds.
    cross_dists: np.ndarray | None = None
    if n_ads == 0 or n_sub == 0:
        cross_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            cross_dists = np.empty(0, dtype=np.float32)
        return ads_pairs, cross_pairs, ads_dists, cross_dists

    sub_pos = positions[sub_indices]
    sub_num = numbers[sub_indices]
    max_ads_r = float(np.max(COV_R[ads_num]))
    max_sub_r = float(np.max(COV_R[sub_num]))
    max_cross = (max_ads_r + max_sub_r) * mul + plus + 1e-6
    if overrides:
        max_cross = max(max_cross, max(overrides.values()) + 1e-6)

    can_use_tree = (
        ref_obj is not None
        and ref_direct
        and ref_max_disp < 0.5
        and (
            (ref_obj.cell is None and not periodic)
            or (
                ref_obj.cell is not None
                and periodic
                and np.allclose(ref_obj.cell, cell, atol=1e-6)
                and np.array_equal(ref_obj.pbc, pbc)
            )
        )
    )
    if can_use_tree and ref_obj is not None:
        search_r = max_cross + ref_max_disp + 1e-5
        tree = ref_obj._get_kdtree(search_r)
        ia, js, d_tree = tree.query_points(ads_pos, cutoff=search_r)
        if ia.size and ref_max_disp > 1e-9:
            d_cross = _mic_pair_distances(
                ads_pos[ia],
                sub_pos[js],
                cell,
                pbc,
                full=full_cell,
                inv_full=inv_full,
                is_ortho=is_ortho,
                shift_vecs=s_vecs,
                shift_reach=s_reach,
                half_h_min=hh_min,
            )
        else:
            d_cross = d_tree
    else:
        from graphatoms.geometry.neighbors import mic_pairs_within

        ia, js, d_cross = mic_pairs_within(
            ads_pos,
            sub_pos,
            cell=cell if periodic else None,
            pbc=pbc if periodic else False,
            cutoff=max_cross,
        )

    if ia.size == 0:
        cross_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            cross_dists = np.empty(0, dtype=np.float32)
        return ads_pairs, cross_pairs, ads_dists, cross_dists

    z_a = ads_num[ia]
    z_s = sub_num[js]
    deq_c = (COV_R[z_a] + COV_R[z_s]) * mul + plus
    if overrides:
        deq_c = _apply_pair_overrides(deq_c, z_a, z_s, overrides)
    keep_c = (d_cross > 1e-3) & (d_cross < deq_c)
    if not np.any(keep_c):
        cross_pairs = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            cross_dists = np.empty(0, dtype=np.float32)
        return ads_pairs, cross_pairs, ads_dists, cross_dists

    ga = ads_indices[ia[keep_c]]
    gs = sub_indices[js[keep_c]]
    lo_c = np.minimum(ga, gs).astype(np.int32)
    hi_c = np.maximum(ga, gs).astype(np.int32)
    cross_pairs = np.column_stack([lo_c, hi_c])
    if return_distances:
        cross_dists = d_cross[keep_c].astype(np.float32)
    return ads_pairs, cross_pairs, ads_dists, cross_dists


def _count_ads_components(
    ads_indices: np.ndarray, ads_pairs: np.ndarray
) -> int:
    """Count connected components among adsorbate atoms."""
    n_ads = len(ads_indices)
    if n_ads == 0:
        return 0
    if ads_pairs.size == 0:
        return n_ads
    idx_map = {int(a): i for i, a in enumerate(ads_indices.tolist())}
    parent = list(range(n_ads))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in ads_pairs.tolist():
        iu = idx_map.get(int(u))
        iv = idx_map.get(int(v))
        if iu is None or iv is None:
            continue
        ru, rv = find(iu), find(iv)
        if ru != rv:
            parent[rv] = ru
    return len({find(i) for i in range(n_ads)})


@overload
def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[False] = False,
) -> str: ...


@overload
def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[True],
) -> LocalAdsorptionMotif: ...


def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: bool = False,
) -> str | LocalAdsorptionMotif:
    """Compute the canonical key or motif of the local adsorption graph.

    The local graph keeps all adsorbate atoms together with the substrate atoms
    directly interacting with them, and omits all substrate-substrate edges so
    that bond-length fluctuations inside the substrate cannot alter the graph.
    When ``reference`` is provided with ``method='raw'`` bond perception,
    substrate-substrate bond perception is skipped entirely.

    Args:
        atoms: Relaxed adsorption structure (``ase.Atoms`` or ``SysGraph``).
        is_adsorbate: Boolean mask of length ``N``, integer ``n_substrate``, or
            sequence of adsorbate atom indices.
        reference: Clean substrate (``SubstrateReference``, ``Atoms``, or
            ``SysGraph``).
        substrate_color: ``"wl"`` (default), ``"cn"``, or ``"element"``.
        include_hbonds: Include typed H-bond edges for polar adsorbate H atoms.
        hbond_range: ``(r_min, r_max)`` H-bond distance window in Angstrom.
        hbond_min_angle: Optional minimum ``D-H...A`` angle in degrees
            (e.g. ``120.0``). ``None`` disables the angle filter.
        parse_bonds: Bond-perception configuration.
        pair_overrides: Optional ``{(Z_a, Z_b): cutoff_A}`` overrides for raw
            bond perception.
        method: ``"bliss"`` (default), ``"nauty"``, or ``"wl"``.
        return_details: If True, return a :class:`LocalAdsorptionMotif`.

    Returns:
        32-character hexadecimal key string, or :class:`LocalAdsorptionMotif`
        when ``return_details=True``.
    """
    if substrate_color not in ("wl", "cn", "element"):
        raise ValueError(
            "substrate_color must be 'wl', 'cn', or 'element', "
            f"got {substrate_color!r}."
        )
    if hbond_min_angle is not None and not (
        0.0 <= float(hbond_min_angle) <= 180.0
    ):
        raise ValueError(
            f"hbond_min_angle must be in [0, 180], got {hbond_min_angle!r}."
        )
    ads_mask = _resolve_adsorbate_mask(atoms, is_adsorbate)
    numbers, positions, cell, pbc = _extract_arrays(atoms)
    n = len(numbers)
    sub_indices = np.flatnonzero(~ads_mask)
    ads_indices = np.flatnonzero(ads_mask)

    ref_obj: SubstrateReference | None = None
    ref_direct = False
    ref_max_disp = float("inf")
    if len(sub_indices) == 0:
        cn_sub = np.empty(0, dtype=np.int64)
        wl_sub = np.empty(0, dtype=np.int64)
    elif reference is not None:
        ref_obj = (
            reference
            if isinstance(reference, SubstrateReference)
            else SubstrateReference.from_substrate(
                reference,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
            )
        )
        mapped, ref_max_disp, ref_direct = ref_obj._map_indices_with_disp(
            numbers[sub_indices], positions[sub_indices]
        )
        cn_sub = ref_obj.cn0[mapped]
        wl_sub = ref_obj.wl_rank[mapped]
    else:
        sub_pairs = _bond_pairs_general(
            numbers[sub_indices],
            positions[sub_indices],
            cell,
            pbc,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            return_distances=False,
        )
        cn_sub, wl_sub = _wl_ranks(numbers[sub_indices], sub_pairs)

    cn_lookup = np.zeros(n, dtype=np.int64)
    wl_lookup = np.zeros(n, dtype=np.int64)
    cn_lookup[sub_indices] = cn_sub
    wl_lookup[sub_indices] = wl_sub

    is_raw, plus, mul, overrides, _ = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    has_prebuilt_pair = (
        parse_bonds is None
        and pair_overrides is None
        and getattr(atoms, "pair", None) is not None
        and hasattr(atoms, "P")
    )
    if has_prebuilt_pair:
        all_pairs = np.asarray(atoms.P, dtype=np.int32).reshape(-1, 2)  # type: ignore[union-attr]
        if all_pairs.size:
            a0 = ads_mask[all_pairs[:, 0]]
            a1 = ads_mask[all_pairs[:, 1]]
            ads_pairs = all_pairs[a0 & a1]
            cross_pairs = all_pairs[a0 ^ a1]
            loc_pairs = all_pairs[a0 | a1]
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)
            cross_pairs = np.empty((0, 2), dtype=np.int32)
            loc_pairs = np.empty((0, 2), dtype=np.int32)
    elif is_raw:
        ads_pairs, cross_pairs, _, _ = _fast_ads_and_cross_bonds(
            numbers,
            positions,
            cell,
            pbc,
            ads_indices,
            sub_indices,
            plus=plus,
            mul=mul,
            overrides=overrides,
            ref_obj=ref_obj,
            ref_direct=ref_direct,
            ref_max_disp=ref_max_disp,
            return_distances=False,
        )
        if ads_pairs.size and cross_pairs.size:
            loc_pairs = np.vstack([ads_pairs, cross_pairs])
        elif ads_pairs.size:
            loc_pairs = ads_pairs
        else:
            loc_pairs = cross_pairs
    else:
        all_pairs = _bond_pairs_general(
            numbers,
            positions,
            cell,
            pbc,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            return_distances=False,
        )
        if all_pairs.size:
            a0 = ads_mask[all_pairs[:, 0]]
            a1 = ads_mask[all_pairs[:, 1]]
            ads_pairs = all_pairs[a0 & a1]
            cross_pairs = all_pairs[a0 ^ a1]
            loc_pairs = all_pairs[a0 | a1]
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)
            cross_pairs = np.empty((0, 2), dtype=np.int32)
            loc_pairs = np.empty((0, 2), dtype=np.int32)

    deg_loc = (
        np.bincount(loc_pairs.ravel(), minlength=n).astype(np.int64)
        if loc_pairs.size
        else np.zeros(n, dtype=np.int64)
    )

    def _sub_color(atom_idx: int) -> int:
        z = int(numbers[atom_idx])
        if substrate_color == "element":
            return z
        if substrate_color == "cn":
            return _CN_STRIDE * int(cn_lookup[atom_idx]) + z
        return (
            _WL_STRIDE * int(wl_lookup[atom_idx])
            + _CN_STRIDE * int(cn_lookup[atom_idx])
            + z
        )

    def _atom_color(atom_idx: int) -> int:
        if ads_mask[atom_idx]:
            return (
                _ADS_OFFSET
                + _CN_STRIDE * int(deg_loc[atom_idx])
                + int(numbers[atom_idx])
            )
        return _sub_color(atom_idx)

    partners_set: set[int] = set()
    binding_ads_set: set[int] = set()
    if cross_pairs.size:
        for u, v in cross_pairs.tolist():
            if ads_mask[u]:
                binding_ads_set.add(u)
                partners_set.add(v)
            else:
                binding_ads_set.add(v)
                partners_set.add(u)
    partners = sorted(partners_set)
    vertices = partners + ads_indices.tolist()
    v_map: dict[int, int] = {atom: k for k, atom in enumerate(vertices)}
    colors: list[int] = [_atom_color(a) for a in vertices]
    edges: list[tuple[int, int]] = [
        (v_map[int(u)], v_map[int(v)]) for u, v in loc_pairs.tolist()
    ]

    hb_sorted: list[tuple[int, int]] = []
    if include_hbonds and len(ads_indices) > 0:
        hb_lo, hb_hi = float(hbond_range[0]), float(hbond_range[1])
        if hb_hi <= hb_lo or hb_lo <= 0.0:
            raise ValueError(f"Invalid hbond_range: {hbond_range!r}.")
        ads_h = [int(a) for a in ads_indices.tolist() if numbers[a] == 1]
        if ads_h:
            cov_set = {
                (min(int(u), int(v)), max(int(u), int(v)))
                for u, v in loc_pairs.tolist()
            }
            cov_nbrs: dict[int, list[int]] = {h: [] for h in ads_h}
            for u, v in loc_pairs.tolist():
                iu, iv = int(u), int(v)
                if iu in cov_nbrs:
                    cov_nbrs[iu].append(iv)
                if iv in cov_nbrs:
                    cov_nbrs[iv].append(iu)
            polar_h = {
                h: [x for x in nbrs if int(numbers[x]) in _HBOND_ELEMENTS]
                for h, nbrs in cov_nbrs.items()
            }
            polar_h = {h: donors for h, donors in polar_h.items() if donors}
            if polar_h:
                h_list = sorted(polar_h)
                acc_mask = np.isin(numbers, (7, 8, 9))
                acc_indices = np.flatnonzero(acc_mask)
                if acc_indices.size:
                    periodic = bool(np.any(pbc & np.any(cell != 0.0, axis=1)))
                    full_c, inv_c, ortho_c, svec_c, sreach_c, hh_c = (
                        ref_obj._get_cell_info()
                        if ref_obj is not None and ref_direct
                        else (None, None, None, None, 0.0, 0.0)
                    )
                    if len(h_list) * len(acc_indices) <= 256:
                        h_pos = positions[h_list]
                        a_pos = positions[acc_indices]
                        na = len(acc_indices)
                        diff_ha = (
                            a_pos[None, :, :] - h_pos[:, None, :]
                        ).reshape(-1, 3)
                        _, d_flat = _mic_vectors(
                            diff_ha,
                            cell,
                            pbc,
                            full=full_c,
                            inv_full=inv_c,
                            is_ortho=ortho_c,
                            shift_vecs=svec_c,
                            shift_reach=sreach_c,
                            half_h_min=hh_c,
                        )
                        keep_hb = (d_flat >= hb_lo) & (d_flat <= hb_hi)
                        flat_idx = np.flatnonzero(keep_hb)
                        i_h = flat_idx // na
                        j_acc = flat_idx % na
                        d_hb = d_flat[flat_idx]
                    else:
                        from graphatoms.geometry.neighbors import (
                            mic_pairs_within,
                        )

                        i_h, j_acc, d_hb = mic_pairs_within(
                            positions[h_list],
                            positions[acc_indices],
                            cell=cell if periodic else None,
                            pbc=pbc if periodic else False,
                            cutoff=hb_hi + 1e-6,
                        )
                    min_cos = (
                        None
                        if hbond_min_angle is None
                        else float(np.cos(np.deg2rad(float(hbond_min_angle))))
                    )
                    hb_pairs_set: set[tuple[int, int]] = set()
                    for idx_h, idx_a, dist in zip(
                        i_h.tolist(), j_acc.tolist(), d_hb.tolist(), strict=True
                    ):
                        if not (hb_lo <= dist <= hb_hi):
                            continue
                        h_atom = h_list[idx_h]
                        acc_atom = int(acc_indices[idx_a])
                        if h_atom == acc_atom:
                            continue
                        if (
                            min(h_atom, acc_atom),
                            max(h_atom, acc_atom),
                        ) in cov_set:
                            continue
                        if min_cos is not None:
                            donors = polar_h[h_atom]
                            d_vecs = np.vstack(
                                [
                                    positions[d_atom] - positions[h_atom]
                                    for d_atom in donors
                                ]
                                + [positions[acc_atom] - positions[h_atom]]
                            )
                            m_vecs, m_lens = _mic_vectors(
                                d_vecs,
                                cell,
                                pbc,
                                full=full_c,
                                inv_full=inv_c,
                                is_ortho=ortho_c,
                                shift_vecs=svec_c,
                                shift_reach=sreach_c,
                                half_h_min=hh_c,
                            )
                            v_ha = m_vecs[-1]
                            l_ha = float(m_lens[-1])
                            if l_ha <= 1e-9:
                                continue
                            angle_ok = False
                            for k_d in range(len(donors)):
                                l_hd = float(m_lens[k_d])
                                if l_hd <= 1e-9:
                                    continue
                                cos_ang = float(
                                    np.dot(m_vecs[k_d], v_ha) / (l_hd * l_ha)
                                )
                                if cos_ang <= min_cos + 1e-9:
                                    angle_ok = True
                                    break
                            if not angle_ok:
                                continue
                        hb_pairs_set.add((h_atom, acc_atom))
                    hb_sorted = sorted(hb_pairs_set)
                    for h_atom, acc_atom in hb_sorted:
                        if acc_atom not in v_map:
                            v_map[acc_atom] = len(colors)
                            colors.append(_atom_color(acc_atom))
                        hb_node = len(colors)
                        colors.append(_HBOND_COLOR)
                        edges.append((v_map[h_atom], hb_node))
                        edges.append((hb_node, v_map[acc_atom]))

    key = _canonical_digest(
        len(colors),
        edges,
        np.asarray(colors, dtype=np.int64),
        method=method,
    )
    if not return_details:
        return key
    has_sub_hbond = any(not ads_mask[acc] for _, acc in hb_sorted)
    return LocalAdsorptionMotif(
        key=key,
        binding_ads=tuple(sorted(binding_ads_set)),
        binding_sub=tuple(partners),
        hbond_pairs=tuple(hb_sorted),
        n_ads_components=_count_ads_components(ads_indices, ads_pairs),
        is_desorbed=(len(partners) == 0 and not has_sub_hbond),
    )


@overload
def local_adsorption_keys(
    structures: Iterable[Atoms | SysGraph],
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[False] = False,
    workers: int = 1,
    backend: str = "auto",
) -> list[str]: ...


@overload
def local_adsorption_keys(
    structures: Iterable[Atoms | SysGraph],
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[True],
    workers: int = 1,
    backend: str = "auto",
) -> list[LocalAdsorptionMotif]: ...


def local_adsorption_keys(
    structures: Iterable[Atoms | SysGraph],
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: bool = False,
    workers: int = 1,
    backend: str = "auto",
) -> list[str] | list[LocalAdsorptionMotif]:
    """Compute local adsorption keys (or motifs) for many structures.

    Precomputes ``SubstrateReference`` once and reuses its cached ``MICKDTree``
    across all frames when ``workers=1`` (zero process startup overhead).
    With ``workers != 1``, delegates to :mod:`graphatoms.parallel`.
    """
    seq = list(structures)
    if not seq:
        return []
    ref_obj = (
        reference
        if reference is None or isinstance(reference, SubstrateReference)
        else SubstrateReference.from_substrate(
            reference,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
        )
    )
    if workers == 1 or len(seq) <= 1:
        return [
            local_adsorption_key(
                item,
                is_adsorbate=is_adsorbate,
                reference=ref_obj,
                substrate_color=substrate_color,
                include_hbonds=include_hbonds,
                hbond_range=hbond_range,
                hbond_min_angle=hbond_min_angle,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                method=method,
                return_details=return_details,  # type: ignore[call-overload]
            )
            for item in seq
        ]
    from graphatoms.parallel import local_adsorption_keys as _par_local_keys

    return _par_local_keys(
        seq,
        is_adsorbate=is_adsorbate,
        reference=ref_obj,
        substrate_color=substrate_color,
        include_hbonds=include_hbonds,
        hbond_range=hbond_range,
        hbond_min_angle=hbond_min_angle,
        parse_bonds=parse_bonds,
        pair_overrides=pair_overrides,
        method=method,
        return_details=return_details,
        workers=workers,
        backend=backend,
    )


def rigid_substrate_bliss_key(
    atoms: Atoms | SysGraph,
    *,
    reference: SubstrateReference,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    distance_digits: int | None = None,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "bliss_sparse", "nauty"] = "bliss",
) -> str:
    """Compute a full-system canonical key reusing clean-substrate bonds.

    When the substrate is rigid (or nearly rigid), reuses ``reference.pairs0``
    and ``reference.dist0`` and computes only adsorbate-adsorbate and
    adsorbate-substrate bonds/distances, producing a key byte-identical to
    ``SysGraph.from_ase(...).get_canonical_key(method, distance_digits=...)``
    with zero Pydantic model construction.
    """
    ads_mask = _resolve_adsorbate_mask(atoms, is_adsorbate)
    numbers, positions, cell, pbc = _extract_arrays(atoms)
    n = len(numbers)
    sub_indices = np.flatnonzero(~ads_mask)
    ads_indices = np.flatnonzero(ads_mask)
    is_raw, plus, mul, overrides, _ = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    need_dist = distance_digits is not None

    _mapped, max_disp, is_direct = reference._map_indices_with_disp(
        numbers[sub_indices], positions[sub_indices]
    )
    can_reuse_sub = (
        is_raw
        and reference.pairs0 is not None
        and (not need_dist or reference.dist0 is not None)
        and max_disp < 1e-4
        and is_direct
    )
    if can_reuse_sub:
        assert reference.pairs0 is not None  # noqa: S101
        if reference.pairs0.size:
            sub_pairs = np.column_stack(
                [
                    sub_indices[reference.pairs0[:, 0]],
                    sub_indices[reference.pairs0[:, 1]],
                ]
            ).astype(np.int32)
            sub_dists = (
                reference.dist0.astype(np.float32, copy=False)
                if need_dist and reference.dist0 is not None
                else None
            )
        else:
            sub_pairs = np.empty((0, 2), dtype=np.int32)
            sub_dists = np.empty(0, dtype=np.float32) if need_dist else None
        ads_pairs, cross_pairs, ads_dists, cross_dists = (
            _fast_ads_and_cross_bonds(
                numbers,
                positions,
                cell,
                pbc,
                ads_indices,
                sub_indices,
                plus=plus,
                mul=mul,
                overrides=overrides,
                ref_obj=reference,
                ref_direct=is_direct,
                ref_max_disp=max_disp,
                return_distances=need_dist,
            )
        )
        pair_parts = [p for p in (sub_pairs, ads_pairs, cross_pairs) if p.size]
        if pair_parts:
            all_pairs = np.vstack(pair_parts)
            lo = np.minimum(all_pairs[:, 0], all_pairs[:, 1]).astype(np.int32)
            hi = np.maximum(all_pairs[:, 0], all_pairs[:, 1]).astype(np.int32)
            order = np.argsort(lo.astype(np.int64) * n + hi.astype(np.int64))
            all_pairs = np.column_stack([lo[order], hi[order]])
            if need_dist:
                dist_parts = [
                    d
                    for d, p in (
                        (sub_dists, sub_pairs),
                        (ads_dists, ads_pairs),
                        (cross_dists, cross_pairs),
                    )
                    if p.size and d is not None
                ]
                all_dists = np.concatenate(dist_parts)[order]
            else:
                all_dists = None
        else:
            all_pairs = np.empty((0, 2), dtype=np.int32)
            all_dists = np.empty(0, dtype=np.float32) if need_dist else None
    else:
        if need_dist:
            all_pairs, all_dists = _bond_pairs_general(
                numbers,
                positions,
                cell,
                pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=True,
            )
        else:
            all_pairs = _bond_pairs_general(
                numbers,
                positions,
                cell,
                pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=False,
            )
            all_dists = None

    return canonical_key_from_arrays(
        numbers,
        all_pairs,
        method=method,
        distances=all_dists,
        distance_digits=distance_digits,
    )


def marked_core_key(
    substrate: Atoms | SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    method: Literal["bliss", "nauty"] = "bliss",
) -> str:
    """Return the canonical key of a substrate with marked site-core atoms."""
    core = np.asarray(core_indices, dtype=np.int64).ravel()
    n = len(substrate)
    if core.size and (int(core.min()) < 0 or int(core.max()) >= n):
        raise IndexError(
            f"core_indices out of bounds for substrate of size {n}."
        )

    if (
        parse_bonds is None
        and getattr(substrate, "pair", None) is not None
        and hasattr(substrate, "P")
        and hasattr(substrate, "get_igraph")
    ):
        pairs = substrate.P  # type: ignore[union-attr]
        cn = (
            np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
            if pairs.size
            else np.zeros(n, dtype=np.int64)
        )
        colors = _CN_STRIDE * cn + np.asarray(substrate.numbers, dtype=np.int64)
        if core.size:
            colors[np.unique(core)] += _CORE_OFFSET
        if method == "bliss":
            ig_graph = substrate.get_igraph()  # type: ignore[union-attr]
            return canonical_key(ig_graph, colors, edges=pairs)
        if method == "nauty":
            return canonical_key_nauty(n, pairs, colors)
        raise ValueError(f"Unknown method for canonical key: {method!r}")

    numbers, positions, cell, pbc = _extract_arrays(substrate)
    pairs = _bond_pairs_general(
        numbers,
        positions,
        cell,
        pbc,
        parse_bonds=parse_bonds,
        return_distances=False,
    )
    cn = (
        np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
        if pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    colors = _CN_STRIDE * cn + numbers
    if core.size:
        colors[np.unique(core)] += _CORE_OFFSET
    return _canonical_digest(n, pairs, colors, method=method)
