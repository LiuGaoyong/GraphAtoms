"""Local adsorption bond-graph canonical keys and marked-core orbit keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
from arrayff.neighbors import neighbor_list
from ase import Atoms
from ase.geometry import get_distances
from igraph import Graph as IGraph
from scipy.optimize import linear_sum_assignment

from graphatoms.geometry.bond_list import bond_list
from graphatoms.system.bonds import canonical_key, canonical_key_nauty
from graphatoms.utils.parser import DictConfig

if TYPE_CHECKING:
    from graphatoms.system.graph import SysGraph

__all__ = [
    "SubstrateReference",
    "local_adsorption_key",
    "marked_core_key",
]

_WL_STRIDE = 10_000
_CN_STRIDE = 200
_ADS_OFFSET = 500_000_000
_HBOND_COLOR = 1_000_000_000
_CORE_OFFSET = 100_000_000
_HBOND_ELEMENTS = frozenset({7, 8, 9})


def _strip_to_atoms(obj: Atoms | SysGraph) -> Atoms:
    """Convert an ``Atoms`` or ``SysGraph`` into a plain ``ase.Atoms``."""
    if isinstance(obj, Atoms):
        return Atoms(
            numbers=np.asarray(obj.numbers, dtype=int),
            positions=np.asarray(obj.positions, dtype=float),
            cell=obj.cell,
            pbc=obj.pbc,
        )
    return Atoms(
        numbers=np.asarray(obj.numbers, dtype=int),
        positions=np.asarray(obj.positions, dtype=float),
        cell=obj.ase_cell,
        pbc=obj.ase_pbc,
    )


def _bond_pairs(
    atoms: Atoms,
    parse_bonds: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Return sorted undirected ``(i, j)`` bond pairs with ``i < j``."""
    if len(atoms) == 0:
        return np.empty((0, 2), dtype=np.int64)
    spec = {"method": "raw"} if parse_bonds is None else dict(parse_bonds)
    method = str(spec.get("method", "raw"))
    cfg = spec.get("cfg")
    cfg_obj = DictConfig(dict(cfg)) if isinstance(cfg, Mapping) else cfg
    mat = bond_list(atoms=atoms, method=method, cfg=cfg_obj).tocoo()
    if mat.nnz == 0:
        return np.empty((0, 2), dtype=np.int64)
    lo = np.minimum(mat.row, mat.col)
    hi = np.maximum(mat.row, mat.col)
    keep = lo != hi
    if not np.any(keep):
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.unique(np.column_stack([lo[keep], hi[keep]]), axis=0)
    if (
        len(atoms) > 1
        and bool(np.any(atoms.pbc))
        and np.any(mat.row == mat.col)
    ):
        raise RuntimeError("The `pair` should not contain self-loop bonds.")
    return pairs.astype(np.int64)


def _wl_ranks(
    numbers: np.ndarray,
    pairs: np.ndarray,
    depth: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute coordination numbers and 1-based WL class ranks."""
    from graphatoms.system.bonds import BondGraph

    n = len(numbers)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    cn = (
        np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
        if pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    bg = BondGraph(
        numbers=numbers,
        pair=pairs if pairs.size else None,
    )
    hashes = bg.get_weisfeiler_lehman_hashes(hash_depth=depth)
    uniq = {h: idx + 1 for idx, h in enumerate(sorted(set(hashes)))}
    ranks = np.array([uniq[h] for h in hashes], dtype=np.int64)
    return cn, ranks


def _canonical_digest(
    n_vertices: int,
    edges: list[tuple[int, int]] | np.ndarray,
    colors: np.ndarray,
    method: Literal["bliss", "nauty"] = "bliss",
) -> str:
    """Compute the canonical graph digest using BLISS or Nauty."""
    edge_arr = (
        np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if len(edges)
        else np.empty((0, 2), dtype=np.int64)
    )
    if method == "bliss":
        graph = IGraph(
            n=n_vertices,
            edges=edge_arr.tolist(),
            directed=True,
        ).as_undirected()
        return canonical_key(graph, colors)
    if method == "nauty":
        return canonical_key_nauty(n_vertices, edge_arr, colors)
    raise ValueError(f"Unknown method for canonical key: {method!r}")


@dataclass(frozen=True)
class SubstrateReference:
    """Precomputed clean-substrate coordination and 3-hop WL environment ranks.

    Attributes:
        numbers: Atomic numbers of the clean substrate ``(n_sub,)``.
        positions: Cartesian coordinates of the clean substrate ``(n_sub, 3)``.
        cell: ``(3, 3)`` cell matrix or ``None`` if non-periodic.
        pbc: ``(3,)`` boolean periodicity flags.
        cn0: Clean-substrate coordination numbers ``q_a^(0)``.
        wl_rank: 1-based lexicographic rank ``w_a^(0)`` of 3-hop WL hashes.
    """

    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray | None
    pbc: np.ndarray
    cn0: np.ndarray
    wl_rank: np.ndarray

    @classmethod
    def from_substrate(
        cls,
        substrate: Atoms | SysGraph,
        *,
        parse_bonds: Mapping[str, Any] | None = None,
        wl_depth: int = 3,
    ) -> Self:
        """Build a ``SubstrateReference`` from a clean substrate structure."""
        plain = _strip_to_atoms(substrate)
        numbers = np.asarray(plain.numbers, dtype=np.int64)
        positions = np.asarray(plain.positions, dtype=float)
        pbc = np.asarray(plain.pbc, dtype=bool)
        cell = (
            np.asarray(plain.cell.array, dtype=float).copy()
            if bool(np.any(pbc))
            else None
        )
        pairs = _bond_pairs(plain, parse_bonds=parse_bonds)
        cn0, wl_rank = _wl_ranks(numbers, pairs, depth=wl_depth)
        return cls(
            numbers=numbers,
            positions=positions,
            cell=cell,
            pbc=pbc,
            cn0=cn0,
            wl_rank=wl_rank,
        )

    def map_indices(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
    ) -> np.ndarray:
        """Map each substrate atom onto its matching clean-substrate index.

        Uses an ``O(N)`` direct-order fast path when atoms share the same index
        order (within 1.8 Angstrom after global shift), and falls back to
        element-wise minimum-image Hungarian assignment when an external file
        uses a different atom numbering.
        """
        n_sub = len(self.numbers)
        nums = np.asarray(numbers, dtype=np.int64)
        pos = np.asarray(positions, dtype=float)
        if len(nums) != n_sub or not np.array_equal(
            np.sort(nums), np.sort(self.numbers)
        ):
            raise ValueError(
                "Substrate composition does not match SubstrateReference."
            )
        if n_sub == 0:
            return np.empty(0, dtype=np.int64)

        periodic = self.cell is not None and bool(np.any(self.pbc))
        # Fast path 1: direct atom-index order without shift.
        if np.array_equal(nums, self.numbers):
            if periodic:
                _, dists0 = get_distances(
                    pos, self.positions, cell=self.cell, pbc=self.pbc
                )
                diag0 = np.diag(dists0)
            else:
                diag0 = np.linalg.norm(pos - self.positions, axis=1)
            if float(np.max(diag0)) < 1.8:
                return np.arange(n_sub, dtype=np.int64)

            # Fast path 2: same atom ordering shifted by a global translation.
            shift_direct = (self.positions - pos).mean(axis=0)
            pos_shifted = pos + shift_direct
            if periodic:
                _, dists1 = get_distances(
                    pos_shifted, self.positions, cell=self.cell, pbc=self.pbc
                )
                diag1 = np.diag(dists1)
            else:
                diag1 = np.linalg.norm(pos_shifted - self.positions, axis=1)
            if float(np.max(diag1)) < 1.8:
                return np.arange(n_sub, dtype=np.int64)

        # External coordinates with arbitrary numbering and supercell shifts:
        # align non-periodic centroid, then test anchor lateral shifts.
        aligned = pos.copy()
        non_pbc = ~self.pbc
        if np.any(non_pbc):
            aligned[:, non_pbc] += (
                self.positions[:, non_pbc].mean(axis=0)
                - aligned[:, non_pbc].mean(axis=0)
            )
        if periodic:
            # Outermost atom along surface normal resolves supercell shifts.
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
                    # Mean squared nearest-reference distance by element.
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
        return mapping


def _resolve_adsorbate_mask(
    atoms: Atoms | SysGraph,
    is_adsorbate: np.ndarray | Sequence[bool] | int | None,
) -> np.ndarray:
    """Resolve ``is_adsorbate`` from explicit mask, ``n_substrate``, or info."""
    n = len(atoms)
    if isinstance(is_adsorbate, (int, np.integer)):
        n_sub = int(is_adsorbate)
        if not 0 <= n_sub <= n:
            raise ValueError(f"n_substrate must be in [0, {n}], got {n_sub}.")
        mask = np.zeros(n, dtype=bool)
        mask[n_sub:] = True
        return mask
    if is_adsorbate is not None:
        mask = np.asarray(is_adsorbate, dtype=bool)
        if mask.shape != (n,):
            raise ValueError(
                f"is_adsorbate has shape {mask.shape}, expected ({n},)."
            )
        return mask
    if not isinstance(atoms, Atoms) and getattr(
        atoms, "is_adsorbate", None
    ) is not None:
        return np.asarray(atoms.is_adsorbate, dtype=bool)
    if isinstance(atoms, Atoms) and "n_substrate" in atoms.info:
        return _resolve_adsorbate_mask(atoms, int(atoms.info["n_substrate"]))
    raise ValueError(
        "Adsorbate atoms must be specified via `is_adsorbate`, integer "
        "`n_substrate`, `SysGraph.is_adsorbate`, or "
        "`atoms.info['n_substrate']`."
    )


def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray | Sequence[bool] | int | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    parse_bonds: Mapping[str, Any] | None = None,
    method: Literal["bliss", "nauty"] = "bliss",
) -> str:
    """Compute the canonical key of the local adsorbate-substrate bond graph.

    The local graph keeps all adsorbate atoms together with the substrate atoms
    directly interacting with them, and omits all substrate-substrate edges so
    that bond-length fluctuations inside the substrate cannot alter the graph.
    Substrate vertices are coloured from the clean reference substrate
    (3-hop Weisfeiler-Lehman environment rank + clean coordination number +
    atomic number by default), making vertex colours immune to relaxation
    jitter while automatically distinguishing terraces, steps, edges, vertices,
    and disordered local sites without manual atom tags.

    Args:
        atoms: Relaxed adsorption structure (``ase.Atoms`` or ``SysGraph``).
        is_adsorbate: Boolean mask of adsorbate atoms, or integer
            ``n_substrate`` (number of leading substrate atoms). If ``None``,
            read from ``atoms.is_adsorbate`` or ``atoms.info["n_substrate"]``.
        reference: Clean substrate (``SubstrateReference``, ``Atoms``, or
            ``SysGraph``). When ``None``, intrinsic coordination and WL ranks
            are computed from the substrate-only subgraph ``atoms[~ads_mask]``.
        substrate_color: Resolution of substrate vertex colours:
            ``"wl"`` (default: ``10000 * w_a^(0) + 200 * q_a^(0) + Z_a``),
            ``"cn"`` (``200 * q_a^(0) + Z_a``), or ``"element"`` (``Z_a``).
        include_hbonds: Whether to include typed hydrogen-bond edges for
            adsorbate-origin ``H`` atoms covalently bound to ``N/O/F``.
        hbond_range: ``(r_min, r_max)`` distance window in Angstrom for
            non-covalent ``H...X`` (``X in {N, O, F}``) hydrogen bonds.
        parse_bonds: Bond-perception configuration passed to ``bond_list``.
        method: Exact canonicalizer, ``"bliss"`` (default) or ``"nauty"``.

    Returns:
        32-character hexadecimal 128-bit canonical key string.
    """
    if substrate_color not in ("wl", "cn", "element"):
        raise ValueError(
            "substrate_color must be 'wl', 'cn', or 'element', "
            f"got {substrate_color!r}."
        )
    ads_mask = _resolve_adsorbate_mask(atoms, is_adsorbate)
    plain = _strip_to_atoms(atoms)
    numbers = np.asarray(plain.numbers, dtype=np.int64)
    sub_indices = np.flatnonzero(~ads_mask)
    ads_indices = np.flatnonzero(ads_mask)

    if len(sub_indices) == 0:
        cn_sub = np.empty(0, dtype=np.int64)
        wl_sub = np.empty(0, dtype=np.int64)
    elif reference is not None:
        ref_obj = (
            reference
            if isinstance(reference, SubstrateReference)
            else SubstrateReference.from_substrate(
                reference, parse_bonds=parse_bonds
            )
        )
        mapped = ref_obj.map_indices(
            numbers[sub_indices], plain.positions[sub_indices]
        )
        cn_sub = ref_obj.cn0[mapped]
        wl_sub = ref_obj.wl_rank[mapped]
    else:
        sub_atoms = plain[sub_indices.tolist()]
        sub_pairs = _bond_pairs(sub_atoms, parse_bonds=parse_bonds)
        cn_sub, wl_sub = _wl_ranks(numbers[sub_indices], sub_pairs)

    cn_lookup = np.zeros(len(plain), dtype=np.int64)
    wl_lookup = np.zeros(len(plain), dtype=np.int64)
    cn_lookup[sub_indices] = cn_sub
    wl_lookup[sub_indices] = wl_sub

    all_pairs = _bond_pairs(plain, parse_bonds=parse_bonds)
    if all_pairs.size:
        has_ads = ads_mask[all_pairs[:, 0]] | ads_mask[all_pairs[:, 1]]
        loc_pairs = all_pairs[has_ads]
    else:
        loc_pairs = np.empty((0, 2), dtype=np.int64)

    deg_loc = (
        np.bincount(loc_pairs.ravel(), minlength=len(plain)).astype(np.int64)
        if loc_pairs.size
        else np.zeros(len(plain), dtype=np.int64)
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

    partners = (
        sorted(
            {
                int(u)
                for pair in loc_pairs.tolist()
                for u in pair
                if not ads_mask[u]
            }
        )
        if loc_pairs.size
        else []
    )
    vertices = partners + ads_indices.tolist()
    v_map: dict[int, int] = {atom: k for k, atom in enumerate(vertices)}
    colors: list[int] = [_atom_color(a) for a in vertices]
    edges: list[tuple[int, int]] = [
        (v_map[int(u)], v_map[int(v)]) for u, v in loc_pairs.tolist()
    ]

    if include_hbonds and len(ads_indices) > 0:
        hb_lo, hb_hi = float(hbond_range[0]), float(hbond_range[1])
        if hb_hi <= hb_lo or hb_lo <= 0.0:
            raise ValueError(f"Invalid hbond_range: {hbond_range!r}.")
        ads_h = [int(a) for a in ads_indices.tolist() if numbers[a] == 1]
        if ads_h:
            cov_set = {
                (int(u), int(v)) for u, v in all_pairs.tolist()
            }
            cov_nbrs: dict[int, list[int]] = {h: [] for h in ads_h}
            for u, v in loc_pairs.tolist():
                iu, iv = int(u), int(v)
                if iu in cov_nbrs:
                    cov_nbrs[iu].append(iv)
                if iv in cov_nbrs:
                    cov_nbrs[iv].append(iu)
            polar_h = {
                h
                for h, nbrs in cov_nbrs.items()
                if any(int(numbers[x]) in _HBOND_ELEMENTS for x in nbrs)
            }
            if polar_h:
                ii, jj, dd = neighbor_list(
                    "ijd",
                    plain,
                    hb_hi + 1e-6,
                    self_interaction=False,
                    bothways=False,
                )
                hb_pairs: set[tuple[int, int]] = set()
                for u_raw, v_raw, dist in zip(
                    ii.tolist(), jj.tolist(), dd.tolist(), strict=True
                ):
                    if not (hb_lo <= dist <= hb_hi):
                        continue
                    u, v = (
                        (u_raw, v_raw) if u_raw < v_raw else (v_raw, u_raw)
                    )
                    if (u, v) in cov_set:
                        continue
                    if u in polar_h and int(numbers[v]) in _HBOND_ELEMENTS:
                        hb_pairs.add((u, v))
                    elif v in polar_h and int(numbers[u]) in _HBOND_ELEMENTS:
                        hb_pairs.add((v, u))
                for h_atom, acc_atom in sorted(hb_pairs):
                    if acc_atom not in v_map:
                        v_map[acc_atom] = len(colors)
                        colors.append(_atom_color(acc_atom))
                    hb_node = len(colors)
                    colors.append(_HBOND_COLOR)
                    edges.append((v_map[h_atom], hb_node))
                    edges.append((hb_node, v_map[acc_atom]))

    return _canonical_digest(
        len(colors),
        edges,
        np.asarray(colors, dtype=np.int64),
        method=method,
    )


def marked_core_key(
    substrate: Atoms | SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    method: Literal["bliss", "nauty"] = "bliss",
) -> str:
    """Return the canonical key of a substrate with marked site-core atoms.

    Two candidate site cores on a finite cluster or periodic cell receive the
    same key if and only if an automorphism of the substrate bond graph maps
    one core onto the other.
    """
    plain = _strip_to_atoms(substrate)
    n = len(plain)
    core = np.asarray(core_indices, dtype=np.int64).ravel()
    if core.size and (int(core.min()) < 0 or int(core.max()) >= n):
        raise IndexError(
            f"core_indices out of bounds for substrate of size {n}."
        )
    pairs = _bond_pairs(plain, parse_bonds=parse_bonds)
    cn = (
        np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
        if pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    colors = _CN_STRIDE * cn + np.asarray(plain.numbers, dtype=np.int64)
    if core.size:
        colors[np.unique(core)] += _CORE_OFFSET
    return _canonical_digest(n, pairs, colors, method=method)
