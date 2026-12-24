from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
from ase.data import covalent_radii as COV_R

if TYPE_CHECKING:
    from ase import Atoms
    from scipy import sparse as sp

    from graphatoms.utils.parser import DictConfig

__all__ = ["bond_list", "bond_pairs_raw"]

_VORONOI_PYMATGEN_NNS = frozenset(
    {
        "VoronoiNN",
        "IsayevNN",
        "CrystalNN",
        "MinimumVIRENN",
        "BrunnerNNReal",
        "BrunnerNNRelative",
        "BrunnerNNReciprocal",
    }
)


def _normalize_pair_overrides(
    pair_overrides: Mapping[tuple[int, int], float] | None,
) -> dict[tuple[int, int], float]:
    """Normalize ``(Z_a, Z_b) -> cutoff`` overrides to ordered integer keys."""
    if not pair_overrides:
        return {}
    out: dict[tuple[int, int], float] = {}
    for pair_key, val in pair_overrides.items():
        if len(pair_key) != 2:
            raise ValueError(
                f"pair_overrides keys must be (Z1, Z2) pairs, got {pair_key!r}."
            )
        z1, z2 = int(pair_key[0]), int(pair_key[1])
        cut = float(val)
        if cut < 0.0 or not np.isfinite(cut):
            raise ValueError(
                f"pair_overrides cutoff must be finite >= 0, got {val!r}."
            )
        lo, hi = (z1, z2) if z1 <= z2 else (z2, z1)
        out[(lo, hi)] = cut
    return out


def _apply_pair_overrides(
    deq: np.ndarray,
    z_i: np.ndarray,
    z_j: np.ndarray,
    overrides: dict[tuple[int, int], float],
) -> np.ndarray:
    """Apply element-pair cutoff overrides to ``deq`` in-place."""
    if not overrides or deq.size == 0:
        return deq
    z_lo = np.minimum(z_i, z_j)
    z_hi = np.maximum(z_i, z_j)
    out = deq.copy()
    for (za, zb), cut in overrides.items():
        hit = (z_lo == za) & (z_hi == zb)
        if np.any(hit):
            out[hit] = cut
    return out


@overload
def _bond_pairs_raw(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    cfg: Mapping[str, object] | None = None,
    workers: int = 1,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: Literal[False] = False,
) -> np.ndarray: ...


@overload
def _bond_pairs_raw(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    cfg: Mapping[str, object] | None = None,
    workers: int = 1,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def _bond_pairs_raw(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    *,
    cfg: Mapping[str, object] | None = None,
    workers: int = 1,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    return_distances: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return deduplicated sorted ``int32 (E, 2)`` pairs for ``method='raw'``.

    When ``return_distances=True``, also returns the shortest MIC bond distance
    ``float32 (E,)`` for each pair in a single neighbour pass.

    Falls back to ``ase.neighborlist.primitive_neighbor_list`` when a periodic
    cell has linearly dependent lattice vectors (rank-deficient cell).
    """
    nums = np.asarray(numbers, dtype=int)
    pos = np.asarray(positions, dtype=float)
    cell_arr = np.asarray(cell, dtype=float)
    pbc_arr = np.asarray(pbc, dtype=bool).reshape(3)
    n = len(nums)
    if n > 0 and (int(nums.min()) < 0 or int(nums.max()) >= len(COV_R)):
        raise ValueError(
            f"Atomic numbers must lie in [0, {len(COV_R) - 1}], "
            f"got [{int(nums.min())}, {int(nums.max())}]."
        )
    is_nonperiodic = int(np.sum(cell_arr.any(1) & pbc_arr)) == 0
    if n == 0 or (n == 1 and is_nonperiodic):
        empty_p = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty_p, np.empty(0, dtype=np.float32)
        return empty_p

    plus_factor = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))  # type: ignore[arg-type]
    multiply_factor = (
        1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))  # type: ignore[arg-type]
    )
    if not np.isfinite(plus_factor) or not np.isfinite(multiply_factor):
        raise ValueError(
            f"plus_factor ({plus_factor!r}) and multiply_factor "
            f"({multiply_factor!r}) must be finite numbers."
        )
    if multiply_factor < 0.0:
        raise ValueError(
            f"multiply_factor must be non-negative, got {multiply_factor!r}."
        )
    cfg_overrides = (
        None if cfg is None else cfg.get("pair_overrides")  # type: ignore[arg-type]
    )
    overrides = _normalize_pair_overrides(
        pair_overrides if pair_overrides is not None else cfg_overrides  # type: ignore[arg-type]
    )
    max_cov = float(np.max(COV_R[nums]))
    max_d: float = 2 * max_cov * multiply_factor + plus_factor + 1e-6
    if overrides:
        max_d = max(max_d, max(overrides.values()) + 1e-6)
    max_d = max(max_d, 1e-3)

    from graphatoms.geometry.neighbors import mic_self_pairs_within
    from graphatoms.utils._arrayff import get_arrayff_neighbors

    aff_nbr = get_arrayff_neighbors()
    use_aff_nl = (
        aff_nbr is not None
        and workers == 1
        and n >= 32
        and hasattr(aff_nbr, "neighbor_list")
    )
    i: np.ndarray | None = None
    j: np.ndarray | None = None
    d: np.ndarray | None = None
    if use_aff_nl:
        try:
            from ase import Atoms as AseAtoms

            tmp_atoms = AseAtoms(
                numbers=nums,
                positions=pos,
                cell=cell_arr if not is_nonperiodic else None,
                pbc=pbc_arr if not is_nonperiodic else False,
            )
            i_nl, j_nl, d_nl = aff_nbr.neighbor_list(  # type: ignore[union-attr]
                "ijd",
                tmp_atoms,
                cutoff=max_d,
                self_interaction=False,
                bothways=False,
                backend="auto",
            )
            i = np.asarray(i_nl, dtype=np.intp)
            j = np.asarray(j_nl, dtype=np.intp)
            d = np.asarray(d_nl, dtype=float)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            i = j = d = None

    if i is None or j is None or d is None:
        if is_nonperiodic:
            i, j, d = mic_self_pairs_within(
                pos,
                cell=cell_arr,
                pbc=False,
                cutoff=max_d,
                workers=workers,
            )
        else:
            try:
                i, j, d = mic_self_pairs_within(
                    pos,
                    cell=cell_arr,
                    pbc=pbc_arr,
                    cutoff=max_d,
                    workers=workers,
                )
            except ValueError:
                from ase.neighborlist import primitive_neighbor_list

                try:
                    i, j, d = primitive_neighbor_list(
                        "ijd",
                        pbc=pbc_arr,
                        cell=cell_arr,
                        positions=pos,
                        cutoff=max_d,
                    )
                except np.linalg.LinAlgError as err:
                    raise ValueError(
                        "The periodic cell vectors are linearly dependent."
                    ) from err
    assert i is not None and j is not None and d is not None  # noqa: S101
    if i.size == 0:
        empty_p = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty_p, np.empty(0, dtype=np.float32)
        return empty_p
    z_i = nums[i]
    z_j = nums[j]
    deq = (COV_R[z_i] + COV_R[z_j]) * multiply_factor + plus_factor
    if overrides:
        deq = _apply_pair_overrides(deq, z_i, z_j, overrides)
    mask = (d > 1e-3) & (d < deq)
    i, j = i[mask], j[mask]
    d_keep = d[mask] if return_distances else None
    del d, deq, mask
    if i.size == 0:
        empty_p = np.empty((0, 2), dtype=np.int32)
        if return_distances:
            return empty_p, np.empty(0, dtype=np.float32)
        return empty_p
    lo = np.minimum(i, j).astype(np.int32, copy=False)
    hi = np.maximum(i, j).astype(np.int32, copy=False)
    del i, j
    key = lo.astype(np.int64) * n + hi.astype(np.int64)
    if return_distances:
        assert d_keep is not None  # noqa: S101 - type narrowing
        order = np.lexsort((d_keep, key))
        key_sorted = key[order]
        first = np.empty(len(order), dtype=bool)
        first[0] = True
        first[1:] = key_sorted[1:] != key_sorted[:-1]
        sel = order[first]
        pairs = np.column_stack([lo[sel], hi[sel]])
        dists = d_keep[sel].astype(np.float32)
        return pairs, dists
    _, first_idx = np.unique(key, return_index=True)
    del key
    return np.column_stack([lo[first_idx], hi[first_idx]])


bond_pairs_raw = _bond_pairs_raw


def _prepare_pymatgen_periodic_atoms(
    atoms: Atoms, *, force_3d_pbc: bool
) -> Atoms:
    """Orthogonalize and pad non-periodic axes with generous vacuum."""
    work = atoms.copy()
    cell_arr = np.asarray(work.cell.array, dtype=float)
    periodic = np.asarray(work.pbc, dtype=bool).reshape(3) & cell_arr.any(
        axis=1
    )
    if not bool(periodic.all()):
        from graphatoms.geometry._neighbors_builtin import (
            _ensure_orthogonal_pbc_cell,
        )

        ortho, shift = _ensure_orthogonal_pbc_cell(
            cell_arr,
            periodic,
            work.positions,
            min_vacuum=20.0,
            shift_to_box=True,
        )
        if np.any(shift != 0.0):
            work.positions = np.asarray(work.positions, dtype=float) + shift
        work.set_cell(ortho, scale_atoms=False)
    if force_3d_pbc:
        work.pbc = True
    return work


def bond_list(
    atoms: Atoms,
    method: str | Literal["raw", "pymatgen"] = "raw",
    cfg: DictConfig | None = None,
    infer_order: bool = False,
    *,
    workers: int = 1,
) -> sp.csr_matrix:
    """Compute the bond adjacency matrix of an Atoms object.

    Args:
        atoms: ASE Atoms object.
        method: "raw" (covalent radii) or "pymatgen" (nearest-neighbor
            strategy).
        cfg: Hydra config for the method. For "raw": ``plus_factor`` (A,
            default 0.3) and ``multiply_factor`` (default 1.0); a pair is bonded
            when ``d < (r_i + r_j) * multiply_factor + plus_factor``. For
            "pymatgen": a ``_target_`` naming a ``NearNeighbors`` class.
        infer_order: whether infer bond order. Not implemented.
        workers: number of worker threads for the "raw" neighbour search
            (``1`` runs serially, ``<= 0`` uses all CPUs).

    Returns:
        A ``(natoms, natoms)`` binary integer CSR matrix (every stored entry
        is ``1``). Each bond is stored once (``i <= j``; ``i < j`` unless a
        tiny periodic cell produces a periodic self-image), so use ``m + m.T``
        for a symmetric view.
    """
    if infer_order:
        raise NotImplementedError("infer_order is not implemented now.")
    from scipy import sparse as sp

    n = len(atoms)
    is_nonperiodic = np.sum(atoms.cell.array.any(1) & atoms.pbc) == 0
    if n == 0 or (n == 1 and is_nonperiodic):
        return sp.csr_matrix((n, n), dtype=int)

    if method == "raw":
        edges = _bond_pairs_raw(
            atoms.numbers,
            atoms.positions,
            atoms.cell.array,
            atoms.pbc,
            cfg=cfg,
            workers=workers,
        )
        if len(edges) == 0:
            return sp.csr_matrix((n, n), dtype=int)
        return sp.csr_matrix(
            (np.ones(len(edges), dtype=int), (edges[:, 0], edges[:, 1])),
            shape=(n, n),
            dtype=int,
        )
    if method == "pymatgen":
        # Lazy imports: pymatgen/hydra are heavy and not needed for "raw".
        from omegaconf import DictConfig
        from pymatgen.core.structure import Molecule, Structure
        from pymatgen.io.ase import AseAtomsAdaptor

        from graphatoms.utils.parser import hydra_parse

        if cfg is None:
            cfg = DictConfig({})
        elif isinstance(cfg, Mapping):
            cfg = DictConfig(dict(cfg))
        try:
            from pymatgen.analysis.local_env import (  # type: ignore
                NearNeighbors,
            )
        except ImportError:
            from pymatgen.core.local_env import (  # type: ignore
                NearNeighbors,
            )
        from pymatgen.analysis.graphs import (
            MoleculeGraph,
            StructureGraph,
        )

        nn = str(cfg.get("_target_", "")).split(".")[-1]
        if (is_nonperiodic and nn in _VORONOI_PYMATGEN_NNS) or (
            not is_nonperiodic
            and nn
            in (
                "CovalentBondNN",
                "OpenBabelNN",
            )
        ):
            raise RuntimeError(
                f"The pymatgen of `{nn}` is not supported for "
                f"{'non' if is_nonperiodic else ''}periodic system."
            )
        if nn == "CutOffDictNN":
            raise RuntimeError(
                "The pymatgen.core.local_env.CutOffDictNN is not supported."
            )

        work_atoms = (
            atoms
            if is_nonperiodic
            else _prepare_pymatgen_periodic_atoms(
                atoms, force_3d_pbc=(nn in _VORONOI_PYMATGEN_NNS)
            )
        )
        obj: Molecule | Structure = AseAtomsAdaptor.get_structure(
            atoms=work_atoms,  # type: ignore
            cls=(Molecule if is_nonperiodic else Structure),
        )
        Graph = MoleculeGraph if is_nonperiodic else StructureGraph
        strategy: NearNeighbors = hydra_parse(cfg, NearNeighbors)
        g = Graph.from_local_env_strategy(obj, strategy)  # type: ignore[arg-type]
        edges = np.asarray(list(g.graph.edges(data=False)), dtype=int)
        edges = edges.reshape(-1, 2)
    else:
        raise ValueError(
            f"The method of `{method}` is not supported. "
            "Please use `raw` or `pymatgen`."
        )
    if len(edges) == 0:
        return sp.csr_matrix((n, n), dtype=int)
    lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64, copy=False)
    hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64, copy=False)
    # Deduplicate parallel MultiDiGraph periodic edges so entries stay binary 1.
    key = lo * n + hi
    _, first_idx = np.unique(key, return_index=True)
    lo = lo[first_idx]
    hi = hi[first_idx]
    return sp.csr_matrix(
        (np.ones(len(lo), dtype=int), (lo, hi)),
        shape=(n, n),
        dtype=int,
    )
