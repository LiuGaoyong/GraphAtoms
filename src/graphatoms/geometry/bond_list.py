import warnings
from typing import Literal

import numpy as np
from arrayff.neighbors import neighbor_list
from ase import Atoms
from ase.data import covalent_radii as COV_R
from pymatgen.core.structure import Molecule, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from scipy import sparse as sp

from graphatoms.utils.parser import DictConfig, hydra_parse

try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from pymatgen.analysis.graphs import MoleculeGraph, StructureGraph
        from pymatgen.analysis.local_env import NearNeighbors  # type: ignore
except ImportError:
    # moved to the pymatgen.core.local_env. This stub will be removed v2027.1
    from pymatgen.core.graphs import MoleculeGraph, StructureGraph
    from pymatgen.core.local_env import NearNeighbors  # type: ignore

__all__ = ["bond_list"]


def bond_list(
    atoms: Atoms,
    method: str | Literal["raw", "pymatgen"] = "raw",
    cfg: DictConfig | None = None,
    infer_order: bool = False,
) -> sp.csr_matrix:
    """Compute the bond adjacency matrix of an Atoms object.

    Args:
        atoms: ASE Atoms object.
        method: "raw" (covalent radii) or "pymatgen" (nearest neighbor strategy).
        cfg: Hydra config for the method. For "raw": ``plus_factor`` (Å,
            default 0.3) and ``multiply_factor`` (default 1.0); a pair is bonded
            when ``d < (r_i + r_j) * multiply_factor + plus_factor``. For
            "pymatgen": a ``_target_`` naming a ``NearNeighbors`` class.
        infer_order: whether infer bond order. Not implemented.

    Returns:
        A ``(natoms, natoms)`` integer CSR matrix. Each bond is stored once
        (``i < j`` for the "raw" method), so use ``m + m.T`` for a symmetric
        view.
    """  # noqa: E501
    if cfg is None:
        cfg = DictConfig({})
    if infer_order:
        raise NotImplementedError("infer_order is not implemented now.")
    n = len(atoms)
    is_nonperiodic = np.sum(atoms.cell.array.any(1) & atoms.pbc) == 0
    if n == 0 or (n == 1 and is_nonperiodic):
        return sp.csr_matrix((n, n), dtype=int)

    if method == "raw":
        plus_factor = cfg.get("plus_factor", 0.3)
        multiply_factor = cfg.get("multiply_factor", 1.0)
        # Upper bound of every possible `deq` below (plus a tiny margin for
        # rounding), so no pair that passes `d < deq` is cut off early.
        max_cov = float(np.max(COV_R[atoms.numbers]))
        max_d: float = 2 * max_cov * multiply_factor + plus_factor + 1e-6
        if not np.isfinite(max_d):
            # Unbounded `deq`: keep the historical search radius.
            max_d = 2 * max_cov + 5
        # A pair needs 1e-3 < d < deq; when every deq is below 1e-3 no bond
        # exists, and a tiny positive radius keeps neighbor_list valid.
        max_d = max(max_d, 1e-3)
        i, j, d = neighbor_list(
            "ijd",
            atoms,
            max_d,
            self_interaction=False,
            bothways=False,
        )
        deq = COV_R[atoms.numbers[i]] + COV_R[atoms.numbers[j]]
        deq = deq * multiply_factor + plus_factor
        mask = np.logical_and(1e-3 < d, d < deq)
        edges = np.column_stack([i[mask], j[mask]])
    elif method == "pymatgen":
        nn = str(cfg.get("_target_", "")).split(".")[-1]
        if (
            is_nonperiodic
            and nn
            in (
                "VoronoiNN",
                "IsayevNN",
                "CrystalNN",
                "MinimumVIRENN",
                "BrunnerNNReal",
                "BrunnerNNRelative",
                "BrunnerNNReciprocal",
            )
        ) or (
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

        obj: Molecule | Structure = AseAtomsAdaptor.get_structure(
            atoms=atoms,  # type: ignore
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
    matrix = sp.csr_matrix(
        (np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
        shape=(n, n),
        dtype=bool,
    )
    return sp.csr_matrix(matrix, dtype=int)
