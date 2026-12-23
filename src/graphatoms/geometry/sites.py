"""Adsorption site enumeration through pymatgen or acat.

Both backends return the same :class:`AdsorptionSite` records, so results
can be compared or swapped:

* :func:`find_sites_pymatgen` wraps pymatgen's ``AdsorbateSiteFinder``
  (installed with the package).  Site kinds are ``"ontop"``, ``"bridge"``
  and ``"hollow"``.  pymatgen triangulates the surface, so on square (100)
  facets the four-fold hollows come out as an extra diagonal ``"bridge"``.
* :func:`find_sites_acat` wraps acat (``pip install graphatoms[acat]``).
  Kinds follow acat: ``"ontop"``, ``"bridge"``, ``"fcc"``, ``"hcp"``,
  ``"4fold"``, ... .  Cluster sites need acat's optional ``asap3``.

Positions lie on the surface plane by default (``distance=0`` for
pymatgen); ``indices`` lists the surface atoms that form each site.
"""

import contextlib
import importlib.util
import itertools
import threading
import warnings
from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np
from ase import Atoms

from graphatoms.geometry.compare import _HasAse, as_atoms

__all__ = ["AdsorptionSite", "find_sites_acat", "find_sites_pymatgen"]

# Number of surface atoms forming each pymatgen site kind.
_PMG_SIZE = {"ontop": 1, "bridge": 2, "hollow": 3}


class AdsorptionSite:
    """One adsorption site.

    Attributes:
        kind: Site type, e.g. ``"ontop"``, ``"bridge"``, ``"fcc"``.
        position: Cartesian position, shape ``(3,)``.
        indices: Indices of the surface atoms forming the site (sorted).
        normal: Unit surface normal, or ``None`` when unknown.
    """

    __slots__ = ("indices", "kind", "normal", "position")

    def __init__(
        self,
        kind: str,
        position: np.ndarray,
        indices: Sequence[int] | np.ndarray,
        normal: np.ndarray | None = None,
    ) -> None:
        self.kind = str(kind)
        self.position = np.asarray(position, dtype=float).reshape(3)
        self.indices = np.sort(np.asarray(indices, dtype=int).ravel())
        self.normal = (
            None if normal is None else np.asarray(normal, float).reshape(3)
        )

    def __repr__(self) -> str:
        return (
            f"AdsorptionSite(kind={self.kind!r}, "
            f"indices={self.indices.tolist()}, "
            f"position={np.round(self.position, 3).tolist()})"
        )


def find_sites_pymatgen(
    obj: Atoms | _HasAse,
    *,
    distance: float = 0.0,
    symm_reduce: float = 0.0,
    near_reduce: float = 0.01,
    positions: Sequence[str] = ("ontop", "bridge", "hollow"),
    no_obtuse_hollow: bool = True,
) -> list[AdsorptionSite]:
    """Enumerate adsorption sites of a slab with pymatgen.

    Args:
        obj: Periodic slab with the surface normal along the third cell axis.
        distance: Height of the reported position above the surface plane.
        symm_reduce: Symmetry tolerance; ``0`` keeps every site, a positive
            value keeps one site per symmetry class (pymatgen's default is
            ``0.01``).
        near_reduce: Merge sites closer than this distance.
        positions: Site kinds to search.
        no_obtuse_hollow: Drop hollows of obtuse surface triangles.

    Returns:
        list[AdsorptionSite]: sites in pymatgen's order.
    """
    warnings.warn(
        "graphatoms.geometry.find_sites_pymatgen is deprecated; use "
        "adsorption.geometry.PymatgenSites instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = as_atoms(obj)
    if not atoms.pbc[:2].all():
        raise ValueError("pymatgen site finding needs a slab periodic in a, b.")
    orig_pbc = np.asarray(atoms.pbc, dtype=bool).copy()
    cell_arr = np.asarray(atoms.cell.array, dtype=float)
    periodic = orig_pbc & cell_arr.any(axis=1)
    shift = np.zeros(3, dtype=float)
    work = atoms.copy()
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
    work.pbc = True
    finder = AdsorbateSiteFinder(
        AseAtomsAdaptor.get_structure(work)  # type: ignore
    )
    req_positions = list(positions)
    explicit_kinds = [k for k in req_positions if k != "all"]
    has_all = "all" in req_positions
    query_positions = (
        ["ontop", "bridge", "hollow"]
        if (has_all and not explicit_kinds)
        else explicit_kinds
    )
    found = finder.find_adsorption_sites(
        distance=distance,
        symm_reduce=symm_reduce,
        near_reduce=near_reduce,
        positions=query_positions,
        no_obtuse_hollow=no_obtuse_hollow,
    )
    props = finder.slab.site_properties["surface_properties"]
    surface = np.flatnonzero(np.asarray(props) == "surface")
    normal = np.asarray(finder.mvec, dtype=float)
    raw_sites: list[tuple[str, np.ndarray, int | None]] = []
    for kind in query_positions:
        k = _PMG_SIZE.get(kind)
        for pos in found.get(kind, []):
            raw_sites.append((kind, np.asarray(pos, dtype=float), k))

    indices_list: list[np.ndarray] = [np.empty(0, dtype=int) for _ in raw_sites]
    if len(surface) and raw_sites:
        from graphatoms.geometry.neighbors import MICKDTree

        surf_pos = np.asarray(work.positions[surface], dtype=float)
        # Choose a search cutoff large enough to capture periodic images even
        # for 1x1 unit cells.
        a_norm = float(np.linalg.norm(work.cell.array[0]))
        b_norm = float(np.linalg.norm(work.cell.array[1]))
        search_cut = max(6.0, 1.5 * max(a_norm, b_norm))
        tree = MICKDTree(
            surf_pos,
            cell=work.cell.array,
            pbc=periodic,
            cutoff=search_cut,
        )
        feet = np.asarray(
            [pos - distance * normal for _, pos, _ in raw_sites], dtype=float
        )
        src, tgt, dist, disp = tree.query_all_images(feet, cutoff=search_cut)
        per_site: list[list[tuple[float, int, np.ndarray]]] = [
            [] for _ in raw_sites
        ]
        for s_i, t_i, d_val, dv in zip(
            src.tolist(), tgt.tolist(), dist.tolist(), disp, strict=True
        ):
            per_site[s_i].append((d_val, int(surface[t_i]), feet[s_i] + dv))
        for idx, (_, _, k) in enumerate(raw_sites):
            if k is None:
                continue
            cands = per_site[idx]
            if not cands:
                continue
            cands.sort(key=lambda item: (item[0], item[1]))
            foot = feet[idx]
            if k == 1:
                indices_list[idx] = np.asarray([cands[0][1]], dtype=int)
                continue
            top_cands = cands[: min(len(cands), 10)]
            if k == 2:
                # Detect 4-fold hollow sites on square facets (reported as
                # diagonal "bridge" by pymatgen) where 4 corner atoms are
                # equidistant from the foot and centered at the foot.
                d0 = top_cands[0][0]
                equi = [c for c in top_cands if c[0] <= d0 + 0.05]
                if len(equi) == 4:
                    mean4 = np.mean([c[2] for c in equi], axis=0)
                    if float(np.linalg.norm(mean4 - foot)) < 0.05:
                        indices_list[idx] = np.asarray(
                            [c[1] for c in equi], dtype=int
                        )
                        continue
                best_key: tuple[float, float] = (float("inf"), float("inf"))
                best_pair: tuple[int, int] | None = None
                for p, q in itertools.combinations(range(len(top_cands)), 2):
                    if (
                        float(np.linalg.norm(top_cands[p][2] - top_cands[q][2]))
                        < 1e-4
                    ):
                        continue
                    mid = 0.5 * (top_cands[p][2] + top_cands[q][2])
                    err = float(np.linalg.norm(mid - foot))
                    # Break exact midpoint ties (e.g. next-nearest opposite
                    # pair on hexagonal (111)) by preferring the closest pair.
                    score = (
                        0.0 if err < 1e-3 else round(err, 3),
                        top_cands[p][0] + top_cands[q][0],
                    )
                    if err < 0.15 and score < best_key:
                        best_key = score
                        best_pair = (top_cands[p][1], top_cands[q][1])
                if best_pair is not None:
                    indices_list[idx] = np.asarray(best_pair, dtype=int)
                else:
                    indices_list[idx] = np.asarray(
                        [c[1] for c in top_cands[:k]], dtype=int
                    )
            elif k == 3:
                best_key3: tuple[float, float] = (float("inf"), float("inf"))
                best_tri: tuple[int, int, int] | None = None
                for p, q, r in itertools.combinations(range(len(top_cands)), 3):
                    cent = (
                        top_cands[p][2] + top_cands[q][2] + top_cands[r][2]
                    ) / 3.0
                    err = float(np.linalg.norm(cent - foot))
                    score3 = (
                        0.0 if err < 1e-3 else round(err, 3),
                        top_cands[p][0] + top_cands[q][0] + top_cands[r][0],
                    )
                    if err < 0.15 and score3 < best_key3:
                        best_key3 = score3
                        best_tri = (
                            top_cands[p][1],
                            top_cands[q][1],
                            top_cands[r][1],
                        )
                if best_tri is not None:
                    indices_list[idx] = np.asarray(best_tri, dtype=int)
                else:
                    indices_list[idx] = np.asarray(
                        [c[1] for c in top_cands[:k]], dtype=int
                    )
    sites: list[AdsorptionSite] = []
    for (kind, pos, _), indices in zip(raw_sites, indices_list, strict=True):
        sites.append(AdsorptionSite(kind, pos - shift, indices, normal))
    return sites


_ACAT_PATCH_LOCK = threading.Lock()
_ACAT_PATCH_DEPTH = 0
_ACAT_PATCH_ADDED = False


@contextlib.contextmanager
def _numpy2_compat_for_acat() -> Iterator[None]:
    """Provide ``np.in1d`` (removed in NumPy 2) while acat runs.

    acat 2.0.3 still calls ``np.in1d``.  The alias is added only for the
    duration of the call and removed afterwards.  A module lock with a
    reference count makes concurrent calls thread-safe so one thread never
    deletes ``np.in1d`` while another is still inside acat.
    """
    global _ACAT_PATCH_DEPTH, _ACAT_PATCH_ADDED
    with _ACAT_PATCH_LOCK:
        if not _ACAT_PATCH_ADDED and "in1d" not in np.__dict__:
            np.in1d = np.isin  # type: ignore[attr-defined]
            _ACAT_PATCH_ADDED = True
        _ACAT_PATCH_DEPTH += 1
    try:
        yield
    finally:
        with _ACAT_PATCH_LOCK:
            _ACAT_PATCH_DEPTH -= 1
            if _ACAT_PATCH_DEPTH == 0 and _ACAT_PATCH_ADDED:
                with contextlib.suppress(AttributeError):
                    del np.in1d  # type: ignore[attr-defined]
                _ACAT_PATCH_ADDED = False


def find_sites_acat(
    obj: Atoms | _HasAse,
    *,
    kind: Literal["slab", "cluster"] = "slab",
    surface: str | None = None,
    **kwargs,
) -> list[AdsorptionSite]:
    """Enumerate adsorption sites with acat.

    Args:
        obj: A slab (``kind="slab"``) or a nanoparticle (``"cluster"``).
        kind: Which acat class to use.
        surface: Slab facet such as ``"fcc111"`` or ``"fcc100"``; required
            for slabs.
        **kwargs: Passed to ``SlabAdsorptionSites`` or
            ``ClusterAdsorptionSites``.

    Raises:
        ImportError: if acat (or ``asap3`` for clusters) is missing.
        ValueError: for a slab without ``surface``.
    """
    warnings.warn(
        "graphatoms.geometry.find_sites_acat is deprecated; use "
        "adsorption.geometry.AcatSites instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        import acat  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "acat site finding needs `pip install graphatoms[acat]`."
        ) from e
    atoms = as_atoms(obj)
    with _numpy2_compat_for_acat():
        from acat.adsorption_sites import (
            ClusterAdsorptionSites,
            SlabAdsorptionSites,
        )

        if kind == "slab":
            if surface is None:
                raise ValueError("acat slabs need `surface`, e.g. 'fcc111'.")
            finder = SlabAdsorptionSites(atoms, surface=surface, **kwargs)
        elif kind == "cluster":
            if importlib.util.find_spec("asap3") is None:
                raise ImportError(
                    "acat ClusterAdsorptionSites needs `asap3`, which is not "
                    "installed."
                )
            finder = ClusterAdsorptionSites(atoms, **kwargs)
        else:
            raise ValueError(f"kind must be 'slab' or 'cluster', got {kind!r}.")
        raw = finder.get_sites()
    return [
        AdsorptionSite(s["site"], s["position"], s["indices"], s.get("normal"))
        for s in raw
    ]
