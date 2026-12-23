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
import threading
import warnings
from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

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
    if atoms.cell.rank < 3:
        from graphatoms.geometry._neighbors_builtin import (
            _orthogonal_periodic_cell,
        )

        cell_arr = np.asarray(atoms.cell.array, dtype=float)
        periodic = orig_pbc & cell_arr.any(axis=1)
        ortho = _orthogonal_periodic_cell(cell_arr, periodic)
        pos = np.asarray(atoms.positions, dtype=float)
        for axis in range(3):
            if not periodic[axis]:
                unit = ortho[axis] / max(
                    float(np.linalg.norm(ortho[axis])), 1e-12
                )
                proj = pos @ unit if len(pos) else np.zeros(1)
                span = float(proj.max() - proj.min()) if len(pos) else 0.0
                ortho[axis] = unit * max(span + 20.0, 20.0)
        atoms.set_cell(ortho, scale_atoms=False)
    atoms.pbc = True
    finder = AdsorbateSiteFinder(
        AseAtomsAdaptor.get_structure(atoms)  # type: ignore
    )
    found = finder.find_adsorption_sites(
        distance=distance,
        symm_reduce=symm_reduce,
        near_reduce=near_reduce,
        positions=list(positions),
        no_obtuse_hollow=no_obtuse_hollow,
    )
    props = finder.slab.site_properties["surface_properties"]
    surface = np.flatnonzero(np.asarray(props) == "surface")
    normal = np.asarray(finder.mvec, dtype=float)
    raw_sites: list[tuple[str, np.ndarray, int | None]] = []
    for kind in positions:
        k = _PMG_SIZE.get(kind)
        for pos in found.get(kind, []):
            raw_sites.append((kind, np.asarray(pos, dtype=float), k))

    indices_list: list[np.ndarray] = [np.empty(0, dtype=int) for _ in raw_sites]
    if len(surface):
        need = [
            (idx, k) for idx, (_, _, k) in enumerate(raw_sites) if k is not None
        ]
        if need:
            feet = np.asarray(
                [raw_sites[idx][1] - distance * normal for idx, _ in need]
            )
            _, d = get_distances(
                feet, atoms.positions[surface], atoms.cell, orig_pbc
            )
            for (idx, k), row in zip(need, d, strict=True):
                indices_list[idx] = surface[np.argsort(row, kind="stable")[:k]]
    sites: list[AdsorptionSite] = []
    for (kind, pos, _), indices in zip(raw_sites, indices_list, strict=True):
        sites.append(AdsorptionSite(kind, pos, indices, normal))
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
