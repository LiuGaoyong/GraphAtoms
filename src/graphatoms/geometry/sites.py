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
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.io.ase import AseAtomsAdaptor

    atoms = as_atoms(obj)
    if not atoms.pbc[:2].all():
        raise ValueError("pymatgen site finding needs a slab periodic in a, b.")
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
    sites: list[AdsorptionSite] = []
    for kind in positions:
        k = _PMG_SIZE.get(kind)
        for pos in found.get(kind, []):
            pos = np.asarray(pos, dtype=float)
            indices: np.ndarray = np.empty(0, dtype=int)
            if k is not None and len(surface):
                # The site sits `distance` above the plane of its atoms.
                foot = pos - distance * normal
                _, d = get_distances(
                    foot[None], atoms.positions[surface], atoms.cell, True
                )
                indices = surface[np.argsort(d[0], kind="stable")[:k]]
            sites.append(AdsorptionSite(kind, pos, indices, normal))
    return sites


@contextlib.contextmanager
def _numpy2_compat_for_acat() -> Iterator[None]:
    """Provide ``np.in1d`` (removed in NumPy 2) while acat runs.

    acat 2.0.3 still calls ``np.in1d``.  The alias is added only for the
    duration of the call and removed afterwards.
    """
    added = "in1d" not in np.__dict__
    if added:
        np.in1d = np.isin  # type: ignore[attr-defined]
    try:
        yield
    finally:
        if added:
            del np.in1d  # type: ignore[attr-defined]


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
