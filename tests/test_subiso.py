"""Tests for the backend-agnostic subgraph isomorphism."""

from typing import Any

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule
from ase.cluster import Octahedron

from graphatoms.system import Cluster, SysGraph, System
from graphatoms.system.subiso import (
    Algorithm,
    Backend,
    available_backends,
    node_colors,
    subgraph_isomorphisms,
)

# (backend, algorithm) pairs; non-igraph backends always run VF2.
CASES: list[tuple[Backend, Algorithm]] = [
    ("igraph", "lad"),
    ("igraph", "vf2"),
    ("rustworkx", "vf2"),
    ("networkx", "vf2"),
    ("rdkit", "vf2"),
]


def _skip_missing(backend: str) -> None:
    if backend not in available_backends():
        pytest.skip(f"{backend} is not installed")


TRIANGLE = [(0, 1), (1, 2), (0, 2)]
PATH3 = [(0, 1), (1, 2)]


@pytest.mark.parametrize("backend, algorithm", CASES)
def test_induced_vs_monomorphism(backend, algorithm) -> None:
    _skip_missing(backend)
    kw = {"backend": backend, "algorithm": algorithm}
    c = [1, 1, 1]
    # A path is a subgraph of a triangle but not an induced one.
    assert len(subgraph_isomorphisms(TRIANGLE, c, PATH3, c, **kw)) == 0
    mono = subgraph_isomorphisms(TRIANGLE, c, PATH3, c, induced=False, **kw)
    assert len(mono) == 6
    # Colours restrict the end points: only the two maps centred on 1.
    got = subgraph_isomorphisms(
        TRIANGLE, [1, 2, 1], PATH3, [1, 2, 1], induced=False, **kw
    )
    np.testing.assert_array_equal(got, [[0, 1, 2], [2, 1, 0]])


def test_lad_is_igraph_only() -> None:
    with pytest.raises(ValueError, match="LAD"):
        subgraph_isomorphisms(
            TRIANGLE, [1] * 3, PATH3, [1] * 3, backend="rdkit", algorithm="lad"
        )
    with pytest.raises(ValueError, match="Unknown backend"):
        bad: Any = "graphtool"
        subgraph_isomorphisms(TRIANGLE, [1] * 3, PATH3, [1] * 3, backend=bad)


def test_node_colors_combine_z_and_cn() -> None:
    c = node_colors(np.array([78, 78, 6]), np.array([9, 12, 9]))
    assert len(set(c.tolist())) == 3
    np.testing.assert_array_equal(node_colors(np.array([78, 6])), [78, 6])
    with pytest.raises(ValueError):
        node_colors(np.array([1]), np.array([300]))


def _pt_co() -> System:
    slab = fcc111("Pt", (4, 4, 4), vacuum=8.0)
    add_adsorbate(slab, molecule("CO"), 1.8, "ontop")
    return System.from_ase(slab)


def _shell(system: System, centre: int, depth: int) -> np.ndarray:
    idx = {centre}
    for _ in range(depth):
        idx |= set(system.get_neighbors(np.array(sorted(idx))).tolist())
    return np.array(sorted(idx))


def _targets_and_patterns():
    pt_co = _pt_co()
    carbon = int(np.flatnonzero(pt_co.numbers == 6)[0])
    octa = System.from_ase(Octahedron("Pt", 5, 1))
    vertex = int(np.argmin(octa.CN))
    surface = int(np.flatnonzero(octa.CN == 9)[0])
    return {
        "CO@Pt111": (pt_co, _shell(pt_co, carbon, 2)),
        "Pt-octa-vertex": (octa, _shell(octa, vertex, 1)),
        "Pt-octa-111": (octa, _shell(octa, surface, 1)),
    }


@pytest.fixture(scope="module")
def systems():
    return _targets_and_patterns()


@pytest.mark.parametrize("name", ["CO@Pt111", "Pt-octa-vertex", "Pt-octa-111"])
@pytest.mark.parametrize("induced", [True, False])
def test_backends_agree_row_by_row(systems, name, induced) -> None:
    system, sub = systems[name]
    pattern = Cluster.select(
        system, sub_idxs=sub, movefixtag=np.zeros(len(sub), dtype=int)
    )
    results = {}
    for backend, algorithm in CASES:
        if backend not in available_backends():
            continue
        results[(backend, algorithm)] = subgraph_isomorphisms(
            system.P,
            system.node_colors,
            pattern.P,
            pattern.node_colors,
            backend=backend,
            algorithm=algorithm,
            induced=induced,
        )
    ref = results[("igraph", "lad")]
    assert len(ref) > 0
    # The cut-out itself is one of the embeddings.
    assert any(np.array_equal(row, sub) for row in ref)
    for key, rows in results.items():
        np.testing.assert_array_equal(rows, ref, err_msg=str(key))


def test_molecules_agree() -> None:
    for name in ("H2O", "CH4", "C6H6"):
        mol = SysGraph.from_ase(molecule(name), parse_bonds={"method": "raw"})
        colours = mol.node_colors
        ref = None
        for backend, algorithm in CASES:
            if backend not in available_backends():
                continue
            rows = subgraph_isomorphisms(
                mol.P,
                colours,
                mol.P,
                colours,
                backend=backend,
                algorithm=algorithm,
            )
            # Self-matches are the colour-preserving automorphisms.
            assert len(rows) == mol.n_graph_automorphisms or name == "C6H6"
            if ref is None:
                ref = rows
            np.testing.assert_array_equal(rows, ref)


def test_cn_colour_separates_surface_sites(systems) -> None:
    system, _sub = systems["Pt-octa-vertex"]
    vertex = int(np.argmin(system.CN))
    pattern = Cluster.select(
        system, sub_idxs=np.array([vertex]), movefixtag=np.array([0])
    )
    by_z_cn = system.get_match_mode(pattern, only_count=True)
    by_z = system.get_match_mode(
        pattern, only_count=True, only_number_color=True
    )
    # Z+CN keeps only the atoms with the lowest CN; Z alone takes every Pt.
    assert by_z_cn == int(np.sum(system.CN.min() == system.CN))
    assert by_z_cn < by_z == system.natoms


@pytest.mark.parametrize("backend", ["rustworkx", "networkx", "rdkit"])
def test_get_match_mode_backend(systems, backend) -> None:
    _skip_missing(backend)
    system, sub = systems["CO@Pt111"]
    pattern = Cluster.select(
        system, sub_idxs=sub, movefixtag=np.zeros(len(sub), dtype=int)
    )
    ref = system.get_match_mode(pattern)
    got = system.get_match_mode(pattern, backend=backend)
    assert isinstance(ref, np.ndarray) and isinstance(got, np.ndarray)
    np.testing.assert_array_equal(got, ref)


def test_topological_disconnected_pattern_is_not_spatially_clipped() -> None:
    from ase import Atoms

    from graphatoms.system import SysGraph, System
    from graphatoms.system.subiso import CatalogMatcher

    # Two CO molecules 20 A apart vs. a pattern whose reference separation is
    # only 3 A: pure topological matching must still find it.
    tgt = System.from_ase(
        Atoms(
            "COCO",
            positions=[
                [0.0, 0.0, 0.0],
                [1.15, 0.0, 0.0],
                [20.0, 0.0, 0.0],
                [21.15, 0.0, 0.0],
            ],
        ),
        parse_atoms_is_outer_or_not=False,
    )
    pat = SysGraph.from_ase(
        Atoms(
            "COCO",
            positions=[
                [0.0, 0.0, 0.0],
                [1.15, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.15, 0.0, 0.0],
            ],
        )
    )
    pat = pat.model_copy(update={"coordination": pat.CN_MATRIX})
    m_direct = tgt.get_match_mode(pat, use_itlee=False, must_intersect=[0])
    assert isinstance(m_direct, np.ndarray) and len(m_direct) >= 1

    cat = CatalogMatcher({"two_co": pat})
    m_cat = cat.match_target(tgt, use_itlee=False, must_intersect=[0])
    assert "two_co" in m_cat
