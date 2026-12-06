"""Regression tests: user input errors raise ValueError, not AssertionError.

These checks used to be ``assert`` statements. They were skipped under
``python -O`` and raised ``AssertionError`` instead of ``ValueError``.
"""

from typing import Any, cast

import numpy as np
import pytest
from ase.build import molecule
from ase.cluster import Octahedron
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from graphatoms.geometry.mic import find_mic
from graphatoms.geometry.rotation import rotate
from graphatoms.system import Cluster, SysGraph, System
from graphatoms.system.bonds import (
    BondGraph,
    _subgraph_edges,
    chordless_cycles,
    matchmode2nmatch,
)
from graphatoms.system.system import analysis_site


@pytest.fixture(scope="module")
def water() -> SysGraph:
    return SysGraph.from_ase(molecule("H2O"))


@pytest.fixture(scope="module")
def pd_system() -> System:
    return System.from_ase(
        Octahedron("Pd", 3, 1),
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )


def _graph_dict(obj: SysGraph) -> dict:
    return obj.to_dict(exclude_none=True)


def test_coordination_length_mismatch(water: SysGraph) -> None:
    dct = _graph_dict(water) | {"coordination": np.array([1, 2])}
    with pytest.raises(ValidationError, match="coordination"):
        BondGraph.from_dict(dct)


def test_pair_must_have_two_columns(water: SysGraph) -> None:
    dct = _graph_dict(water) | {"pair": np.array([[0, 1, 2]])}
    with pytest.raises(ValidationError):
        BondGraph.from_dict(dct)


def test_pair_index_out_of_range(water: SysGraph) -> None:
    # igraph used to add the missing vertices silently.
    dct = _graph_dict(water) | {"pair": np.array([[0, 5]])}
    with pytest.raises(ValidationError, match="outside"):
        BondGraph.from_dict(dct)


def test_connected_components_order() -> None:
    # Two waters and one O2: sizes 3, 3, 2; ties keep label order.
    w = molecule("H2O")
    o2 = molecule("O2")
    pos = np.concatenate(
        [w.positions, w.positions + 10.0, o2.positions + np.array([0, 20, 0])]
    )
    num = np.concatenate([w.numbers, w.numbers, o2.numbers])
    sys_ = System.from_dict(
        {"numbers": num, "positions": pos}, parse_bonds={"method": "raw"}
    )
    comps = [c.tolist() for c in sys_.connected_components]
    assert comps == [[0, 1, 2], [3, 4, 5], [6, 7]]


def test_bond_attribute_length_mismatch(water: SysGraph) -> None:
    assert water.nbonds == 2
    dct = _graph_dict(water) | {"distance": np.array([1.0, 1.0, 1.0])}
    with pytest.raises(ValidationError, match="Invalid shape for `distance`"):
        SysGraph.from_dict(dct)


def test_system_rejects_coordination(water: SysGraph) -> None:
    dct = _graph_dict(water) | {"coordination": water.CN}
    with pytest.raises(ValidationError, match="coordination"):
        System.from_dict(dct)


def test_bondgraph_match_mode_roles(pd_system: System) -> None:
    pattern = Cluster.select(
        pd_system, sub_idxs=np.array([0]), movefixtag=np.array([0])
    )
    with pytest.raises(ValueError, match="non-CN"):
        BondGraph.get_match_mode(pattern, pattern)
    with pytest.raises(ValueError, match="has-CN"):
        BondGraph.get_match_mode(pd_system, pd_system)


def test_chordless_cycles_rejects_bad_input(pd_system: System) -> None:
    g = pd_system.get_igraph()
    with pytest.raises(ValueError, match="max_ncore"):
        chordless_cycles(g, max_ncore=7)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch"):
        chordless_cycles(g, batch=[pd_system.natoms + 5])


def test_subgraph_edges_rejects_bad_index(pd_system: System) -> None:
    with pytest.raises(ValueError, match="active"):
        _subgraph_edges(pd_system.get_igraph(), [pd_system.natoms])


def test_matchmode2nmatch_requires_2d() -> None:
    with pytest.raises(ValueError, match="2D"):
        matchmode2nmatch(np.arange(3))


def test_cluster_movefixtag_length(pd_system: System) -> None:
    with pytest.raises(ValueError, match="movefixtag"):
        Cluster.select(
            pd_system, sub_idxs=np.array([0, 1]), movefixtag=np.array([0])
        )


def test_from_dict_outer_needs_bonds(water: SysGraph) -> None:
    with pytest.raises(ValueError, match="parse_bonds"):
        SysGraph.from_dict(
            {"numbers": water.numbers, "positions": water.positions},
            parse_atoms_is_outer_or_not=True,
        )


def test_from_igraph_needs_positions(water: SysGraph) -> None:
    g = water.to_igraph()
    del g.vs["positions_x"]
    with pytest.raises(ValueError, match="positions_x"):
        SysGraph.from_igraph(g)


def test_analysis_site_rejects_bad_input(pd_system: System) -> None:
    with pytest.raises(ValueError, match="max_ncore"):
        analysis_site(pd_system, max_ncore=7)
    with pytest.raises(ValueError, match="shape"):
        analysis_site(pd_system, active=np.ones(2, dtype=bool))
    bare = System.from_dict(
        {"numbers": pd_system.numbers, "positions": pd_system.positions}
    )
    with pytest.raises(ValueError, match="analysis first"):
        analysis_site(bare)


@pytest.mark.parametrize("fmt", ["nope", "bytes-nope"])
def test_convert_rejects_unknown_format(water: SysGraph, fmt: str) -> None:
    with pytest.raises(ValueError, match="Invalid format"):
        water.convert_to(fmt)
    with pytest.raises(ValueError, match="Invalid format"):
        SysGraph.convert_from(b"", fmt)


def test_write_rejects_unknown_suffix(water: SysGraph, tmp_path) -> None:
    with pytest.raises(ValueError, match="Invalid format"):
        water.write(tmp_path / "x.nope")


def test_find_mic_rejects_bad_vectors() -> None:
    cell: Any = np.eye(3) * 10.0
    for v in (np.zeros(2), np.zeros((4, 2))):
        with pytest.raises(ValueError, match="vector shape"):
            find_mic(cast(Any, v), cell, pbc=True)


def test_rotate_rejects_bad_center() -> None:
    with pytest.raises(ValueError, match="Center"):
        rotate(np.zeros((2, 3)), Rotation.identity(), center=np.zeros(2))
