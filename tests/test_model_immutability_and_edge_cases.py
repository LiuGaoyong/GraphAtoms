"""Tests for model immutability, frequency checks, and geometric edge cases."""

import numpy as np
import pytest
from ase.build import molecule

from graphatoms.base import OurBaseModel
from graphatoms.system import SysGraph
from graphatoms.system.atoms import Structure


# --- frequencies ------------------------------------------------------------
def _structure(freqs: list[float]) -> Structure:
    return Structure.from_ase(molecule("CO")).update_energetics(
        energy=0.0, fmax=0.0, frequencies=np.asarray(freqs)
    )


@pytest.mark.parametrize(
    "freqs, ts, minima",
    [
        ([500.0], False, True),
        ([-500.0], True, False),
        ([-400.0, 300.0], True, False),
        ([-400.0, -300.0], False, False),
        ([10.0, 300.0], False, True),
    ],
)
def test_frequency_checks_handle_few_modes(freqs, ts, minima) -> None:
    s = _structure(freqs)
    assert s.check_ts() is ts
    assert s.check_minima() is minima
    str(s)  # formatting must not crash either


# --- model_copy drops stale caches -------------------------------------------
def test_update_geometry_recomputes_cached_values() -> None:
    s = Structure.from_ase(molecule("H2O"))
    old_area = s.area
    t = s.update_geometry(s.positions * 3.0)
    fresh = Structure.from_dict(t.to_dict()).area
    assert t.area == pytest.approx(fresh)
    assert t.area != pytest.approx(old_area)


# --- get_index --------------------------------------------------------------
@pytest.mark.parametrize(
    "k, expected",
    [
        ([], []),
        (np.int64(2), [2]),
        ([2, 0, 2], [0, 2]),
        (np.array([True, False, True, False]), [0, 2]),
    ],
)
def test_get_index_accepts(k, expected) -> None:
    assert OurBaseModel.get_index(k, 4).tolist() == expected


@pytest.mark.parametrize("k", [[-1], [4], [0, 9]])
def test_get_index_rejects_out_of_range(k) -> None:
    with pytest.raises(KeyError):
        OurBaseModel.get_index(k, 4)


# --- Cluster.from_select units ----------------------------------------------
def test_hop_selection_defaults_are_hop_counts() -> None:
    from ase.cluster import Octahedron

    from graphatoms.system import Cluster, System

    system = System.from_ase(Octahedron("Pd", 6))
    core = np.array([0])
    hop = system.get_hop_distance(core)
    cluster = Cluster.from_select(system, core, method="hop")
    # default: moved within 2 hops, fixed shell out to 3 hops
    assert cluster.natoms == int(np.sum(hop <= 3))
    with pytest.raises(ValueError, match="integers"):
        Cluster.from_select(system, core, method="hop", env_threshold=2.5)


# --- tolerance without ITLEE ------------------------------------------------
def test_tolerance_without_itlee_raises() -> None:
    from ase.cluster import Octahedron

    from graphatoms.system import Cluster, System

    system = System.from_ase(Octahedron("Pd", 3, 1))
    pattern = Cluster.select(
        system, sub_idxs=np.array([0]), movefixtag=np.array([0])
    )
    with pytest.raises(ValueError, match="use_itlee"):
        system.get_match_mode(pattern, tolerance=0.1)


# --- bond-length signature keeps the element pair ----------------------------
def test_distance_signature_sees_which_bond_is_long() -> None:
    # H-C-O: swapping the C-O and C-H lengths is a different molecule.
    base = {
        "numbers": [6, 8, 1],
        "positions": [[0, 0, 0], [1.4, 0, 0], [-1.0, 0, 0]],
        "pair": [[0, 1], [0, 2]],
    }
    a = SysGraph.from_dict(base | {"distance": [1.43, 1.09]})
    b = SysGraph.from_dict(base | {"distance": [1.09, 1.43]})
    assert a.get_distance_signature() != b.get_distance_signature()
    assert a.get_canonical_key(
        "bliss", distance_digits=2
    ) != b.get_canonical_key("bliss", distance_digits=2)


# --- ITLEE on periodic systems ------------------------------------------------
def test_itlee_refuses_periodic_systems() -> None:
    from ase.build import fcc111

    slab = SysGraph.from_ase(
        fcc111("Pt", size=(2, 2, 2), vacuum=8.0), parse_bonds={"method": "raw"}
    )
    with pytest.raises(NotImplementedError, match="periodic"):
        slab.is_equivalent(slab, method="itlee", tolerance=0.1)


# --- 2D cells ---------------------------------------------------------------
def test_2d_cell_is_periodic() -> None:
    from ase.build import graphene

    sheet = graphene(size=(2, 2, 1), vacuum=None)  # third cell vector is 0
    g = SysGraph.from_ase(sheet, parse_bonds={"method": "raw"})
    assert g.is_periodic
    assert g.to_ase().pbc.tolist() == [True, True, False]
    assert g.CN.tolist() == [3] * len(sheet)
    np.testing.assert_allclose(
        g.get_bond_distance_from_positions(), 1.42, atol=1e-3
    )


# --- validators copy input arrays --------------------------------------------
def test_frozen_model_does_not_share_input_memory() -> None:
    data = {
        "numbers": np.array([8, 1, 1]),
        "positions": molecule("H2O").positions.copy(),
    }
    g = SysGraph.from_dict(data)
    data["positions"][0, 0] += 100.0
    assert g.positions[0, 0] != pytest.approx(data["positions"][0, 0])
    with pytest.raises(ValueError):
        g.positions[0, 0] = 1.0  # read-only
