"""Tests for the optional nauty canonical labelling."""

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule
from ase.cluster import Octahedron

from graphatoms.system import SysGraph

pytest.importorskip("pynauty")


def _structures():
    slab = fcc111("Pt", (3, 3, 3), vacuum=8.0)
    add_adsorbate(slab, molecule("CO"), 1.8, "ontop")
    return {
        "H2O": molecule("H2O"),
        "C6H6": molecule("C6H6"),
        "CH3CH2OH": molecule("CH3CH2OH"),
        "CO/Pt(111)": slab,
        "Pt-octa": Octahedron("Pt", 5),
    }


@pytest.mark.parametrize("name", list(_structures()))
def test_nauty_key_is_permutation_invariant(name) -> None:
    atoms = _structures()[name]
    ref = SysGraph.from_ase(atoms).get_canonical_key("nauty")
    rng = np.random.default_rng(7)
    for _ in range(4):
        perm = rng.permutation(len(atoms))
        got = SysGraph.from_ase(atoms[perm]).get_canonical_key("nauty")
        assert got == ref


def test_nauty_and_bliss_agree_on_equivalence() -> None:
    graphs = [SysGraph.from_ase(a) for a in _structures().values()]
    for g1 in graphs:
        for g2 in graphs:
            same_b = g1.get_canonical_key("bliss") == g2.get_canonical_key(
                "bliss"
            )
            same_n = g1.get_canonical_key("nauty") == g2.get_canonical_key(
                "nauty"
            )
            assert same_b == same_n


def test_nauty_separates_wl_equivalent_graphs() -> None:
    # Cyclohexane versus two cyclopropanes: same 3-round WL hash.
    pos = np.eye(6, 3) * np.arange(6)[:, None]
    hexane = SysGraph.from_dict(
        {
            "numbers": [6] * 6,
            "positions": pos,
            "pair": [[i, (i + 1) % 6] for i in range(6)],
        }
    )
    two_rings = SysGraph.from_dict(
        {
            "numbers": [6] * 6,
            "positions": pos,
            "pair": [[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5]],
        }
    )
    assert hexane.hash == two_rings.hash
    assert hexane.get_canonical_key("nauty") != two_rings.get_canonical_key(
        "nauty"
    )


def test_nauty_with_distance_digits() -> None:
    g = SysGraph.from_ase(molecule("H2O"))
    g = g.model_copy(update={"distance": g.get_bond_distance_from_positions()})
    k = g.get_canonical_key("nauty", distance_digits=2)
    assert k != g.get_canonical_key("nauty")


def test_empty_graph() -> None:
    g = SysGraph.from_ase(molecule("H2O"), parse_bonds=None)
    assert isinstance(g.get_canonical_key("nauty"), str)
