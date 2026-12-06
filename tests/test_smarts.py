from pathlib import Path

import numpy as np
import pytest
from ase.build import add_adsorbate, fcc111, molecule

from _paths import DATA_DIR

from graphatoms.system import SysGraph, System

data_dir = DATA_DIR / "for-smarts"


@pytest.mark.parametrize("p", sorted(data_dir.glob("*.npz")))
def test_smarts(p: Path) -> None:
    sys = SysGraph.read_npz(p)
    sys = SysGraph.read_npz(
        p,
        parse_bonds={"method": "raw"},
        is_adsorbate=np.arange(len(sys)) >= 80,
    )
    assert isinstance(sys.smarts, str) and sys.smarts


def test_smarts_ignores_atom_order() -> None:
    # Regression: MolToSmarts wrote atoms in input order, so the same
    # adsorbate on the same site gave a different string per atom order.
    slab = fcc111("Pt", (4, 4, 4), vacuum=8.0)
    add_adsorbate(slab, molecule("CH3OH"), 2.0, "ontop")
    is_ads = np.arange(len(slab)) >= len(slab) - 6
    rng = np.random.default_rng(0)
    out = set()
    for _ in range(8):
        perm = rng.permutation(len(slab))
        g = System.from_ase(slab[perm]).model_copy(
            update={"is_adsorbate": is_ads[perm]}
        )
        out.add(g.smarts)
    assert len(out) == 1
