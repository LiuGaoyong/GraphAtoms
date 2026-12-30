from pathlib import Path

import numpy as np
import pytest
from ase.cluster import Octahedron

from _paths import DATA_DIR

from graphatoms.system import SysGraph, System
from graphatoms.system.bonds import count_match_sites, matchmode2nmatch
from graphatoms.system.subiso import available_backends

data_dir = DATA_DIR / "for-match" / "minima"
FILES = sorted(data_dir.rglob("*.npz"))


@pytest.fixture(scope="module")
def sys() -> System:
    return System.from_ase(Octahedron("Pd", 8))


@pytest.mark.parametrize("p", FILES, ids=lambda p: p.stem)
def test_match(p: Path, sys: System) -> None:
    sub = SysGraph.read_npz(p)
    m = sys.get_match_mode(sub)
    count = sys.get_match_mode(sub, only_count=True)
    rows = sys.get_match_mode(sub, return_match_target=False)
    if m is None:
        assert count is None and rows is None
        return
    assert isinstance(m, np.ndarray) and isinstance(rows, np.ndarray)
    # Default layout is compact (N_match, N_pattern).
    np.testing.assert_array_equal(m, rows)
    assert m.shape[1] == sub.natoms
    # Pattern layout: distinct target atoms, colours preserved.
    assert rows.shape[1] == sub.natoms
    assert all(len(set(r.tolist())) == sub.natoms for r in rows)
    np.testing.assert_array_equal(
        sys.node_colors[rows], np.broadcast_to(sub.node_colors, rows.shape)
    )
    assert count == count_match_sites(rows)
    with pytest.warns(DeprecationWarning):
        dense = sys.get_match_mode(sub, return_match_target=True)
    assert isinstance(dense, np.ndarray)
    assert dense.shape == (len(rows), sys.natoms)
    for row in dense:
        assert sorted(row[row >= 0].tolist()) == list(range(sub.natoms))
    with pytest.raises(ValueError, match="dense"):
        matchmode2nmatch(dense)


@pytest.mark.parametrize("p", FILES[:4], ids=lambda p: p.stem)
def test_match_backends_agree(p: Path, sys: System) -> None:
    sub = SysGraph.read_npz(p)
    ref = sys.get_match_mode(sub, return_match_target=False)
    for backend in ("rustworkx", "rdkit"):
        if backend not in available_backends():
            continue
        got = sys.get_match_mode(
            sub, return_match_target=False, backend=backend
        )
        if ref is None:
            assert got is None
        else:
            np.testing.assert_array_equal(got, ref, err_msg=backend)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


def test_match_itlee_rejects_flipped_normal_on_small_periodic_slab() -> None:
    from ase import Atoms
    from ase.build import fcc111

    from graphatoms.system import Cluster, System
    from graphatoms.system.itlee_match import match_itlee

    # A 2x2 slab triggers the boundary rescue path; the flipped normal must be
    # rejected rather than rescued.
    slab_atoms = fcc111("Pt", size=(2, 2, 3), vacuum=10.0)
    top = int(np.argmax(slab_atoms.positions[:, 2]))
    top_xy = slab_atoms.positions[top, :2]
    top_z = float(slab_atoms.positions[top, 2])
    slab_atoms += Atoms("O", positions=[[top_xy[0], top_xy[1], top_z + 1.85]])
    slab = System.from_ase(slab_atoms)
    cl = Cluster.from_select(
        slab, [len(slab) - 1], max_moved_threshold=3.5, env_threshold=3.5
    )
    accepted = match_itlee(
        cl,
        slab,
        tolerance=0.25,
        normal_ref=[0.0, 0.0, 1.0],
        normal_cur=[0.0, 0.0, 1.0],
        max_normal_angle=30.0,
    )
    assert isinstance(accepted, np.ndarray) and len(accepted) >= 1
    rejected = match_itlee(
        cl,
        slab,
        tolerance=0.25,
        normal_ref=[0.0, 0.0, 1.0],
        normal_cur=[0.0, 0.0, -1.0],
        max_normal_angle=30.0,
    )
    assert rejected is None


def test_match_local_itlee_matches_linear_molecule() -> None:
    from ase import Atoms

    from graphatoms.system.itlee_match import match_local_itlee

    co2 = Atoms(
        "OCO",
        positions=[[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]],
    )
    theta = np.deg2rad(37.0)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    co2_rot = co2.positions @ rot.T + np.array([3.0, 4.0, 5.0])
    target_atoms = Atoms(
        "OCOPtPt",
        positions=np.vstack([co2_rot, [[3.0, 4.0, 2.2], [5.5, 4.0, 2.2]]]),
    )
    hit = match_local_itlee(
        co2,
        target_atoms,
        center=np.array([3.0, 4.0, 5.0]),
        radius=3.5,
        delta=0.1,
    )
    assert hit is not None
    idxs, res = hit
    assert set(idxs.tolist()) == {0, 1, 2}
    assert res.rmsd < 1e-6
