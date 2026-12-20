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
