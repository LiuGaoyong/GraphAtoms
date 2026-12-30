"""Parity and edge-case tests for built-in vs optional arrayff MIC."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.cell import Cell
from scipy import sparse as sp

from graphatoms.utils._arrayff import (
    ENV_VAR,
    _reset_arrayff_cache,
    active_neighbors_backend,
    has_arrayff_neighbors,
)
from graphatoms.geometry import (
    bond_list,
    check_atom_is_inner,
    check_atoms_is_inner,
)
from graphatoms.geometry import _neighbors_builtin as builtin_nbr
from graphatoms.geometry import neighbors as ga_nbr


def _bruteforce_mic(
    vecs: np.ndarray,
    cell: np.ndarray,
    pbc: tuple[bool, bool, bool],
    bound: int = 3,
) -> np.ndarray:
    ranges = [range(-bound, bound + 1) if p else (0,) for p in pbc]
    shifts = np.array(list(itertools.product(*ranges)), dtype=float) @ cell
    out = np.empty_like(vecs, dtype=float)
    for idx, v in enumerate(vecs):
        cands = v + shifts
        best = int(np.argmin(np.einsum("ij,ij->i", cands, cands)))
        out[idx] = cands[best]
    return out


def _canonical_pairs(
    i: np.ndarray, j: np.ndarray, d: np.ndarray
) -> list[tuple[int, int, float]]:
    return sorted(
        (int(ii), int(jj), round(float(dd), 10))
        for ii, jj, dd in zip(i, j, d, strict=True)
    )


def _tilted_slab() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 2D periodic slab whose non-periodic c-vector is intentionally tilted
    # relative to the periodic (a, b) plane.
    cell = np.array(
        [
            [4.0, 0.0, 0.0],
            [2.0, 3.5, 0.0],
            [3.2, 2.7, 10.0],
        ],
        dtype=float,
    )
    pbc = np.array([True, True, False], dtype=bool)
    rng = np.random.default_rng(42)
    pos = rng.uniform(0.0, 1.0, size=(24, 3)) @ cell
    return pos, cell, pbc


@pytest.fixture(params=["builtin", "arrayff"])
def nbr_provider(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    backend = request.param
    if backend == "builtin":
        monkeypatch.setenv(ENV_VAR, "0")
        _reset_arrayff_cache()
        assert active_neighbors_backend() == "builtin"
        yield ga_nbr
    else:
        pytest.importorskip("arrayff")
        monkeypatch.delenv(ENV_VAR, raising=False)
        _reset_arrayff_cache()
        if not has_arrayff_neighbors():
            pytest.skip("arrayff>=0.4.0 not installed")
        assert active_neighbors_backend() == "arrayff"
        yield ga_nbr
    monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()


def test_displacements_mic_tilted_partial_pbc_matches_exact(
    nbr_provider,
) -> None:
    _, cell, pbc = _tilted_slab()
    rng = np.random.default_rng(7)
    vecs = rng.uniform(-6.0, 6.0, size=(40, 3))
    got = nbr_provider.displacements_mic(vecs, cell, pbc)
    ref = _bruteforce_mic(vecs, cell, (True, True, False), bound=4)
    np.testing.assert_allclose(got, ref, atol=1e-11)


def test_displacements_mic_skewed_3d_matches_exact(nbr_provider) -> None:
    cell = np.array(
        [
            [3.0, 0.0, 0.0],
            [2.4, 2.6, 0.0],
            [1.9, 1.7, 2.9],
        ],
        dtype=float,
    )
    rng = np.random.default_rng(11)
    vecs = rng.uniform(-5.0, 5.0, size=(32, 3))
    got = nbr_provider.displacements_mic(vecs, cell, [True, True, True])
    ref = _bruteforce_mic(vecs, cell, (True, True, True), bound=4)
    np.testing.assert_allclose(got, ref, atol=1e-11)


def test_mickdtree_tilted_slab_and_wrapped_guard(nbr_provider) -> None:
    pos, cell, pbc = _tilted_slab()
    tree = nbr_provider.MICKDTree(pos, cell=cell, pbc=pbc, cutoff=3.8)
    query = pos[:6] + np.array([0.4, -0.3, 0.5])

    i1, j1, d1 = tree.query_points(query, cutoff=3.5, wrapped=False)
    # Passing un-reduced coordinates with wrapped=True must remain exact
    # whenever _work_cell != cell (_cell_matches_work guard).
    i2, j2, d2 = tree.query_points(query, cutoff=3.5, wrapped=True)
    i3, j3, d3 = nbr_provider.mic_pairs_within(
        query, pos, cell=cell, pbc=pbc, cutoff=3.5
    )
    assert _canonical_pairs(i1, j1, d1) == _canonical_pairs(i2, j2, d2)
    assert _canonical_pairs(i1, j1, d1) == _canonical_pairs(i3, j3, d3)

    # Check both displacement sign conventions in query_all_images.
    ai1, aj1, ad1, av1 = tree.query_all_images(
        query, cutoff=3.5, vector_convention="target_minus_query"
    )
    ai2, aj2, ad2, av2 = tree.query_all_images(
        query, cutoff=3.5, vector_convention="query_minus_target"
    )
    np.testing.assert_array_equal(ai1, ai2)
    np.testing.assert_array_equal(aj1, aj2)
    np.testing.assert_allclose(ad1, ad2, atol=1e-12)
    np.testing.assert_allclose(av1, -av2, atol=1e-12)


def test_aabb_and_self_pairs_tilted_and_nonperiodic(nbr_provider) -> None:
    pos, cell, pbc = _tilted_slab()
    seeds = pos[:4]
    cands = nbr_provider.aabb_mic_candidates(pos, seeds, cell, pbc, cutoff=3.2)
    _, j_hit, _ = nbr_provider.mic_pairs_within(
        seeds, pos, cell=cell, pbc=pbc, cutoff=3.2
    )
    assert set(j_hit.tolist()).issubset(set(cands.tolist()))

    # Non-periodic infinite cutoff is allowed; periodic infinite cutoff raises.
    pts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    i_np, j_np, _ = nbr_provider.mic_pairs_within(
        pts, pts, cell=None, pbc=False, cutoff=np.inf
    )
    assert len(i_np) == 4 and len(j_np) == 4
    with pytest.raises(ValueError, match="finite"):
        nbr_provider.mic_pairs_within(
            pts, pts, cell=cell, pbc=pbc, cutoff=np.inf
        )
    with pytest.raises(ValueError, match="finite"):
        nbr_provider.mic_self_pairs_within(
            pts, cell=cell, pbc=pbc, cutoff=np.inf
        )


def test_builtin_and_arrayff_mic_parity() -> None:
    arrayff_nbr = pytest.importorskip("arrayff.neighbors")
    if not hasattr(arrayff_nbr, "MICKDTree"):
        pytest.skip("arrayff>=0.4.0 not installed")

    pos, cell, pbc = _tilted_slab()
    query = pos[:10] + np.array([0.25, -0.4, 0.1])

    # 1. displacements_mic
    rng = np.random.default_rng(123)
    vecs = rng.uniform(-7.0, 7.0, size=(30, 3))
    np.testing.assert_allclose(
        builtin_nbr.displacements_mic(vecs, cell, pbc),
        arrayff_nbr.displacements_mic(vecs, cell, pbc),
        atol=1e-12,
    )

    # 2. mic_pairs_within
    b_p = _canonical_pairs(
        *builtin_nbr.mic_pairs_within(
            query, pos, cell=cell, pbc=pbc, cutoff=4.0
        )
    )
    a_p = _canonical_pairs(
        *arrayff_nbr.mic_pairs_within(
            query, pos, cell=cell, pbc=pbc, cutoff=4.0
        )
    )
    assert b_p == a_p

    # 3. mic_self_pairs_within
    b_s = _canonical_pairs(
        *builtin_nbr.mic_self_pairs_within(pos, cell=cell, pbc=pbc, cutoff=4.0)
    )
    a_s = _canonical_pairs(
        *arrayff_nbr.mic_self_pairs_within(pos, cell=cell, pbc=pbc, cutoff=4.0)
    )
    assert b_s == a_s

    # 4. MICKDTree query_all_images
    tb = builtin_nbr.MICKDTree(pos, cell=cell, pbc=pbc, cutoff=4.0)
    ta = arrayff_nbr.MICKDTree(pos, cell=cell, pbc=pbc, cutoff=4.0)
    bi, bj, bd, _ = tb.query_all_images(query, cutoff=4.0)
    ai, aj, ad, _ = ta.query_all_images(query, cutoff=4.0)
    assert _canonical_pairs(bi, bj, bd) == _canonical_pairs(ai, aj, ad)

    # 5. aabb_mic_candidates
    np.testing.assert_array_equal(
        builtin_nbr.aabb_mic_candidates(pos, query, cell, pbc, cutoff=3.5),
        arrayff_nbr.aabb_mic_candidates(pos, query, cell, pbc, cutoff=3.5),
    )


def test_check_atom_is_inner_builtin_matches_vectorized_and_arrayff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Include both a tiny 1-atom primitive bulk cell (multi-image periodic test)
    # and a periodic slab.
    for atoms in (
        bulk("Cu", "fcc", cubic=False),
        bulk("Cu", "fcc", cubic=True),
        fcc111("Pt", size=(2, 2, 3), vacuum=8.0),
        Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]]),
    ):
        adj = bond_list(atoms)
        sym = sp.csr_matrix(adj + adj.T)
        cell = Cell.new(atoms.cell.array) if atoms.cell.rank else None

        monkeypatch.setenv(ENV_VAR, "0")
        _reset_arrayff_cache()
        builtin_per_atom = np.array(
            [
                check_atom_is_inner(
                    i, atoms.numbers, atoms.positions, sym[[i]], cell
                )
                for i in range(len(atoms))
            ],
            dtype=bool,
        )
        builtin_batch = check_atoms_is_inner(
            atoms.numbers, atoms.positions, sym, cell
        )
        np.testing.assert_array_equal(builtin_per_atom, builtin_batch)

        if has_arrayff_neighbors():
            monkeypatch.delenv(ENV_VAR, raising=False)
            _reset_arrayff_cache()
            aff_per_atom = np.array(
                [
                    check_atom_is_inner(
                        i, atoms.numbers, atoms.positions, sym[[i]], cell
                    )
                    for i in range(len(atoms))
                ],
                dtype=bool,
            )
            np.testing.assert_array_equal(builtin_per_atom, aff_per_atom)
    monkeypatch.delenv(ENV_VAR, raising=False)
    _reset_arrayff_cache()


def test_builtin_mickdtree_includes_exact_cutoff_and_fills_k() -> None:
    from graphatoms.geometry._neighbors_builtin import (
        MICKDTree as BuiltinMICKDTree,
    )

    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cell = np.diag([2.0, 2.0, 2.0])
    tree = BuiltinMICKDTree(pts, cell=cell, pbc=True, cutoff=3.0)
    assert tree.has_any_within(
        np.array([[0.0, 0.0, 3.0]]), radii=3.0, strict=False
    )
    dists_k2, idx_k2 = tree.query_nearest(
        np.array([[0.0, 0.0, 0.0]]), k=2, distance_upper_bound=3.0
    )
    assert idx_k2.shape == (1, 2)
    assert set(idx_k2[0].tolist()) == {0, 1}
    assert np.all(np.isfinite(dists_k2[0]))
