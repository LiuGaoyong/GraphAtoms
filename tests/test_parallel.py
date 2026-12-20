"""Tests for parallel batch APIs and concurrent storage/backends."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from ase.build import fcc111, molecule

from graphatoms import Cluster, System
from graphatoms.parallel import (
    canonical_keys,
    from_ase_many,
    local_adsorption_keys,
    match_many,
    match_targets,
    parallel_map,
    select_clusters_many,
)
from graphatoms.system.database import get_db

MOL_NAMES = (
    "H2O",
    "CO",
    "CH4",
    "NH3",
    "C2H4",
    "C2H2",
    "O2",
    "N2",
    "CO2",
    "H2",
)


def _make_systems() -> list[System]:
    return [
        System.from_ase(molecule(name), parse_bonds={"method": "raw"})
        for name in MOL_NAMES
    ]


def test_parallel_map_thread_and_process() -> None:
    data = [-1, 2, -3, 4, -5]
    assert parallel_map(abs, data, workers=1) == [1, 2, 3, 4, 5]
    assert parallel_map(abs, data, workers=3, backend="thread") == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert parallel_map(abs, data, workers=3, backend="process") == [
        1,
        2,
        3,
        4,
        5,
    ]


def test_from_ase_many_thread_and_process() -> None:
    atoms_list = [molecule(name) for name in ("H2O", "CO", "CH4")]
    serial = [
        System.from_ase(atoms, parse_bonds={"method": "raw"})
        for atoms in atoms_list
    ]
    for backend in ("thread", "process"):
        got = from_ase_many(
            atoms_list,
            parse_bonds={"method": "raw"},
            workers=2,
            backend=backend,
        )
        assert len(got) == len(serial)
        assert [g.hash for g in got] == [s.hash for s in serial]


def test_canonical_keys_process_matches_serial() -> None:
    systems = _make_systems()[:4]
    for method in ("bliss", "bliss_sparse", "weisfeiler_lehman"):
        serial = [s.get_canonical_key(method) for s in systems]
        got = canonical_keys(
            systems, method=method, workers=2, backend="process"
        )
        assert got == serial


def test_local_adsorption_keys_process_with_reference() -> None:
    clean = fcc111("Pt", size=(3, 3, 4), vacuum=8.0)
    configs = []
    for i in range(3):
        atoms = clean.copy()
        from ase.build import add_adsorbate

        add_adsorbate(atoms, molecule("OH"), 2.0 + 0.01 * i, (0.0, 0.0))
        configs.append(atoms)
    serial = local_adsorption_keys(
        configs,
        reference=clean,
        is_adsorbate=len(clean),
        workers=1,
    )
    got = local_adsorption_keys(
        configs,
        reference=clean,
        is_adsorbate=len(clean),
        workers=2,
        backend="process",
    )
    assert got == serial
    assert len(set(got)) == 1  # same adsorbate site regardless of tiny shift


def test_match_many_and_targets_parallel() -> None:
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    sys1 = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    sys2 = System.from_ase(slab.copy(), parse_atoms_is_outer_or_not=True)
    p1 = Cluster.select(
        sys1, sub_idxs=np.array([0, 1]), movefixtag=np.zeros(2, dtype=int)
    )
    p2 = Cluster.select(
        sys1, sub_idxs=np.array([0, 2]), movefixtag=np.zeros(2, dtype=int)
    )
    serial = [sys1.get_match_mode(pat) for pat in (p1, p2)]
    got_proc = match_many(sys1, [p1, p2], workers=2, backend="igraph")
    assert len(got_proc) == 2
    for a, b in zip(serial, got_proc, strict=True):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
        np.testing.assert_array_equal(a, b)
    got_rdkit = match_many(sys1, [p1, p2], workers=2, backend="rdkit")
    for a, b in zip(serial, got_rdkit, strict=True):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
        np.testing.assert_array_equal(a, b)

    targets = match_targets([sys1, sys2], p1, workers=2, backend="igraph")
    assert len(targets) == 2
    for res in targets:
        assert isinstance(res, np.ndarray)
        np.testing.assert_array_equal(res, serial[0])


def test_select_clusters_many() -> None:
    slab = fcc111("Pt", size=(6, 6, 4), vacuum=8.0)
    sys_ = System.from_ase(slab)
    cores = [np.array([0]), np.array([5])]
    serial = [
        Cluster.from_select(
            sys_,
            core,
            method="distance",
            max_moved_threshold=3.0,
            env_threshold=5.0,
        )
        for core in cores
    ]
    got = select_clusters_many(
        sys_,
        cores,
        method="distance",
        max_moved_threshold=3.0,
        env_threshold=5.0,
        workers=2,
        backend="thread",
    )
    assert len(got) == 2
    for a, b in zip(serial, got, strict=True):
        assert a.natoms == b.natoms
        np.testing.assert_allclose(a.positions, b.positions)


def test_dirdb_add_many_and_allthing_parallel(tmp_path) -> None:
    db = get_db(format="folder", path=tmp_path / "db")
    systems = _make_systems()
    added = db.add_many(systems, workers=2)
    assert added == len(systems)
    all_items = db.allthing
    assert len(all_items) == len(systems)
    for value in systems:
        key = db.key_of(value)
        assert key in all_items


def test_sqlite_concurrent_read_write(tmp_path) -> None:
    db = get_db(format="sqlite", path=tmp_path / "db.db")
    systems = _make_systems()[:6]

    def worker(value: System) -> str:
        db.add(value)
        return db.key_of(value)

    with ThreadPoolExecutor(max_workers=4) as executor:
        keys = list(executor.map(worker, systems))
    assert len(set(keys)) == len(systems)
    assert len(db) == len(systems)
    for key in keys:
        atoms = db[key]
        assert len(atoms) > 0


def test_hdf5_concurrent_read_write(tmp_path) -> None:
    pytest.importorskip("h5py")
    db = get_db(format="hdf5", path=tmp_path / "db.h5")
    systems = _make_systems()[:6]

    def worker(value: System) -> str:
        db.add(value)
        return db.key_of(value)

    with ThreadPoolExecutor(max_workers=4) as executor:
        keys = list(executor.map(worker, systems))
    assert len(set(keys)) == len(systems)
    assert len(db) == len(systems)
    for key in keys:
        assert len(db[key]) > 0


def test_find_sites_acat_thread_safe() -> None:
    pytest.importorskip("acat")
    from graphatoms.geometry.sites import find_sites_acat

    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _: find_sites_acat(slab, surface="fcc111"),
                range(4),
            )
        )
    assert all(len(r) == len(results[0]) for r in results)
    assert "in1d" not in np.__dict__
