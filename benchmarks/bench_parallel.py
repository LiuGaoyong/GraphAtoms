"""Benchmark parallel batch APIs and startup/IPC overhead.

Run from the repository root::

    uv run python benchmarks/bench_parallel.py
    uv run python benchmarks/bench_parallel.py --json parallel.json
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ase.build import add_adsorbate, fcc111, molecule
from ase.cluster import Octahedron

from graphatoms import Cluster, System
from graphatoms.parallel import (
    canonical_keys,
    from_ase_many,
    local_adsorption_keys,
    match_many,
    select_clusters_many,
)
from graphatoms.system.database import get_db


def _median_ms(fn, reps: int = 2) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _import_ms() -> float:
    code = (
        "import time; t0=time.perf_counter(); import graphatoms; "
        "print((time.perf_counter()-t0)*1000)"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", code], text=True
    ).strip()
    return float(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GraphAtoms parallel benchmark"
    )
    parser.add_argument("--json", default=None)
    parser.add_argument("--reps", type=int, default=1)
    args = parser.parse_args()
    results: dict[str, Any] = {}

    results["import_ms"] = _import_ms()
    print(f"import graphatoms: {results['import_ms']:.1f} ms")

    # --- pickle size cold vs warm -------------------------------------------
    slab1k = fcc111("Pt", size=(10, 10, 10), vacuum=10.0)
    sys1k = System.from_ase(slab1k, parse_atoms_is_outer_or_not=True)
    cold = pickle.dumps(sys1k)
    _ = sys1k.hash, sys1k.hashes, sys1k.get_igraph(), sys1k.CN_MATRIX
    _ = sys1k.get_canonical_key("bliss")
    warm = pickle.dumps(sys1k)
    results["pickle"] = {
        "cold_kb": len(cold) / 1024,
        "warm_kb": len(warm) / 1024,
        "ratio": len(warm) / len(cold),
    }
    print(
        f"pickle 1k warm/cold: {len(warm) / 1024:.1f} / "
        f"{len(cold) / 1024:.1f} KB ({len(warm) / len(cold):.2f}x)"
    )

    # --- inner_outer thread scaling (GIL-free BLAS) -------------------------
    from scipy import sparse as sp

    from graphatoms.geometry.inner_outer import check_atoms_is_inner

    slab10k = fcc111("Pt", size=(25, 25, 16), vacuum=10.0)
    sys10k = System.from_ase(slab10k, parse_atoms_is_outer_or_not=True)
    sym = sp.csr_matrix(sys10k.MATRIX + sys10k.MATRIX.T)
    row = {}
    for workers in (1, 2, 4, 8):
        ms = _median_ms(
            lambda w=workers: check_atoms_is_inner(
                sys10k.numbers,
                sys10k.positions,
                sym,
                sys10k.ase_cell,
                sys10k.ase_pbc,
                workers=w,
            ),
            2,
        )
        row[f"thread-{workers}"] = ms
        print(f"check_atoms_is_inner 10k thread-{workers}: {ms:.1f} ms")
    results["check_atoms_is_inner"] = row

    # --- from_ase_many ------------------------------------------------------
    slab_tasks = [slab1k.copy() for _ in range(8)]
    row = {}
    backends: tuple[Literal["thread", "process"], ...] = (
        "thread",
        "process",
    )
    for workers in (1, 2, 4):
        for backend in backends:
            if workers == 1 and backend == "process":
                continue
            ms = _median_ms(
                partial(
                    from_ase_many,
                    slab_tasks,
                    parse_bonds={"method": "raw"},
                    parse_atoms_is_outer_or_not=True,
                    workers=workers,
                    backend=backend,
                ),
                args.reps,
            )
            row[f"{backend}-{workers}"] = ms
            print(f"from_ase_outer_many 1k x8 {backend}-{workers}: {ms:.1f} ms")
    results["from_ase_many"] = row

    # --- canonical_keys -----------------------------------------------------
    copies = [sys10k.model_copy() for _ in range(64)]
    row = {}
    for workers in (1, 2, 4):
        backend: Literal["thread", "process"] = (
            "process" if workers > 1 else "thread"
        )
        batch = [c.model_copy() for c in copies]
        ms = _median_ms(
            partial(
                canonical_keys,
                batch,
                method="bliss",
                workers=workers,
                backend=backend,
            ),
            args.reps,
        )
        row[f"process-{workers}"] = ms
        print(f"canonical_keys(bliss) 10k x64 process-{workers}: {ms:.1f} ms")
    results["canonical_keys"] = row

    # --- local_adsorption_keys ---------------------------------------------
    clean = fcc111("Pt", size=(3, 3, 4), vacuum=8.0)
    configs = []
    for i in range(8):
        atoms = clean.copy()
        add_adsorbate(atoms, molecule("OH"), 2.0 + 0.001 * i, (0.0, 0.0))
        configs.append(atoms)
    row = {}
    for workers in (1, 2, 4):
        backend: Literal["thread", "process"] = (
            "process" if workers > 1 else "thread"
        )
        ms = _median_ms(
            partial(
                local_adsorption_keys,
                configs,
                reference=clean,
                is_adsorbate=len(clean),
                workers=workers,
                backend=backend,
            ),
            args.reps,
        )
        row[f"process-{workers}"] = ms
        print(f"local_adsorption_keys x8 process-{workers}: {ms:.1f} ms")
    results["local_adsorption_keys"] = row

    # --- match_many ---------------------------------------------------------
    o = System.from_ase(Octahedron("Pt", 12))
    surface = int(np.flatnonzero(o.CN == 9)[0])
    sub = np.array(
        sorted({surface, *o.get_neighbors(np.array([surface])).tolist()})
    )
    pattern = Cluster.select(
        o, sub_idxs=sub, movefixtag=np.zeros(len(sub), dtype=int)
    )
    pats = [pattern] * 4
    row = {}
    for workers in (1, 2, 4):
        for sb in ("igraph", "rdkit"):
            algo = "lad" if sb == "igraph" else "vf2"
            ms = _median_ms(
                partial(
                    match_many,
                    o,
                    pats,
                    workers=workers,
                    backend=sb,
                    algorithm=algo,
                ),
                args.reps,
            )
            row[f"{sb}-{workers}"] = ms
            print(f"match_many {sb} Pt1156 x4 -{workers}: {ms:.1f} ms")
    results["match_many"] = row

    # --- select_clusters_many ----------------------------------------------
    cores = [np.array([int(i)]) for i in range(8)]
    row = {}
    for workers in (1, 2, 4):
        ms = _median_ms(
            lambda w=workers: select_clusters_many(
                sys1k,
                cores,
                method="distance",
                max_moved_threshold=4.0,
                env_threshold=6.0,
                workers=w,
                backend="thread",
            ),
            args.reps,
        )
        row[f"thread-{workers}"] = ms
        print(f"select_clusters_many 1k x8 thread-{workers}: {ms:.1f} ms")
    results["select_clusters_many"] = row

    # --- DirDB parallel add_many -------------------------------------------
    names = ("H2O", "CO", "CH4", "NH3", "C2H4", "C2H2", "O2", "N2")
    mols = [
        System.from_ase(molecule(n), parse_bonds={"method": "raw"})
        for n in names
    ]
    row = {}
    for workers in (1, 4):
        with tempfile.TemporaryDirectory() as tmp:
            db = get_db(format="folder", path=Path(tmp) / "db")
            ms = _median_ms(
                lambda w=workers, db=db: db.add_many(mols, workers=w),
                args.reps,
            )
        row[f"workers-{workers}"] = ms
        print(f"DirDB.add_many x8 workers-{workers}: {ms:.1f} ms")
    results["dirdb_add_many"] = row

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
