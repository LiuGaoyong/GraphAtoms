"""Multi-scale memory (tracemalloc + RSS) and latency benchmark (1k..50k atoms).

Run from the repository root::

    uv run python benchmarks/bench_memory.py
    uv run python benchmarks/bench_memory.py --json memory.json
    uv run python benchmarks/bench_memory.py --scales 1k,10k,30k
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
import tracemalloc
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from ase.build import fcc111

SCALE_SPECS: dict[str, tuple[tuple[int, int, int], float]] = {
    "1k": ((10, 10, 10), 0.0),
    "5k": ((20, 25, 10), 0.0),
    "10k": ((25, 25, 16), 0.0),
    "30k": ((50, 50, 12), 0.0),
    "alloy28.8k": ((60, 60, 8), 0.1),
    "50k": ((50, 50, 20), 0.0),
}


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return usage / divisor


def _make_slab(size: tuple[int, int, int], alloy_frac: float = 0.0):
    atoms = fcc111("Pt", size=size, vacuum=10.0)
    if alloy_frac > 0:
        rng = np.random.default_rng(42)
        n_cu = int(len(atoms) * alloy_frac)
        idx = rng.choice(len(atoms), size=n_cu, replace=False)
        atoms.numbers[idx] = 29
    return atoms


def _measure_mem(fn) -> tuple[Any, float, float]:
    gc.collect()
    tracemalloc.start()
    res = fn()
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, cur / (1024 * 1024), peak / (1024 * 1024)


def _measure_ms(fn) -> tuple[Any, float]:
    t0 = time.perf_counter()
    res = fn()
    return res, (time.perf_counter() - t0) * 1e3


def _run_case(
    label: str, size: tuple[int, int, int], alloy: float
) -> dict[str, Any]:
    import igraph  # noqa: F401 - warm one-time import outside timings
    from scipy import sparse as sp

    from graphatoms.geometry.bond_list import bond_list
    from graphatoms.geometry.inner_outer import check_atoms_is_inner
    from graphatoms.parallel import select_clusters_many
    from graphatoms.system import System

    atoms = _make_slab(size, alloy_frac=alloy)
    n = len(atoms)
    out: dict[str, Any] = {"label": label, "natoms": n, "alloy": alloy}

    # 1. bond_list
    fn_bl = partial(bond_list, atoms, method="raw")
    _, cur, peak = _measure_mem(fn_bl)
    _, ms = _measure_ms(fn_bl)
    out["bond_list"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 2. from_ase_raw
    fn_raw = partial(System.from_ase, atoms, parse_bonds={"method": "raw"})
    sys_raw, cur, peak = _measure_mem(fn_raw)
    _, ms = _measure_ms(fn_raw)
    out["from_ase_raw"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 3. check_atoms_is_inner alone
    p_arr = sys_raw.P
    rows_s = np.concatenate([p_arr[:, 0], p_arr[:, 1]])
    cols_s = np.concatenate([p_arr[:, 1], p_arr[:, 0]])
    sym = sp.csr_array(
        (np.ones(len(rows_s), dtype=bool), (rows_s, cols_s)),
        shape=(n, n),
    )
    sym.sum_duplicates()
    sym.sort_indices()
    fn_inner = partial(
        check_atoms_is_inner,
        sys_raw.numbers,
        sys_raw.positions,
        sym,
        sys_raw.ase_cell,
        sys_raw.ase_pbc,
    )
    _, cur, peak = _measure_mem(fn_inner)
    _, ms = _measure_ms(fn_inner)
    out["check_atoms_is_inner"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 4. from_ase_outer
    fn_outer = partial(
        System.from_ase,
        atoms,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    sys_full, cur, peak = _measure_mem(fn_outer)
    _, ms = _measure_ms(fn_outer)
    out["from_ase_outer"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 5. update_geometry
    new_pos = sys_full.positions + 0.001
    fn_upd = partial(sys_full.update_geometry, new_pos)
    _, cur, peak = _measure_mem(fn_upd)
    _, ms = _measure_ms(fn_upd)
    out["update_geometry"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 6. WL hash
    sys_h = sys_full.model_copy()
    _, cur, peak = _measure_mem(partial(getattr, sys_h, "hash"))
    sys_h2 = sys_full.model_copy()
    _, ms = _measure_ms(partial(getattr, sys_h2, "hash"))
    out["wl_hash"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 7. get_distance_signature
    dists = sys_full.get_bond_distance_from_positions()
    sys_d = sys_full.model_copy(update={"distance": dists})
    fn_ds = partial(sys_d.get_distance_signature, 2)
    _, cur, peak = _measure_mem(fn_ds)
    _, ms = _measure_ms(fn_ds)
    out["distance_signature"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 8. bliss & bliss_sparse
    sys_b = sys_full.model_copy()
    _, cur, peak = _measure_mem(partial(sys_b.get_canonical_key, "bliss"))
    sys_b2 = sys_full.model_copy()
    _, ms = _measure_ms(partial(sys_b2.get_canonical_key, "bliss"))
    out["bliss"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    sys_bs = sys_full.model_copy()
    _, cur, peak = _measure_mem(
        partial(sys_bs.get_canonical_key, "bliss_sparse")
    )
    sys_bs2 = sys_full.model_copy()
    _, ms = _measure_ms(partial(sys_bs2.get_canonical_key, "bliss_sparse"))
    out["bliss_sparse"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 9. get_site_core_idx (wl)
    sys_sc = sys_full.model_copy()
    sites_idx, cur, peak = _measure_mem(
        partial(sys_sc.get_site_core_idx, max_ncore=3)
    )
    sys_sc2 = sys_full.model_copy()
    _, ms = _measure_ms(partial(sys_sc2.get_site_core_idx, max_ncore=3))
    out["site_core_idx_wl"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
        "n_sites": len(sites_idx),
    }

    # 10. select_clusters_many (50 cores, MICKDTree reuse)
    top_idx = np.flatnonzero(
        sys_full.positions[:, 2] > sys_full.positions[:, 2].max() - 0.1
    )[:50]
    cores = [np.array([int(i)]) for i in top_idx]
    fn_cl = partial(
        select_clusters_many,
        sys_full,
        cores,
        method="distance",
        max_moved_threshold=6.0,
        env_threshold=10.0,
        workers=1,
    )
    _, cur, peak = _measure_mem(fn_cl)
    _, ms = _measure_ms(fn_cl)
    out["select_clusters_50"] = {
        "ms": round(ms, 1),
        "cur_mb": round(cur, 2),
        "peak_mb": round(peak, 2),
    }

    # 11. Resident cache breakdown
    sys_res = sys_full.model_copy()
    caches: dict[str, dict[str, float]] = {}
    for name, fn in [
        ("MATRIX", partial(getattr, sys_res, "MATRIX")),
        ("IGRAPH", sys_res.get_igraph),
        ("NEIGHBOR_CSR", partial(getattr, sys_res, "_BondGraph__NEIGHBOR_CSR")),
        ("hashes", partial(getattr, sys_res, "hashes")),
    ]:
        _, cur, peak = _measure_mem(fn)
        caches[name] = {"cur_mb": round(cur, 2), "peak_mb": round(peak, 2)}
    out["resident_caches"] = caches
    out["max_rss_mb"] = round(_rss_mb(), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphAtoms memory benchmark")
    parser.add_argument("--scales", default="1k,10k,30k,alloy28.8k,50k")
    parser.add_argument("--json", default=None)
    parser.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        size, alloy = SCALE_SPECS[args.worker]
        print(json.dumps(_run_case(args.worker, size, alloy)))
        return

    scales = [s.strip() for s in args.scales.split(",") if s.strip()]
    results = []
    for label in scales:
        if label not in SCALE_SPECS:
            raise ValueError(
                f"Unknown scale {label!r}; choose from {list(SCALE_SPECS)}."
            )
        raw = subprocess.check_output(
            [sys.executable, __file__, "--worker", label],
            text=True,
        ).strip()
        row = json.loads(raw)
        results.append(row)
        outer = row["from_ase_outer"]
        wl = row["wl_hash"]
        ds = row["distance_signature"]
        bl = row["bliss"]
        ig = row["resident_caches"]["IGRAPH"]
        csr = row["resident_caches"]["NEIGHBOR_CSR"]
        cl50 = row["select_clusters_50"]
        print(
            f"[{label:10s} N={row['natoms']:5d}] "
            f"outer={outer['ms']:6.1f}ms/{outer['peak_mb']:5.1f}MB "
            f"wl={wl['ms']:5.1f}ms/{wl['cur_mb']:4.1f}MB "
            f"dist={ds['ms']:5.1f}ms/{ds['peak_mb']:5.1f}MB "
            f"bliss={bl['ms']:5.1f}ms/{bl['peak_mb']:4.1f}MB "
            f"ig={ig['peak_mb']:4.2f}MB csr={csr['cur_mb']:4.2f}MB "
            f"cl50={cl50['ms']:5.1f}ms RSS={row['max_rss_mb']:5.1f}MB",
            flush=True,
        )

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
