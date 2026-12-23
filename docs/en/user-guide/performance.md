# Performance & Memory Benchmarks

All benchmarks below were measured on Apple Silicon (macOS arm64, Python
3.12.12, single-threaded `workers=1` unless stated). Reproduce locally with:

```bash
uv run python benchmarks/bench_memory.py
uv run python benchmarks/bench_subiso.py
uv run python benchmarks/bench_parallel.py
```

## Cold-Start Import Latency & Memory

`graphatoms` uses PEP 562 lazy module exports and defers heavy numeric/graph
imports (`scipy`, `ase.geometry`, `pydantic`, `pymatgen`, `rdkit`, `igraph`,
and optional `arrayff`) until actually called:

| Operation | Warm Latency | Peak / RSS Memory | Heavy Deps Loaded |
| --- | --- | --- | --- |
| `import graphatoms` | **6.5 – 8.3 ms** | **~14.7 MB RSS** | None |
| `from graphatoms.system.local_key import local_adsorption_key` (`auto` w/ `arrayff`) | **59.4 ms** | **28.9 MB RSS** | None (`numpy` + `ase.data` only) |
| `from graphatoms.system.local_key import local_adsorption_key` (`GRAPHATOMS_USE_ARRAYFF=0`) | **54.8 ms** | **29.0 MB RSS** | None (`numpy` + `ase.data` only) |
| `check_atoms_is_inner` — Cu(111) 6×6×5 (180 atoms) | **16.0 ms** | **1.62 MB peak** | Down from 95.5 MB peak in v4.0.0 |
| `check_atoms_is_inner` — Cu octahedron (861 atoms) | **72.2 ms** | **1.50 MB peak** | Down from 167.5 MB peak in v4.0.0 |

## Large-Scale Memory & Latency (1,000 – 50,000 Atoms)

Pt(111) periodic slabs (`benchmarks/bench_memory.py --scales 1k,10k,30k,50k`),
reporting `tracemalloc` peak memory and total OS Process Peak RSS:

| Scale ($N$) | `from_ase(is_outer)` | WL `.hash` | `get_distance_signature` | BLISS key | `__IGRAPH` peak | `__NEIGHBOR_CSR` | `select_clusters_many` (50 cores) | Process Peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 139.5 ms / 1.9 MB | 5.9 ms / 0.1 MB | 6.2 ms / 0.7 MB | 4.6 ms / 1.5 MB | 0.35 MB | 0.05 MB | 39.6 ms | 131.0 MB |
| 10,000 | 1.03 s / 4.1 MB | 112.5 ms / 1.3 MB | 42.2 ms / 6.3 MB | 128.7 ms / 6.1 MB | 0.63 MB | 0.48 MB | 100.8 ms | 177.5 MB |
| 30,000 | 3.38 s / 12.0 MB | 359.6 ms / 4.0 MB | 134.5 ms / 17.1 MB | 512.2 ms / 18.2 MB | 0.63 MB | 1.43 MB | 75.9 ms | 270.6 MB |
| 50,000 | 5.42 s / 20.4 MB | 526.6 ms / 6.7 MB | 217.2 ms / 28.9 MB | 997.1 ms / 30.9 MB | 0.63 MB | 2.42 MB | 83.8 ms | 324.4 MB |

Compared to v4.0.0 on 50,000 atoms: `from_ase(is_outer)` peak memory drops
**27.7×** (`564.6 MB → 20.4 MB`), `__IGRAPH` peak drops **70×** (`44.6 MB → 0.63 MB`),
`__NEIGHBOR_CSR` drops **10×** (`24.2 MB → 2.42 MB`), and OS Peak RSS drops
from `850.8 MB → 324.4 MB`.

## Subgraph Isomorphism Backend Comparison

Median of up to 5 runs (`benchmarks/bench_subiso.py`), colours = $256\,Z + \mathrm{CN}$,
times in milliseconds:

| System | $N$ | Pattern | $k$ | Induced | Matches | `igraph-lad` | `igraph-vf2` | `rustworkx` | `networkx` | `rdkit` |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CO/Pt(111) 4×4×4 | 66 | CO + Pt shell | 12 | yes | 6 | 0.30 | 1.28 | 0.68 | 77.62 | 1.23 |
| CO/Pt(111) 4×4×4 | 66 | CO + Pt shell | 12 | no | 6 | 0.26 | 1.00 | 0.20 | 48.97 | 0.64 |
| CO/Pt(111) 8×8×4 | 258 | CO + Pt shell | 12 | yes | 6 | 0.81 | 4.18 | 0.43 | 304.66 | 2.34 |
| CO/Pt(111) 8×8×4 | 258 | CO + Pt shell | 12 | no | 6 | 1.01 | 4.56 | 0.55 | 166.50 | 2.17 |
| Pt octahedron 7 | 231 | Pt(111) site | 10 | yes | 48 | 2.06 | 2.20 | 3.83 | 27.66 | 1.51 |
| Pt octahedron 9 | 489 | Pt(111) site | 10 | yes | 48 | 3.63 | 4.00 | 9.43 | 32.63 | 3.39 |
| Pt octahedron 12 | 1,156 | Pt(111) site | 10 | yes | 336 | 163.87 | 13.15 | 27.17 | 186.08 | 9.98 |
| Pt octahedron 12 | 1,156 | Pt(111) site | 10 | no | 336 | 142.27 | 9.00 | 17.94 | 135.74 | 5.84 |

**Takeaway**: use `algorithm="auto"` (default-friendly) or `rustworkx` on slabs
with distinctive adsorbate patterns, and `igraph-vf2` / `rdkit` on large
homogeneous nanoparticles where many atoms share the same colour.

## High-Throughput Adsorption & Incremental KMC Operators

| Operation | System | Latency | Speedup / Notes |
| --- | --- | --- | --- |
| `local_adsorption_key(method="bliss")` | CH3OH / Cu(111) (70 atoms) | **0.56 ms/frame** | Skips substrate–substrate bonds via cached `MICKDTree` |
| `local_adsorption_key(method="wl")` | CH3OH / Cu(111) (70 atoms) | **0.52 ms/frame** | Zero `igraph` construction |
| `rigid_substrate_bliss_key(distance_digits=1)` | CH3OH / Cu(111) (70 atoms) | **1.21 ms/frame** | **~27× faster** than full `from_ase` + `bliss` (byte-identical) |
| `System.update_local_geometry` | Pt(111) 10,000 atoms | **13.1 ms** | **~80× faster** than full `from_ase` (1,050 ms), bit-identical |
| `Cluster.batch_from_select` (50 cores) | Pt(111) 10,000 atoms | **33.4 ms** | `0.67 ms/core` sharing one `MICKDTree` + CSR |
| `get_match_mode(..., must_intersect=...)` | Pt(111) 10,000 atoms | **21.5 ms** | Compact `int32` rows, local induced subgraph |
| `adsorption_contact_area` (local MIC SASA) | CO / Pt(111) 10,000 atoms | **46.0 ms** | Supercell-invariant ($< 10^{-4}\,\text{\AA}^2$) |
