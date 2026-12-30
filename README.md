# graphatoms

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/graphatoms.svg)](https://anaconda.org/conda-forge/graphatoms)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/graphatoms.svg)](https://anaconda.org/conda-forge/graphatoms)
[![PyPI version](https://img.shields.io/pypi/v/graphatoms)](https://pypi.org/project/graphatoms/)
[![PyPI Downloads](https://static.pepy.tech/badge/graphatoms)](https://pepy.tech/projects/graphatoms)
[![Docs](https://img.shields.io/badge/docs-EN%20%7C%20%E4%B8%AD%E6%96%87-blue)](https://liugaoyong.github.io/GraphAtoms/)

The chemical core classes for graph-theory analysis of atomistic systems.

`graphatoms` represents extended systems, clusters and gas molecules as
coloured bond graphs. Everything is a frozen, validated
[Pydantic](https://docs.pydantic.dev/) model, so structures, energies and
graph metadata can be exchanged, stored and compared without losing type
safety.

## Features

- **Validated graph models**: `SysGraph`, `System`, `Cluster` and `Gas` are
  immutable Pydantic models with `numpydantic`-checked arrays.
- **Multi-format interoperability**: build from and export to ASE `Atoms`,
  pymatgen `Structure`/`Molecule`, RDKit molecules, igraph graphs and plain
  dictionaries.
- **Chemical graph analysis**: bond perception, neighbour lists, hop
  distances, chordless cycles, connected components, Weisfeiler–Lehman
  hashes, canonical keys (BLISS, optional nauty) and SMARTS extraction.
- **Structure matching**: pattern-to-system matching
  (`BondGraph.get_match_mode`) with igraph, rustworkx, networkx or RDKit
  subgraph isomorphism, and system-to-system equivalence via coloured graph
  isomorphism, **ITLEE** — Invariant and Tolerant Local Environment
  Equivalence (Williams, 2024) — or ASE/pymatgen structure matchers.
- **Symmetry, sites and adsorption tooling**: spglib symmetry datasets,
  adsorption site enumeration through pymatgen/acat, WL/BLISS site-core
  reduction with orbit degeneracies (`get_site_cores`, `return_orbits=True`),
  local adsorption motif canonical keys (`local_adsorption_key`,
  `LocalAdsorptionMotif`, `SubstrateReference`, `rigid_substrate_bliss_key`),
  PBC-aware local SASA (`adsorption_contact_area`, `local_sasa`), and
  zero-copy adsorption pose generation (`compute_site_frame`,
  `generate_adsorption_poses`, `Gas.get_anchor_candidates`).
- **Incremental & spatial primitives**: reusable `SpatialNeighborIndex` /
  `MICKDTree`, bounded local `k_hop_neighbors`, `Cluster.batch_from_select`,
  O(local) `SysGraph.update_local_geometry`, `add_adsorbate`, `remove_atoms`
  and `split_desorbed_gas`.
- **Thermochemistry**: gas-phase enthalpy, entropy and free energy from
  vibrational frequencies, plus minima/transition-state checks.
- **Persistent storage**: a uniform database interface with in-memory
  (`dict`), sharded folder (`DirDB`), HDF5 (`AseH5DB` and packed flat-array
  `PackedH5DB`), and SQLite backends, native `get_graph` / `get_many_graphs`
  reads, lossless `AtomTag` round-trips, and persistent `session()` context
  managers.
- **Parallel batch processing**: Single-operator `workers=` parameters
  (`check_atoms_is_inner`, `bond_list`, `itlee_check_rows`,
  `Cluster.batch_from_select`, `DatabaseABC.add_many`, `DirDB`, and
  `local_adsorption_keys`) include built-in local `serial`/`thread`/
  `multiprocessing`/`joblib` execution with BLAS thread pinning, and
  automatically prefer optional `arrayff>=0.4.0` (`graphatoms[arrayff]`) when
  installed to unlock `ray`, `dask`, `dask-mpi`, and `mpi` distributed
  backends.  All single-object APIs default to `workers=1` so they compose
  safely inside external distributed jobs.
- **Array API compatibility**: backend-agnostic helpers that work with
  NumPy, PyTorch, JAX, CuPy and other array-API-compliant libraries.

## Installation

```bash
pip install graphatoms
```

With conda:

```bash
conda install -c conda-forge graphatoms
```

Python 3.12 or newer is required.

## Quick start

### A periodic system and a local cluster

```python
import numpy as np
from ase.build import fcc111

from graphatoms.system import Cluster, System

atoms = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
system = System.from_ase(
    atoms,
    parse_bonds={"method": "raw"},
    parse_atoms_is_outer_or_not=True,  # detect surface atoms
)

print(system.formula, system.natoms, system.nbonds)
print(system.is_periodic, system.idx_outer)

# Grow a movable cluster around atom 0; atoms farther than `env_threshold`
# are fixed, and atoms closer than `max_moved_threshold` may move.
cluster = Cluster.from_select(
    system,
    core=np.array([0]),
    method="hop",
    max_moved_threshold=1,
    env_threshold=2,
)
print(cluster.ncore, cluster.nmoved, cluster.nfix)
```

### A gas molecule

```python
import numpy as np

from graphatoms.system import Gas

gas = Gas.from_name("CH4", sticking=1.0)
gas = gas.update_energetics(
    energy=-0.5,
    fmax=0.02,
    frequencies=np.array(
        [1300.0, 1300.0, 1300.0, 1500.0, 1500.0, 1500.0, 2900.0, 2900.0, 2900.0]
    ),
)

print(gas.formula, gas.natoms)
print(gas.get_enthalpy(temp=300.0))
print(gas.get_free_energy(temp=300.0))
```

### Equivalence checks

```python
# `other` is another SysGraph with the same number of atoms.
same_topology = system.is_equivalent(other, method="graph")
same_geometry = system.is_equivalent(
    other,
    method="itlee",
    tolerance=0.1,  # L2 tolerance in Å
    fields=("numbers", "is_fix"),
)
```

`method="graph"` compares the coloured bond graph (hash bucket first, then
igraph isomorphism). `method="itlee"` compares equal-sized coloured point
clouds under rotation, translation and atom permutation. `method="ase"` and
`method="pymatgen"` compare the 3D structures with ASE's
`SymmetryEquivalenceCheck` or pymatgen's `StructureMatcher` (periodic) /
`HungarianOrderMatcher` (molecules and clusters); pass their tolerances with
`geometry_kwargs={...}`. For pattern-to-system queries, use
`BondGraph.get_match_mode`.

### Canonical keys

```python
system.get_canonical_key("bliss")  # igraph BLISS (default)
system.get_canonical_key(
    "nauty"
)  # nauty, needs `pip install graphatoms[nauty]`
system.get_canonical_key("weisfeiler_lehman")  # fast hash, can collide
```

`bliss` and `nauty` are exact canonical labellings of the graph coloured by
atomic number and coordination number: two systems get the same key exactly
when their coloured graphs are isomorphic. The two methods produce different
strings, so do not mix them in one database. Database keys use `bliss`.
For very large systems, `get_canonical_key("bliss_sparse")` computes an exact
BLISS key hashed from the sorted canonical edge list in $O(E \log E)$ instead
of the $O(N^2)$ upper-triangle bitmap; it uses its own digest domain and is
not interchangeable with `"bliss"`. Pass `distance_digits=2` to incorporate
quantized bond lengths (with default `distance_mode="star"` for star-multiset
signatures or `distance_mode="edge"` for exact edge-weighted canonicalization
via coloured bond-midpoint subdivision).

### Subgraph isomorphism backends

`get_match_mode(pattern, backend=...)` finds every embedding of a pattern
(for example a cut-out from `Cluster.select`) in a system. By default it
returns compact `(N_match, N_pattern)` rows with no `-1` padding; pass
`return_match_target="sparse"` for a zero-padding `(N_match, N_system)` CSR
matrix storing 1-based pattern indices (`match_rows_to_sparse`), or
`return_match_target=True` for the legacy dense `(N_match, N_system)` layout
(deprecated because of $O(N_{\text{match}} N_{\text{system}})$ memory).
`count_match_sites(rows, active_cols=...)` / `count_distinct_sites` counts
distinct unordered target-atom sets, `unique_sites=True`
(`deduplicate_match_sites`) keeps one representative row per physical site,
and `matchmode2nmatch` rejects the dense layout with a `ValueError`. Pass
`target_subset=...` / `candidate_targets=...`, `changed_atoms=..., nbr_hops=...`
or `must_intersect=...` to restrict matching to a local induced subgraph.
Exact colour/degree and rarest-colour BFS pre-pruning shrink large targets
automatically before invoking the graph backend. Compact rows use `int32`
indices whenever `N_system < 2^31`. Atoms are coloured
by **atomic number and coordination number together** (`Z * 256 + CN`), so a
surface atom only matches a surface atom of the same element and CN.
`only_number_color=True` colours by `Z` alone.

| `backend`   | Install                         | Algorithm           |
|-------------|---------------------------------|---------------------|
| `igraph`    | included (default)              | LAD (default) or VF2 |
| `rustworkx` | `pip install graphatoms[rustworkx]` | VF2 (Rust)      |
| `networkx`  | `pip install graphatoms[networkx]`  | VF2 (pure Python) |
| `rdkit`     | included                        | `GetSubstructMatches` |

All backends return the same rows in the same order. `induced=True`
(default) requires an induced subgraph: no extra bond may exist between
matched atoms. `induced=False` returns monomorphisms. The RDKit backend
stores the colours as isotope labels on unsanitized dummy atoms, so it works
for metals as well as molecules. The low-level function is
`graphatoms.system.subiso.subgraph_isomorphisms`.

Benchmark (`uv run python benchmarks/bench_subiso.py`), colours = Z + CN,
times in ms, median of up to 5 runs. macOS arm64, Python 3.12.12,
igraph 1.0.0, rustworkx 0.18.1, networkx 3.6.1, rdkit 2026.3.5:

| System | N | Pattern | k | Induced | Matches | igraph-lad | igraph-vf2 | rustworkx | networkx | rdkit |
|---|---|---|---|---|---|---|---|---|---|---|
| CO/Pt(111) 4x4x4 | 66 | CO + Pt shell | 12 | yes | 6 | 0.30 | 1.28 | 0.68 | 77.62 | 1.23 |
| CO/Pt(111) 4x4x4 | 66 | CO + Pt shell | 12 | no | 6 | 0.26 | 1.00 | 0.20 | 48.97 | 0.64 |
| CO/Pt(111) 8x8x4 | 258 | CO + Pt shell | 12 | yes | 6 | 0.81 | 4.18 | 0.43 | 304.66 | 2.34 |
| CO/Pt(111) 8x8x4 | 258 | CO + Pt shell | 12 | no | 6 | 1.01 | 4.56 | 0.55 | 166.50 | 2.17 |
| Pt octahedron 7 | 231 | Pt(111) site | 10 | yes | 48 | 2.06 | 2.20 | 3.83 | 27.66 | 1.51 |
| Pt octahedron 7 | 231 | Pt(111) site | 10 | no | 48 | 2.23 | 2.50 | 3.31 | 82.41 | 1.58 |
| Pt octahedron 9 | 489 | Pt(111) site | 10 | yes | 48 | 3.63 | 4.00 | 9.43 | 32.63 | 3.39 |
| Pt octahedron 9 | 489 | Pt(111) site | 10 | no | 48 | 3.63 | 3.63 | 6.33 | 94.13 | 3.20 |
| Pt octahedron 12 | 1156 | Pt(111) site | 10 | yes | 336 | 163.87 | 13.15 | 27.17 | 186.08 | 9.98 |
| Pt octahedron 12 | 1156 | Pt(111) site | 10 | no | 336 | 142.27 | 9.00 | 17.94 | 135.74 | 5.84 |

In short: igraph LAD and rustworkx are fastest on slabs with a small,
distinctive pattern; RDKit and igraph VF2 are fastest when many atoms share
the pattern colours (large clusters); networkx is 10-300x slower and is
meant as a reference.

### Symmetry and adsorption sites

```python
from graphatoms.geometry import (
    find_sites_acat,  # pip install graphatoms[acat]
    find_sites_pymatgen,
    get_equivalent_atoms,
    get_symmetry_dataset,
)

dataset = get_symmetry_dataset(atoms)  # spglib: space group, operations
labels = get_equivalent_atoms(atoms)  # symmetry class per atom
sites = find_sites_pymatgen(atoms)  # every ontop/bridge/hollow site
sites = find_sites_acat(atoms, surface="fcc111")  # ontop/bridge/fcc/hcp
```

Both site finders return `AdsorptionSite(kind, position, indices, normal)`;
`indices` are the surface atoms forming the site. On Pt(111) 4x4 both give
16 ontop and 48 bridge sites on the same atoms, and acat's 16 fcc + 16 hcp
equal pymatgen's 32 hollows. `find_sites_pymatgen(symm_reduce=0.01)` keeps
one site per symmetry class. acat 2.0.3 calls `np.in1d`, which NumPy 2
removed; graphatoms adds the alias only while acat runs. acat cluster sites
(`kind="cluster"`) need `asap3`, which is not installed by default.
spglib treats slabs and clusters as fully periodic cells including the
vacuum, so it only finds symmetry the box allows.

For periodic slabs, a local `Cluster` extracted with `Cluster.from_select`
(or any local `Cluster`) is MIC-unwrapped automatically before
`is_equivalent(..., method="itlee")` comparison, so `tolerance > 0` works
without raising `NotImplementedError`. Full periodic `System`/`SysGraph`
objects still reject ITLEE comparison; use `method="graph"` or
`geometry.ase_equivalent`/`pymatgen_equivalent` instead.

### Storage

```python
from pathlib import Path

from graphatoms.system import SysGraph
from graphatoms.system.database import get_db

db = get_db(
    format="hdf5", path=Path("systems.h5")
)  # pip install graphatoms[hdf5]
db.add(SysGraph.from_ase(atoms, parse_bonds={"method": "raw"}))

for key in db:
    stored = SysGraph.from_ase(db[key], parse_bonds=None)
    print(key, stored.formula)
```

Supported formats: `dict` (default), `folder`/`dir`, `hdf5`/`h5`,
`packed_h5`/`packed_hdf5`, `sqlite`. Pass `read_only=True` to `get_db()` to
open existing `sqlite`, `hdf5`, or `packed_h5` databases strictly read-only.
Records can be read directly as `SysGraph` subclasses via
`db.get_graph(key, cls=System)` / `db.get_many_graphs(keys)` without an
`Atoms` round-trip, or via `db[key]` as ASE `Atoms` (all backends preserve
`AtomTag` fields, `coordination`, `distance` and `sticking`).

Every backend stores a record under `SysGraph.get_key_for_metadata()`, i.e.
`"<formula>-<BLISS canonical key>"` (or `key_method="bliss_sparse"` for
$O(E \log E)$ keys on very large systems), so `value in db` and
`db[db.key_of(value)]` behave the same everywhere. `get_db()` opens existing
data by default (`append=True`); `append=False` refuses to touch a non-empty
database instead of truncating it. `DirDB` shards writes into 256 prefix
buckets by default (`shard_depth=1`) while reading legacy flat `.npz`
directories transparently and keeping an in-memory O(1) key index; `AseH5DB`
and `AseSqliteDB` cache keys in memory and expose `with db.session():` for
persistent handles. `db.add_many(values, workers=...)` stores a batch in one
transaction and optionally computes record keys in parallel.

### Parallel batch processing

```python
from graphatoms.parallel import parallel_map
from graphatoms.system import Cluster, System
from graphatoms.system.local_key import local_adsorption_keys

systems = parallel_map(
    lambda a: System.from_ase(a, parse_atoms_is_outer_or_not=True),
    atoms_list,
    backend="thread",  # cKDTree/BLAS release the GIL
    workers=4,
)
keys = local_adsorption_keys(
    adsorbate_frames, reference=substrate_ref, workers=4
)
clusters = Cluster.batch_from_select(
    system, cores, method="distance", workers=4
)
```

`graphatoms` ships a zero-external-dependency built-in local parallel layer
(`serial`, `thread`, `multiprocessing`, `joblib`) with thread-safe BLAS
thread pinning and once-per-worker `shared_state` / `state_factory`
broadcasting.  When optional `arrayff>=0.4.0`
(`pip install "graphatoms[arrayff]"`) is installed, all internal parallelism
(`check_atoms_is_inner`, `itlee_check_rows`, `Cluster.batch_from_select`,
`DatabaseABC.add_many`, `DirDB`, and `graphatoms.parallel.*`) automatically
prefers `arrayff.parallel`, unlocking distributed `ray`, `dask`, `dask-mpi`,
and `mpi` backends as well (`match_many` and `match_targets` accept
`exec_backend=...` independently of the subgraph-isomorphism `backend`).  Set
`GRAPHATOMS_USE_ARRAYFF=0` to force the built-in implementations even when
`arrayff` is installed.  Single-object APIs always default to `workers=1` so
`graphatoms` composes cleanly inside outer `joblib`, `ray`, `dask-mpi`, or
`mpi` workflows.

Databases written by graphatoms 3.x used a different key; convert them once
with:

```python
from graphatoms.system.database import migrate_keys

migrate_keys("old.h5", "new.h5", format="hdf5", parse_bonds={"method": "raw"})
```

## Performance and memory benchmarks

Measured on macOS arm64 (Apple Silicon, Python 3.12.12, single-threaded
`workers=1` unless stated). Reproduce with
`uv run python benchmarks/bench_memory.py`.

### Cold-start import and small/medium memory

| Operation | Latency | Peak / RSS Memory | Notes |
| --- | --- | --- | --- |
| `import graphatoms` | 7.4 ms | 14.7 MB RSS | PEP 562 lazy exports; 0 heavy deps loaded |
| `from graphatoms.system.local_key import ...` | 89.8 ms | 28.7 MB RSS | No Pydantic, pymatgen, RDKit, pandas, PyArrow |
| `check_atoms_is_inner` — Cu(111) 6x6x5 (180 atoms) | 16.0 ms | 1.62 MB peak | Down from 95.5 MB peak in v4.0.0 |
| `check_atoms_is_inner` — Cu octahedron (861 atoms) | 72.2 ms | 1.50 MB peak | Down from 167.5 MB peak in v4.0.0 |

### Large-scale memory and latency (1,000 – 50,000 atoms)

Pt(111) periodic slabs (`benchmarks/bench_memory.py --scales 1k,10k,30k,50k`),
showing `tracemalloc` peak memory and total process Peak RSS:

| Scale (N) | `from_ase(is_outer)` | WL `.hash` | `get_distance_signature` | BLISS key | `__IGRAPH` peak | `__NEIGHBOR_CSR` | `select_clusters_many` (50 cores) | Process Peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 139.5 ms / 1.9 MB | 5.9 ms / 0.1 MB | 6.2 ms / 0.7 MB | 4.6 ms / 1.5 MB | 0.35 MB | 0.05 MB | 39.6 ms | 131.0 MB |
| 10,000 | 1.03 s / 4.1 MB | 112.5 ms / 1.3 MB | 42.2 ms / 6.3 MB | 128.7 ms / 6.1 MB | 0.63 MB | 0.48 MB | 100.8 ms | 177.5 MB |
| 30,000 | 3.38 s / 12.0 MB | 359.6 ms / 4.0 MB | 134.5 ms / 17.1 MB | 512.2 ms / 18.2 MB | 0.63 MB | 1.43 MB | 75.9 ms | 270.6 MB |
| 50,000 | 5.42 s / 20.4 MB | 526.6 ms / 6.7 MB | 217.2 ms / 28.9 MB | 997.1 ms / 30.9 MB | 0.63 MB | 2.42 MB | 83.8 ms | 324.4 MB |

Compared to v4.0.0 on 50,000 atoms: `from_ase(is_outer)` peak memory drops
from **564.6 MB -> 20.4 MB** (`27.7x`), `__IGRAPH` peak drops from
**44.6 MB -> 0.63 MB** (`70x`), `__NEIGHBOR_CSR` drops from **24.2 MB ->
2.42 MB** (`10x`), and total OS Peak RSS drops from **850.8 MB -> 324.4 MB**.

### High-throughput adsorption and incremental KMC operators

| Operation | System | Latency | Speedup / Notes |
| --- | --- | --- | --- |
| `local_adsorption_key` (`method="bliss"`) | CH3OH / Cu(111) (70 atoms) | 0.56 ms/frame | Skips substrate-substrate bonds via cached `MICKDTree` |
| `local_adsorption_key` (`method="wl"`) | CH3OH / Cu(111) (70 atoms) | 0.52 ms/frame | Zero `igraph` construction |
| `rigid_substrate_bliss_key(distance_digits=1)` | CH3OH / Cu(111) (70 atoms) | 1.21 ms/frame | ~27x faster than full `from_ase` + `bliss` (byte-identical) |
| `System.update_local_geometry` | Pt(111) 10,000 atoms | 13.1 ms | **80x faster** than full `from_ase` (1,050 ms), bit-identical |
| `Cluster.batch_from_select` (50 cores) | Pt(111) 10,000 atoms | 33.4 ms | 0.67 ms/core sharing one `MICKDTree` + CSR |
| `get_match_mode(..., must_intersect=...)` | Pt(111) 10,000 atoms | 21.5 ms | Compact `int32` rows, local induced subgraph |
| `adsorption_contact_area` (local MIC SASA) | CO / Pt(111) 10,000 atoms | 46.0 ms | Supercell-invariant (`< 1e-4 A^2` across 3x3 vs 5x5) |

## Module structure

```
src/graphatoms/
├── arrayapi/          # array-API namespace resolution and typing
├── base/              # Pydantic/numpydantic base models, serialization,
│                      # PyArrow schemas (exact == and symmetric is_close)
├── geometry/          # bond_list, inner_outer, neighbors (MIC KD-tree),
│                      # mic, rotation, sample, sasa, itlee, sites, symmetry
├── parallel/          # parallel_map, batch facades, Layer-0 _exec, _builtin
├── system/            # core classes (strict acyclic internal split)
│   ├── atoms.py       # Box, Energetics, Matter, Structure
│   ├── bonds.py       # BondGraph (+ _canonical, _cycles, _match_utils)
│   ├── subiso.py      # 4-backend subgraph isomorphism (+ _subiso_backends)
│   ├── local_key.py   # local adsorption keys (+ _local_bonds, _substrate_ref)
│   ├── graph.py       # SysGraph (+ _tags, _match_dispatch, _mutations, _io)
│   ├── system.py      # System & site-core enumeration (+ _sites)
│   ├── cluster.py     # Cluster: movable/fixed regions around a site
│   ├── gas.py         # Gas: ideal-gas thermochemistry
│   └── database/      # lazy exports: memory, folder, HDF5, SQLite, migrate
└── utils/             # _arrayff probe, bytestool, parser (Hydra), rdutils,
                       # subgraph
tests/                 # pytest suite (test data in tests/data/)
benchmarks/            # performance benchmarks
```

The most used classes are re-exported from the package root:

```python
from graphatoms import SysGraph, System, Cluster, Gas
from graphatoms.system.database import get_db
from graphatoms.geometry import bond_list, check_atoms_is_inner
```

Mixed-PBC neighbour queries and `MICKDTree` live in
`graphatoms.geometry.neighbors` (with a full built-in implementation that
automatically prefers optional [`arrayff`](https://pypi.org/project/arrayff/)
`>=0.4.0` when installed).

## Data model

`SysGraph` combines four mixins:

| Mixin       | Contents                                                        |
| ----------- | --------------------------------------------------------------- |
| `Structure` | `numbers`, `positions`, `cell`/`pbc`, plus `Energetics`         |
| `BondGraph` | bond `pair`, `shift`, `order`, `coordination`, derived `P`/`CN` |
| `AtomTag`   | boolean tags `is_adsorbate`, `is_outer`, `is_core`, `is_fix`    |
| `GasMixin`  | `sticking` coefficient and the derived `is_gas` flag            |

`System` is a `SysGraph` for the full system, `Cluster` is a selected,
possibly partially fixed region of it, and `Gas` adds a `sticking`
coefficient and ideal-gas thermodynamics. All of them accept
`from_ase()`, `to_ase()`, `from_dict()`/`to_dict()`, `from_igraph()`/
`to_igraph()` and, where meaningful, pymatgen/RDKit conversions.

## Requirements

Runtime dependencies:

- Python >= 3.12
- ase >= 3.28
- pymatgen > 2023.6
- rdkit >= 2025
- numpy >= 2, < 3
- scipy >= 1.10
- array-api-compat >= 1.10
- array-api-extra >= 0.11
- pyarrow >= 21
- igraph >= 0.11
- numpydantic
- pydantic >= 2.10
- annotated-types
- joblib
- omegaconf >= 2.1
- pyyaml >= 6.0
- tomli-w
- typing-extensions
- spglib >= 2

Optional extras:

| Extra       | Adds            | Used for                                   |
|-------------|-----------------|--------------------------------------------|
| `arrayff`   | arrayff>=0.4.0  | preferred MIC neighbors & distributed parallel (`ray`/`dask`/`dask-mpi`/`mpi`) |
| `snappy`    | python-snappy   | faster compression                         |
| `rustworkx` | rustworkx       | `backend="rustworkx"` subgraph matching    |
| `networkx`  | networkx        | `backend="networkx"` subgraph matching     |
| `nauty`     | pynauty         | `get_canonical_key("nauty")` (no Windows build) |
| `acat`      | acat            | `find_sites_acat`                          |
| `hdf5`      | h5py            | `get_db(format="hdf5")` / `AseH5DB`        |
| `hydra`     | hydra-core      | `parse_bonds={"method": "pymatgen", ...}` |
| `all`       | all of the above |                                           |

## Development

Use [uv](https://docs.astral.sh/uv/) for the development environment:

```bash
uv sync                   # creates .venv with the dev group
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest             # tests/
uv run pytest benchmarks  # benchmark suite
```

These are the same checks CI runs. `pixi` is only used to keep
`pixi.lock` in sync (`pixi lock`) for the conda package build.

## Array API compatibility

`graphatoms.arrayapi` resolves the active array namespace, and
`graphatoms.utils.subgraph` implements backend-agnostic graph helpers:

- `subgraph()` — extract an induced subgraph from edge indices
- `map_index()` — map indices to positions in a reference index array
- `index_to_mask()` — convert indices to a boolean mask
- `maybe_num_nodes()` — infer the node count from edge indices

These functions only use Array API standard operations, so the same code runs
on NumPy, PyTorch and JAX arrays.

## Version Compatibility

`GraphAtoms` (`>=4.2.0`) has **no mandatory internal dependencies** and stands
alongside [`arrayff`](https://pypi.org/project/arrayff/#history) as an
independent foundation library. Installing `arrayff>=0.4.0`
(`pip install "graphatoms[arrayff]"`) is optional and automatically enables
preferred delegation to `arrayff.neighbors` and `arrayff.parallel` (with
seamless built-in fallbacks when absent or when an older `arrayff<0.4.0` is
present). Verified [PyPI](https://pypi.org/project/graphatoms/#history)
version combinations:

| [`graphatoms`](https://pypi.org/project/graphatoms/#history) | Python | [`arrayff`](https://pypi.org/project/arrayff/#history) | Notes |
| --- | --- | --- | --- |
| `4.2.0 - 4.2.2` | `3.12 - 3.13` | `>=0.4.0` (optional) | Standalone with built-in MIC & local parallel; prefers `arrayff.neighbors` & `arrayff.parallel` automatically when `arrayff>=0.4.0` is installed |
| `4.1.0` | `3.12 - 3.13` | `0.2.0 - 0.3.0` | Compact `int32` subgraph matching and two-level local BLISS motifs |
| `4.0.0` | `3.12 - 3.13` | `0.2.0 - 0.3.0` | BLISS canonical DB key and module layout overhaul |
| `3.1.0 - 3.1.1` | `3.12 - 3.13` | `0.0.1 - 0.1.0` | First `graphatoms` release depending on `arrayff` |
| `3.0.0` | `3.12 - 3.13` | — | Standalone (prior to `arrayff` dependency) |
| `1.1.0 - 2.3.3` | `3.12 - 3.13` | — | Legacy 3-round WL hash era; standalone |
| `0.0.2 - 1.0.0` | `>=3.10` | — | Initial prototype releases; standalone |

## License

GPL-3.0-or-later

## Authors

- LiuGaoyong (liugaoyong_88@163.com)

## Links

- Documentation: https://liugaoyong.github.io/GraphAtoms/
- Homepage: https://github.com/LiuGaoyong/GraphAtoms
- Repository: https://github.com/LiuGaoyong/GraphAtoms
- Issues: https://github.com/LiuGaoyong/GraphAtoms/issues/
