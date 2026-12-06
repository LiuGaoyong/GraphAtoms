# graphatoms

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/graphatoms.svg)](https://anaconda.org/conda-forge/graphatoms)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/graphatoms.svg)](https://anaconda.org/conda-forge/graphatoms)
[![PyPI version](https://img.shields.io/pypi/v/graphatoms)](https://pypi.org/project/graphatoms/)
[![PyPI Downloads](https://static.pepy.tech/badge/graphatoms)](https://pepy.tech/projects/graphatoms)

The chemical core classes for graph-theory analysis of atomistic systems.

`graphatoms` represents extended systems, clusters and gas molecules as
coloured bond graphs. Everything is a frozen, validated
[Pydantic](https://docs.pydantic.dev/) model, so structures, energies and
graph metadata can be exchanged, stored and compared without losing type
safety.

> **Scope (v3)**: the application layer — CLI entry points, Hydra configs,
> reaction network generation, KMC runners and parallel executors — now lives
> in [RxNetGen](https://github.com/LiuGaoyong/RxNetGen). This package provides
> the reusable chemical core: `arrayapi`, `dataclasses`, `geometry`, `system`
> and `utils`.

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
- **Symmetry and sites**: spglib symmetry datasets and adsorption site
  enumeration through pymatgen `AdsorbateSiteFinder` or acat.
- **Geometry tooling**: minimum image convention, rotation, sphere sampling
  and distance/bond/neighbour construction.
- **Thermochemistry**: gas-phase enthalpy, entropy and free energy from
  vibrational frequencies, plus minima/transition-state checks.
- **Persistent storage**: a uniform database interface with in-memory
  (`dict`), folder, HDF5 and SQLite backends.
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

### Subgraph isomorphism backends

`get_match_mode(pattern, backend=...)` finds every embedding of a pattern
(for example a cut-out from `Cluster.select`) in a system. Atoms are coloured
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

Supported formats: `dict` (default), `folder`/`dir`, `hdf5`/`h5`, `sqlite`.
Records are stored as ASE `Atoms`; rebuild a graph from a record with
`SysGraph.from_ase()`.

Every backend stores a record under `SysGraph.get_key_for_metadata()`, i.e.
`"<formula>-<BLISS canonical key>"`, so `value in db` and `db[db.key_of(value)]`
behave the same everywhere. `get_db()` opens existing data by default
(`append=True`); `append=False` refuses to touch a non-empty database instead
of truncating it. `db.add_many(values)` stores a batch in one transaction.

Databases written by graphatoms 3.x used a different key; convert them once
with:

```python
from graphatoms.system.database import migrate_keys

migrate_keys("old.h5", "new.h5", format="hdf5", parse_bonds={"method": "raw"})
```

## Module structure

```
src/graphatoms/
├── arrayapi/          # array-API namespace resolution and typing
├── base/              # Pydantic/numpydantic base models, serialization,
│                      # PyArrow schemas
├── geometry/          # bond_list, inner_outer (surface detection), mic,
│                      # rotation, sample, itlee
├── system/            # core classes
│   ├── atoms.py       # Box, Energetics, Matter, Structure
│   ├── bonds.py       # BondGraph: graph metrics, hashes, matching
│   ├── graph.py       # SysGraph: structure + bonds + atom tags
│   ├── system.py      # System: full periodic/extended systems
│   ├── cluster.py     # Cluster: movable/fixed regions around a site
│   ├── gas.py         # Gas: ideal-gas thermochemistry
│   └── database/      # memory, folder, HDF5, SQLite backends, migration
└── utils/             # bytestool, parser (Hydra), rdutils, subgraph
tests/                 # pytest suite (test data in tests/data/)
benchmarks/            # performance benchmarks
```

The most used classes are re-exported from the package root:

```python
from graphatoms import SysGraph, System, Cluster, Gas
from graphatoms.system.database import get_db
from graphatoms.geometry import bond_list, check_atoms_is_inner
```

Neighbour lists and point-pair distances come from
[`arrayff`](https://pypi.org/project/arrayff/) (`arrayff.neighbors`), not
from `graphatoms.geometry`.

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
- arrayff >= 0.0.1
- pymatgen > 2023.6
- rdkit >= 2025
- numpy >= 2, < 3
- scipy >= 1.10
- array-api-compat >= 1.10
- array-api-extra >= 0.11
- pyarrow >= 21
- pandas >= 2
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

## License

GPL-3.0-or-later

## Authors

- LiuGaoyong (liugaoyong_88@163.com)

## Links

- Homepage: https://github.com/LiuGaoyong/GraphAtoms
- Repository: https://github.com/LiuGaoyong/GraphAtoms
- Issues: https://github.com/LiuGaoyong/GraphAtoms/issues/
