# GraphAtoms

**The chemical bond-graph core library for atomistic systems — validated frozen
Pydantic models, exact canonical keys, multi-backend subgraph isomorphism,
ITLEE geometric equivalence, local adsorption motifs, incremental KMC
operators, and scalable persistent databases.**

`graphatoms` represents periodic surfaces, nanoparticles, local clusters, and
gas-phase molecules as coloured chemical bond graphs backed by immutable,
`numpydantic`-validated [Pydantic v2](https://docs.pydantic.dev/) models. It
starts lazily in a few milliseconds, scales cleanly to 50,000+ atoms with low
peak RSS, and stands as an independent foundation library with optional
auto-delegation to [`ArrayFF`](https://liugaoyong.github.io/ArrayFF/)
(`>=0.4.0`) for shared mixed-PBC spatial trees and distributed HPC parallelism.

<div class="grid cards" markdown>

-   :material-molecule:{ .lg .middle } **Validated Graph Models & Interop**

    ---

    Immutable `SysGraph`, `System`, `Cluster`, and `Gas` models combining
    structure, bond topology, atom tags, and ideal-gas thermochemistry — with
    lossless conversion to ASE, pymatgen, RDKit, `igraph`, NPZ, PyArrow, and
    IPC array bundles.

    [:octicons-arrow-right-24: Data Models & Interop](user-guide/data-models.md)

-   :material-graph-outline:{ .lg .middle } **Canonical Keys & Subgraph Matching**

    ---

    Exact BLISS, $O(E \log E)$ sparse BLISS, optional nauty, and fast
    Weisfeiler–Lehman hashes; `igraph` (LAD/VF2), `rustworkx`, `networkx`, and
    `rdkit` subgraph isomorphism with compact `int32` rows, `algorithm="auto"`,
    and `CatalogMatcher` multi-pattern matching.

    [:octicons-arrow-right-24: Graphs, Keys & Matching](user-guide/graph-and-matching.md)

-   :material-crystal-ball:{ .lg .middle } **Geometry, ITLEE & Local Motifs**

    ---

    Mixed-PBC `MICKDTree` / `SpatialNeighborIndex`, block-streaming surface
    detection (`is_outer`), Williams (2024) ITLEE equivalence, PBC-aware SASA,
    site-core orbits, and two-level `local_adsorption_key` motifs.

    [:octicons-arrow-right-24: Adsorption Motifs & KMC](user-guide/adsorption-and-kmc.md)

-   :material-database-cog:{ .lg .middle } **Scalable Databases & Parallelism**

    ---

    Uniform `DictDB`, 256-bucket sharded `DirDB`, HDF5 (`AseH5DB` & packed
    `PackedH5DB`), and SQLite (`AseSqliteDB`) storage with native graph reads,
    plus built-in local parallel that automatically unlocks `arrayff.parallel`
    when installed.

    [:octicons-arrow-right-24: Databases & Parallelism](user-guide/databases-and-parallel.md)

</div>

## Quick Install

```bash
pip install graphatoms                        # Standalone core (zero arrayff required)
pip install "graphatoms[arrayff]"             # Optional ArrayFF >=0.4.0 MIC & distributed parallel
pip install "graphatoms[hdf5,hydra,rustworkx]" # HDF5 DB, pymatgen NearNeighbors, Rust VF2
pip install "graphatoms[all]"                 # All scientific optional extras
```

## Ecosystem Role

`GraphAtoms` and [`ArrayFF`](https://liugaoyong.github.io/ArrayFF/) serve as
two independent, zero-mandatory-internal-dependency foundation libraries for
the heterogeneous catalysis simulation stack. When `arrayff>=0.4.0` is
installed alongside `GraphAtoms`, `GraphAtoms` automatically prefers
`arrayff.neighbors` and `arrayff.parallel` while keeping full built-in
fallbacks when absent:

```mermaid
flowchart LR
    A["ArrayFF (Potentials · MC · Parallel Engine)"] -. "optional preferred MIC / parallel" .-> G["GraphAtoms (Chemical Graphs · Persistence)"]
    A --> AD["Adsorption (Configuration Enumeration · Relaxation)"]
    G --> AD
    A --> R["RxNetGen (Reaction Network · OTF-KMC)"]
    G --> R
    AD --> R
```
