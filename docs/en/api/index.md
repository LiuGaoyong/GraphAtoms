# API Reference

`graphatoms` exposes a clean, PEP 562 lazy-loaded Python API organized into
four reference sections:

- **[Core System & Matching (`graphatoms.system`)](system.md)** — `Box`,
  `Matter`, `Energetics`, `Structure`, `BondGraph`, `AtomTag`, `SysGraph`,
  `System`, `Cluster`, `Gas`, local adsorption keys (`SubstrateReference`,
  `local_adsorption_key`, `LocalAdsorptionMotif`, `rigid_substrate_bliss_key`,
  `marked_core_key`), subgraph isomorphism (`subgraph_isomorphisms`,
  `SubgraphMatcher`, `MatchSignature`, `select_subgraph_algorithm`), and
  `match_itlee`.
- **[Geometry & Equivalence (`graphatoms.geometry`)](geometry.md)** —
  `bond_list`, `check_atoms_is_inner`, `check_atom_is_inner`, mixed-PBC
  `MICKDTree` / `SpatialNeighborIndex` / `k_hop_neighbors`, Array-API `mic`,
  ITLEE (`itlee_equiv`, `itlee_check_rows`, `ITLEEReference`), `ase_equivalent`,
  `pymatgen_equivalent`, PBC-aware SASA (`local_sasa`,
  `adsorption_contact_area`), `spglib` symmetry, rotation/Kabsch, and Fibonacci
  sampling.
- **[Databases & Parallel (`database` / `parallel`)](database-and-parallel.md)**
  — `get_db`, `DatabaseABC`, `DictDB`, `DirDB`, `AseH5DB`, `AseSqliteDB`,
  `migrate_keys`, `graphatoms.parallel` batch helpers, and `graphatoms.utils._arrayff`
  optional-backend inspection utilities.
- **[Base Models & Utilities (`base` / `arrayapi` / `utils`)](base-and-utils.md)**
  — `OurBaseModel`, `OurFrozenModel`, `NDArray`, `PydanticConvertFactoryMixin`,
  `PydanticIoFactoryMixin`, `get_pyarrow_schema`, `get_namespace`, `bytestool`,
  `hydra_parse`, `rdutils`, and Array-API `subgraph`.

!!! tip "Fast cold start via PEP 562 lazy exports"
    Importing `graphatoms` or `graphatoms.system.local_key` avoids eagerly
    loading Pydantic, pymatgen, RDKit, `igraph`, `scipy`, and optional
    `arrayff`.
