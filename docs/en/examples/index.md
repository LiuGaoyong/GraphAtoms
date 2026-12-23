# Examples Overview

All code examples in this section are self-contained and verified against
`graphatoms` in both the standalone built-in mode (`GRAPHATOMS_USE_ARRAYFF=0`)
and the optional `arrayff>=0.4.0` accelerated mode.

- **[Systems, Clusters & Gas](systems-and-clusters.md)** — building periodic
  slabs and nanoparticles, surface detection (`is_outer`), symmetry-reduced
  site cores (`get_site_cores`), `Cluster.batch_from_select`, incremental
  `update_local_geometry` / `split_desorbed_gas`, and `Gas` ideal-gas
  thermochemistry.
- **[Matching & Adsorption Motifs](matching-and-motifs.md)** — multi-backend
  subgraph isomorphism (`igraph`/`rustworkx`/`rdkit`), local `must_intersect`
  matching with ITLEE geometric verification, `SubstrateReference` +
  `local_adsorption_key` (BLISS, WL, and H-bonds), `rigid_substrate_bliss_key`,
  PBC-aware `adsorption_contact_area`, and `spglib` symmetry.
- **[Databases, Parallel & Array API](databases-and-parallel.md)** — `DirDB`,
  `AseH5DB`, and `AseSqliteDB` persistence with `session()` and `add_many`,
  key migration (`migrate_keys`), parallel batch workflows
  (`local_adsorption_keys`, `parallel_map`), toggling optional `arrayff`, and
  Array API helpers (`graphatoms.utils.subgraph`, `graphatoms.geometry.mic`).
