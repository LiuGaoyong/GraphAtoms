# Changelog

All notable releases of `graphatoms` are linked to their corresponding
[PyPI release history](https://pypi.org/project/graphatoms/#history).

## [4.2.2] - 2026-12-30

- **PyPI**: <https://pypi.org/project/graphatoms/4.2.2/>

### Added

- `read_only: bool = False` on `AseH5DB` (and forwarded by `get_db(format="hdf5", ...)` and `migrate_keys`); passing `read_only=True` to backends without read-only mode (`dict`, `folder`) now emits a `UserWarning` instead of being silently ignored.
- Opt-in `topology_include_hbond_acceptors: bool = False` on `local_adsorption_key`, `local_adsorption_keys`, and `SysGraph.get_local_canonical_key` so H-bond-only physisorbed motifs can expand `substrate_topology` (`"binding"` / `"shell"`) around substrate H-bond acceptors while keeping default keys 100% byte-identical to v4.2.1.
- `update_is_outer: bool = True` keyword parameter on `SysGraph.update_geometry`.

### Changed

- `get_db(format="packed_h5", compression=None)` now explicitly disables HDF5 dataset compression (omitting `compression` still defaults to `"lzf"`).
- Zero-bond structures (`SysGraph.from_dict` / `from_ase` / `Cluster.select`) normalize empty bond tables to `pair=None` and mark all atoms outer when `parse_atoms_is_outer_or_not=True` instead of raising `RuntimeError`.
- `Energetics` now raises `ValueError` on non-finite vibrational frequencies and when `harmonic_tst_prefactor(..., mode="vineyard")` sees `len(f_is) != len(f_ts) + 1`; `Cluster.update_geometry` raises `ValueError` if an inconsistent stored `coordination` would underflow below zero.
- `itlee` single-atom / empty patterns align `normal_cur` to `normal_ref` via shortest-arc rotation under `normal_guard`; pure topological disconnected `get_match_mode(..., use_itlee=False, must_intersect=...)` and `CatalogMatcher` search the full target graph instead of clipping by reference spatial span.
- 1D periodic wire symmetry detection (`get_symmetry_dataset`, `get_equivalent_atoms`) builds equal-length or 120-degree hexagonal transverse vacuum cells so axial `C4`/`D4h` and `C3`/`C6`/`D6h` symmetries are preserved; `get_point_group_equivalent_atoms` unwraps finite periodic molecules split across PBC boundaries while leaving extended slabs/bulks untouched.

### Fixes

- **Canonical Keys & Site Enumeration (100% v4.2.1 byte-compatible on default paths)**:
  - `_canonical_edge_weighted_key` (`distance_mode="edge"`) validates finite non-negative distances and switches to compact rank colours + sorted weight-table BLAKE2b binding when `10**distance_digits` would overflow `int64`, keeping ordinary `distance_digits` byte-identical to v4.2.1.
  - `local_adsorption_key`: uses exact per-candidate periodic-image `H->A` displacement vectors in narrow periodic cells (`MICKDTree.query_all_images`), respects prebuilt `SysGraph.pair` substrate bonds, and recomputes clean-substrate `CN`/WL under custom `parse_bonds`/`pair_overrides` when `SubstrateReference` used a different bond rule.
  - `_sites`: boundary-aware Wigner-Seitz tied-image cycle closure on small `2x2` cells (preserving 4-fold `fcc(100)` hollows without accepting true periodic winding loops) and tag-aware `reduce_method="wl"` when `respect_tags=True`.
- **Geometry, ITLEE & SASA**:
  - Built-in `MICKDTree`: adaptive `k_probe` doubling when periodic self-images crowd `query_nearest`, plus `1e-12` boundary slack on `d == cutoff`.
  - `itlee` & `itlee_match`: closed-form `normal_guard` alignment for rank-0/1/2 and near-planar O(3) point clouds, collinear `match_local_itlee` 2-point axis + Hungarian solver, 2D per-row `normal_cur` slicing, distance-only boundary rescue (never bypassing `normal_guard`), and lazy triangle-inequality `r_min` ambiguity check in `itlee_check_rows` (`benchmarks/bench.py` `itlee_rows`, 12 atoms x 2,000 rows, median of 15 reps: `12.145 ms -> 6.970 ms`, `1.74x` faster at `n=100`; `11.985 ms -> 7.128 ms`, `1.68x` faster at `n=1000`).
  - `_torus_median_shift` (`geometry._neighbors_builtin`): torus circular-mean + wrapped-median periodic translation estimator resistant to `+-L/2` wraps and up to 50% outliers, shared by `SubstrateReference`, `detect_substrate_reconstruction`, and `adsorption_contact_area` (which also handles pure-metal substrate atom permutations and rigid cluster rotations).
  - `inner_outer`: isolated non-periodic atoms with `<= 2` neighbours (e.g. linear `CO2`/`HCN`/`C2H2` centres) are always classified outer with resolution-floor exposure `1 / N_samples` (`1e-3`).
- **Mutations, Thermochemistry & Databases**:
  - `Cluster.update_geometry` and `update_adsorption(local_update=False)` preserve external parent coordination deltas; `update_local_geometry(..., parse_bonds=None)` refreshes `is_outer` when positions move; `Gas` mutations preserve all-`False` `is_outer`.
  - `Gas` thermochemistry (`get_zpe`, `get_enthalpy`, `get_entropy`, `get_free_energy`) now applies `low_freq_treatment="drop"` consistently.
  - Databases: transactional dataset resize/index rollback in `PackedH5DB._save_many`; external multi-writer cache invalidation (`single_writer=False`) and cross-thread `session()` guards on `compact()` in `PackedH5DB`, `AseH5DB`, and `AseSqliteDB`; `BEGIN IMMEDIATE` write transactions, post-commit key-cache eviction on delete, and `species`-table SQL prefiltering for custom-key `query(formula=...)` in `AseSqliteDB` (plus vectorized `natoms` + element-count prefiltering in `PackedH5DB.query`); `allow_pickle=False` atomic `.npz` writes and `os.scandir` exact-case collision checks on case-insensitive APFS/NTFS in `DirDB`; periodic `Gas` metadata preservation in `migrate_keys`.

## [4.2.1] - 2026-12-26

- **PyPI**: <https://pypi.org/project/graphatoms/4.2.1/>

### Added

- `exclude_adsorbate_atoms: bool = False` on `System.get_site_core`, `get_site_core_idx`, and `get_site_cores` to mask pre-existing adsorbate atoms during multi-adsorbate / co-adsorption site enumeration while preserving full symmetry-breaking coloring from co-adsorbates.
- `CatalogMatcher` (`graphatoms.system.subiso`) for batched multi-pattern subgraph matching with shared target graph preparation and reusable match signatures.
- `GraphAtoms` batch and canonical-key enhancements (`local_adsorption_keys` fast paths) remaining 100% backward-compatible with v4.2.0.

## [4.2.0] - 2026-12-23

- **PyPI**: <https://pypi.org/project/graphatoms/4.2.0/>

### Added

- `OurBaseModel.is_close(other, rtol=1e-5, atol=1e-8)` for symmetric approximate floating-point/array equality across model fields, containers, and nested models.
- `exec_backend` parameter on `graphatoms.parallel.match_many` and `match_targets` to select local/distributed execution backends independently of the subgraph-isomorphism `backend`.
- `read_only: bool = False` on `AseSqliteDB` and `get_db(...)` (used automatically by `migrate_keys` when reading SQLite sources).
- Opt-in `substrate_topology: Literal["none", "binding", "shell"] = "none"` on `local_adsorption_key`, `local_adsorption_keys`, and `SysGraph.get_local_canonical_key` (`"binding"` adds static clean-substrate edges among binding atoms to distinguish co-adsorbate spacing; `"shell"` adds the 1-hop clean-substrate neighbourhood to distinguish close-packed fcc vs. hcp hollow sites while preserving v4.1.0 byte-identical default keys).
- Opt-in `distance_mode: Literal["star", "edge"] = "star"` on `canonical_key_from_arrays`, `SysGraph.get_canonical_key`, and `rigid_substrate_bliss_key` (`"edge"` performs exact edge-weighted canonicalization via coloured bond-midpoint subdivision while keeping `"star"` byte-identical to v4.1.0 by default).
- Canonical `ITLEEResult` name in `graphatoms.geometry.itlee` (preserving `ITLIEEResult` as an exact alias) and inversion-symmetric `antipodal_fibonacci_lattice` in `graphatoms.geometry.sample`.
- Public multi-hop `BondGraph.get_neighbors(..., hop=1)` backed by CSR BFS (`k_hop_neighbors`).
- Public `DatabaseABC.put` and `DatabaseABC.put_many` for precomputed-key writes and database merges.
- Public `SysGraph.to_array_bundle()` and `SysGraph.from_array_bundle()` covering all Pydantic model fields for shared-memory/IPC transport.
- `SysGraph.get_key_for_metadata(..., method="bliss" | "bliss_sparse" | "wl" | "auto", wl_threshold=2000)`.
- `select_subgraph_algorithm`, `algorithm="auto"`, and `MatchSignature` in `graphatoms.system.subiso`.
- Bilingual (English / Simplified Chinese) MkDocs Material + `mkdocstrings` documentation (`mkdocs.yml`, `docs/en/`, `docs/zh/`, optional `graphatoms[docs]` extra) with automated GitHub Pages deployment (`.github/workflows/docs.yml`).
- Refactored GitHub Actions CI/CD workflows (`.github/workflows/ci.yml`, `publish.yml`, `docs.yml`) with `paths-ignore`, `concurrency`, `uv lock --check`, dedicated standalone no-`arrayff` CI job, `check_tag` release version verification, and native `gh release` publishing.

### Breaking changes

- `OurBaseModel.__eq__` is now exact, symmetric, and transitive (`-0.0 == +0.0`, `NaN != NaN`), preserving Python's `a == b => hash(a) == hash(b)` invariant for frozen models; use `OurBaseModel.is_close(other, rtol=..., atol=...)` for approximate floating-point comparisons.
- `System.get_site_core` / `get_site_core_idx` / `get_site_cores` now default to `reduce_method="bliss"` (exact automorphism orbits, distinguishing fcc vs. hcp and multi-element alloy sites) and reject non-contractible periodic winding cycles, collinear cycles, and thin slab-spanning vertical cycles.
- WL vertex hashing (`BondGraph._weisfeiler_lehman_step`, `wl_hashes_from_arrays`, and `_local_bonds`) now uses explicit `\x00`/`|` delimiters to eliminate deterministic heteronuclear hash collisions, and `local_adsorption_key(..., substrate_color="wl")` hashes deterministic 3-hop WL digests rather than global rank order. Because these fixes change canonical WL/site-core digests, existing stored keys should be migrated with `migrate_keys`.
- `graphatoms.arrayapi.get_namespace` now returns `array_api_compat.numpy` by default (instead of raw `numpy`) so Array API calls such as `xp.finfo(arr)`, `xp.clip`, `xp.count_nonzero`, and `xp.unique_values` conform to the standard; pass `use_compat=False` to request raw `numpy`.

### Changed

- Reorganized parallel and optional `arrayff` integration modules into a strict acyclic DAG with zero circular imports:
  - Upgraded `graphatoms.parallel` into a package (`parallel/__init__.py`, `parallel/_exec.py`, `parallel/_builtin.py`) with zero top-level imports of `geometry/` or `system/`, preserving 100% compatible `from graphatoms.parallel import ...` public exports.
  - Moved `graphatoms._arrayff` to `graphatoms.utils._arrayff` so both `geometry/` and `parallel/` share capability probing cleanly.
  - Converted `graphatoms.system.database.__init__` to PEP 562 lazy exports (cutting `import graphatoms.system.database` cold-start time by ~14× and eliminating `database <-> migrate` coupling).
  - Split internal implementations of `graph.py` (`_tags.py`, `_match_dispatch.py`, `_mutations.py`, `_io.py`), `local_key.py` (`_local_bonds.py`, `_substrate_ref.py`), `bonds.py` (`_cycles.py`, `_match_utils.py`), `subiso.py` (`_subiso_backends.py`), and `system.py` (`_sites.py`) while keeping 100% backward-compatible public re-exports.
- Decoupled `arrayff` from mandatory runtime dependencies into the optional
  `graphatoms[arrayff]` extra (`arrayff>=0.4.0`):
  - `graphatoms.geometry.neighbors` and `check_atom_is_inner` now prefer
    `arrayff.neighbors` automatically when `arrayff>=0.4.0` is installed and
    fall back seamlessly to a built-in mixed-PBC MIC / `MICKDTree`
    implementation (including tilted partial-PBC orthogonal-cell fixes and
    lazy `scipy`/`ase` imports) otherwise, controllable via
    `GRAPHATOMS_USE_ARRAYFF=0`.
  - `graphatoms.parallel`, `DirDB` I/O pools, `DatabaseABC.add_many`,
    `Cluster.batch_from_select`, `check_atoms_is_inner`, and `itlee_check_rows`
    prefer `arrayff.parallel` (unlocking `ray`/`dask`/`dask-mpi`/`mpi`
    backends) when `arrayff>=0.4.0` is installed and fall back seamlessly to
    built-in `serial`/`thread`/`multiprocessing`/`joblib` execution with BLAS
    thread pinning and `state_factory` broadcasting when absent.
  - Kept `graphatoms.parallel` local batch wrappers (`parallel_map`,
    `from_ase_many`, `canonical_keys`, `match_many`, `match_targets`,
    `local_adsorption_keys`) active without external-package deprecation
    warnings (only `select_clusters_many` recommends `Cluster.batch_from_select`).
- Deprecated `graphatoms.geometry.{find_sites_pymatgen, find_sites_acat, compute_site_frame, generate_adsorption_poses}` in favour of `adsorption.geometry`.
- Removed unused `pandas` runtime dependency.

### Fixes

- **Geometry & Physics**:
  - `geometry.mic`: fixed `general_find_mic` on 3D Minkowski-reduced triclinic cells (centering fractional displacements into `[-0.5, 0.5)^3` before `{-1, 0, 1}^3` search), fixed `translate_pretty` on duplicate fractional layer coordinates via cyclic max-gap selection, and fixed `wrap_positions` on `pbc=False` zero-cell inputs and `np.bool_` scalars.
  - `geometry.neighbors` & `_neighbors_builtin`: added unified orthogonalized partial-PBC cell normalization, rejected `NaN` cutoffs in `MICKDTree` / `SpatialNeighborIndex` / MIC pair queries, and added atomic number bounds validation in `has_steric_clash`.
  - `geometry.bond_list`, `compare`, `sites`, `symmetry`: orthogonalized/padded non-periodic axes even when `rank == 3` (preventing false cross-vacuum bonds and spurious 3D symmetry); rejected negative `multiply_factor`; normalized `pymatgen_equivalent` `stol` by physical slab volume and added `charge_spin_check=False` + ITLEE fallback for radicals and symmetric tops (`NH3`, `PH3`, `Cu3H`); fixed `find_sites_pymatgen` for tilted/negative-z cells, stepped `fcc211`, `fcc100` hollows, `1x1` cells, and `positions=("all",)`.
  - `geometry.inner_outer`: normalized negative `index`, stripped explicit CSR zeros, Minkowski-reduced skewed periodic cells before enumerating `lattice_shifts`, validated `COV_R` atomic numbers, and restricted single-neighbor occlusion to the forward hemisphere (fixing terminal hydrides such as `La-H`), in addition to removing the erroneous `d >= r_j` lower bound, switching to `antipodal_fibonacci_lattice`, and retaining periodic self-images.
  - `utils.rdutils`, `geometry.sasa`, and `geometry.adsorption`: preserved radical valences (`SetNoImplicit(True)`) in fallback SMILES so open-shell radicals and surface species round-trip stoichiometrically; handled `UNSPECIFIED` bonds in `_get_adjacency` and rejected `order=0` in `get_sdf_str`; deduplicated distinct coincident spheres in `local_sasa`, preserved `adsorbate_indices` order, aligned reordered/relaxed substrates via `SubstrateReference`, and stripped periodic boxes from isolated `Gas` in `adsorption_contact_area`; fixed 2×2 Wigner-Seitz flips, periodic self-image clashes, center-anchored linear azimuth sweeps, and multidentate (`>= 3` anchors) SVD plane alignment in `adsorption.py`.
  - `geometry.rotation.kabsch` now returns the true RMSD ($\sqrt{\frac{1}{N}\sum \|r_i\|^2}$) instead of the unnormalized Frobenius norm, with empty-array and shape guards; `geometry.itlee` eliminates catastrophic cancellation in `_procrustes_l2`, freezes `ITLEEReference` arrays, and rejects non-finite `delta_from_energy_error` inputs; `geometry.sample.inverse_3d_sphere_surface_sampling` draws i.i.d. uniform points on $S^2$.
- **Graph, Canonical Keys & Matching**:
  - Compressed vertex colours before `igraph` BLISS calls (preventing `int32` overflow on `distance_digits=9`), upgraded `distance_signature_from_arrays` fast packing to unsigned `uint64` with edge/distance length validation, and fixed `n == 1` periodic self-loop parity in `_local_bonds._bond_pairs_general`.
  - Fixed `SubstrateReference._map_indices_with_disp` identity-fast-path threshold (`min(1.8, 0.4 * d_min_same)`) for permutation invariance on short bonds (e.g. graphene 1.42 Å) and orthogonalized fractional periodic fallback for rotated cells; hardened `local_adsorption_key` with partitioned int64 colour spaces and 3-hop deterministic WL substrate colours.
  - Fixed `itlee_match` boundary-aware unwrapping (rescuing 2×2 Wigner-Seitz flips and disconnected patterns across `L/2`), unified `tolerance=None/0` and `verify_exact=False` with `return_metrics=True`, rejected `NaN` tolerances, fixed `must_intersect` + `unique_sites` lowest-RMSD deduplication, made `matchmode2nmatch` delegate to exact `count_match_sites`, allowed full-coverage `Cluster` patterns (`pattern.coordination is not None`), and made `_unwrap_periodic_cluster_positions` permutation-invariant.
  - Fixed `utils.subgraph` boolean-list masks and `map_index` `int8` overflow, and `BondGraph.get_neighbors` boolean mask / scalar `bool` handling.
  - `_pattern_diameter_bound` computes exact all-pairs BFS diameter; `subiso` guards 0-edge targets, rejects self-loops consistently, and supports `SubgraphMatcher(algorithm="auto")`.
- **Cluster, Mutations, IO, Thermochemistry & Security**:
  - `Cluster.select2dct` reorders `movefixtag` alongside sorted `sub_idxs` (and accepts Python lists); `Cluster.from_select(..., as_isolated_cluster=True)` strips cross-PBC wrap-around bonds and recomputes Euclidean distances.
  - `SysGraph._remove_atoms` decrements `coordination` by exact broken-bond counts (preserving external CN on movable boundary atoms); `_update_geometry` refreshes `is_outer`; `_update_adsorption(parse_bonds=None)` preserves existing bonds; `nfix == 0` `Cluster` objects support all update operators and ASE round-trips; `Gas` composition changes drop stale `symmetry_number`/`spin`.
  - Fixed `_sysgraph_from_dict` scalar `pbc` and slow-path `pair=None` clobbering, `from_ase` honoring explicit `parse_bonds`, igraph round-trip preserving `Gas` attributes and `pair is None`, `FixAtoms` force filtering in `fmax`, `NaN` rejection in `check_minima`/`check_ts`, permutation-invariant `SysGraph.smarts`, read-only freezing of all cached array properties and `get_igraph()` defensive copies, and recursive `_target_` safety validation in `utils.parser.hydra_parse` (blocking dangerous execution modules/builtins while allowing scientific class/classmethod/factory callables).
  - `Gas`: added MIC unwrapping for periodic boxes, bounded max-perpendicular-distance linearity checks (`0.05 Å`), rot/trans noise filtering (`-50 cm^-1`) on gas-phase TS, separated Truhlar entropy clamping (`clamp_vib=True`) from unclamped ZPE/enthalpy (`G = H - T*S`), validated half-integer `spin`, allowed `sticking=0.0`, and added open-shell ground-state spin defaults (`C`, `N`, `O`, `Si`, `P`, `S`, `B2`, `NH`, `CH2`, `O2`, `S2`).
- **Models, Serde, Databases, Parallel & Array API**:
  - `base.arrays`, `base.model`, `base.serialize`, `base.arrow_schema`: added self-describing endian-safe `\x00GAND1\x00` wire header with `-0.0 -> +0.0` normalization and bare `NDArray` JSON validation/freezing; rejected plain strings in Python validation mode; unpacked 0-d NPZ scalars; preserved `NaN`/`Inf` in `to_dict(pyarrow_compatible=True)` and allowed arbitrary Python lists; decoded JSON before applying `parse_bonds` in `SysGraph.from_str`; preserved outer `Field` metadata and Optional dict values in `get_pyarrow_schema`.
  - Databases (`abc`, `memory`, `sqlite`, `hdf5`, `folder`, `migrate`): added atomic `_op_lock` guarding `add`/`put` against TOCTOU; replaced `AseSqliteDB` `db.delete` (`VACUUM`) with single-transaction atomic deletes, per-thread `threading.local()` sessions, `NaN`/`Inf` energy preservation, disk-backed `_contains` probes, and read-only WAL/immutable directory support; staged atomic HDF5 group swaps and rejected `"."`/`".."`; preserved valid `"foo.tmp.bar"` keys, cross-`shard_depth` probes, and case-collision detection in `DirDB`; opened SQLite `src` strictly read-only in `migrate_keys` and cleaned `-wal`/`-shm` sidecars on failure.
  - `parallel` & `utils._arrayff`: preserved distributed backends (`ray`/`dask`/`dask-mpi`/`mpi`) without local serial short-circuiting or driver-CPU `workers` clamping; normalized `backend="AUTO"`; aligned `match_many` `backend="rdkit", algorithm="lad"` between `workers=1` and `workers>=2`; reset locks in `os.register_at_fork` to prevent fork deadlocks; added thread-safe ref-counted BLAS limits without mutating `os.environ` in `MainProcess`; rejected `bool`/`< -1` workers and `chunksize <= 0`; preserved `ImportError` `__cause__` and eliminated `_UNSET` sentinel races in `utils._arrayff`.
  - `arrayapi.compat`: defaulted `get_namespace` to `array_api_compat.numpy` and honored custom `__array_namespace__` overrides on `np.ndarray` subclasses.

## [4.1.0] - 2026-12-20

- **PyPI**: <https://pypi.org/project/graphatoms/4.1.0/>

### Breaking changes

- `BondGraph.get_match_mode`, `SysGraph.get_match_mode`, `match` and
  `match_itlee` now default to `return_match_target=False`, returning compact
  `int32` `(N_match, N_pattern)` rows with no `-1` padding instead of the
  legacy dense `(N_match, N_system)` layout.  Passing
  `return_match_target="sparse"` returns a zero-padding `(N_match, N_system)`
  CSR matrix storing 1-based pattern indices (`match_rows_to_sparse`), while
  `return_match_target=True` still returns the dense layout with a
  `DeprecationWarning`.  `matchmode2nmatch` raises `ValueError` for dense
  target layouts; use the new exact `count_match_sites(rows, active_cols=...)`
  / `count_distinct_sites`, `deduplicate_match_sites(rows)` /
  `unique_sites=True`, and `only_count=True` now returns the number of
  distinct unordered target-atom sets.
- `SysGraph.update_adsorption` now defaults to `mark_as_core=False` so newly
  added adsorbate atoms do not overwrite substrate site-core tags (pass
  `mark_as_core=True` for the previous behaviour).
- `System.get_site_core(reduce_method="wl")` now sorts per-atom WL hashes
  within each candidate site before hashing so equivalent heteronuclear
  surface sites (e.g. `(Pt, Cu)` vs `(Cu, Pt)` bridges) no longer split
  depending on atom-index order.
- `use_itlee=True` with `tolerance=None` or `tolerance=0` now emits a
  `UserWarning` that geometric verification is skipped.  Negative tolerances
  still raise `ValueError`.
- `get_site_core()` / `analysis_site()` enumerate chordless cycles with direct
  CSR adjacency instead of igraph LAD, so the representative atom-index mask
  chosen for symmetry-equivalent cycles sharing a WL hash can differ while the
  set of unique site environments is unchanged.
- `SysGraph.get_itlee_equiv` / `is_equivalent(method="itlee")` now supports
  local periodic `Cluster` objects by MIC-unwrapping their coordinates; full
  periodic `System`/`SysGraph` still raise `NotImplementedError`.
- `DirDB` now defaults to `shard_depth=1` (256-bucket `<bucket>/<key>.npz`
  layout) while transparently indexing and reading legacy flat `<key>.npz`
  directories.

### Added

- **Local adsorption canonical keys & motifs** (`graphatoms.system.local_key`,
  re-exported at package root): `SubstrateReference`, `local_adsorption_key`,
  `local_adsorption_keys`, `LocalAdsorptionMotif` (`return_details=True`),
  `marked_core_key`, and `rigid_substrate_bliss_key`.  Supports
  `method="bliss" | "nauty" | "wl"`, optional `hbond_min_angle` (`D-H...A`
  angle filter), `pair_overrides` for custom element-pair cutoffs, and integer
  index sequences for `is_adsorbate`.
- **Site-core orbits & sparse site cores**: `System.get_site_core` supports
  `reduce_method="wl" | "bliss"`, `active` mask filtering, and
  `return_orbits=True` returning `(unique_masks, orbit_counts, orbit_groups)`.
  New compact `int32` APIs `System.get_site_core_idx()` and
  `System.get_site_cores(max_ncore=3, surface_only=True, ...)` never allocate
  dense `(S, N)` boolean matrices.
- **Reusable spatial index & incremental graph operators**:
  - `SpatialNeighborIndex`, `MICKDTree` (`PeriodicImageTree` alias), and
    bounded local `k_hop_neighbors` in `graphatoms.geometry` +
    `SysGraph.get_spatial_index()` and `SysGraph.get_neighbor_csr()`.
  - `Cluster.batch_from_select(...)` and `Cluster.from_select(...,
    unwrap_to_core=..., as_isolated_cluster=...)`.
  - `SysGraph.update_local_geometry(new_positions, changed_indices, ...)` for
    O(local) incremental bond, `coordination`, `distance` and `is_outer`
    updates (`check_atoms_is_inner(..., target_indices=...)`).
  - `SysGraph.add_adsorbate`, `SysGraph.remove_atoms`,
    `SysGraph.split_fragments`, and `SysGraph.split_desorbed_gas`.
  - `SysGraph.from_ase(..., parse_bond_distance=True)` and
    `bond_pairs_raw(..., pair_overrides=..., return_distances=True)` for
    single-pass bond + distance perception; pure-array
    `canonical_key_from_arrays`.
- **PBC-aware SASA & zero-copy adsorption pose generation**:
  - `geometry.local_sasa` and `geometry.adsorption_contact_area` (multi-image
    MIC shell, supercell-invariant, direct C++ RDKit `RWMol`).
  - `geometry.compute_site_frame` (`SiteFrame`),
    `geometry.generate_adsorption_poses` (zero full-system `Atoms.copy()`),
    `Gas.get_anchor_candidates` (monatomic, linear, planar, non-planar and
    bidentate), and deterministic `rng` support in `geometry.rotation.rotate`
    and `geometry.sample.inverse_3d_sphere_surface_sampling`.
- **Subgraph matching enhancements**: `get_match_mode(...,
  candidate_targets=..., target_subset=..., changed_atoms=...,
  must_intersect=..., nbr_hops=..., unique_sites=...)`,
  `count_distinct_sites(rows, active_cols=...)`, `match_rows_to_sparse`,
  `SubgraphMatcher`, and automatic exact colour/degree/rarest-colour BFS
  pre-pruning.
- **Scalable databases**: `DatabaseABC.get_graph` and `get_many_graphs` across
  all 4 backends; `DictDB` stores `SysGraph` directly; `DirDB` prefix sharding
  + in-memory key index; `AseH5DB` and `AseSqliteDB` in-memory key sets +
  `with db.session():` persistent handle context managers; optional
  `key_method="bliss_sparse"`; `DatabaseABC.add_many(..., workers=...)`.
- **Parallel batch processing** (`graphatoms.parallel`): `parallel_map`,
  `from_ase_many`, `canonical_keys`, `local_adsorption_keys`, `match_many`,
  `match_targets` and `select_clusters_many`; worker BLAS threads pinned to 1.
- `get_canonical_key("bliss_sparse")` / `canonical_key_sparse` (O(E log E)
  BLISS digest), `ITLEEReference`, `itlee_check_rows(..., workers=...)`,
  `check_atoms_is_inner(..., workers=...)`, `bond_list(..., workers=...)`,
  `rdutils.rdmol2ase(mol, conformer_id=-1)`, and `benchmarks/bench_memory.py`.

### Fixes

- `AseSqliteDB` now persists and restores all atom tags (`is_outer`,
  `is_core`, `is_adsorbate`, `is_fix`), `coordination`, `distance`, and
  `sticking` losslessly (matching `DirDB` and `AseH5DB`); `Gas.from_ase`
  preserves `atoms.info["sticking"]` when `sticking` is not passed explicitly.
- `utils.subgraph.maybe_num_nodes` and `subgraph` now handle empty `(2, 0)` /
  `(0, 2)` edge arrays safely even with non-empty `subset` and
  `num_nodes=None`.
- `Cluster.from_select(method="distance")`: fixed periodic mirror overwrite
  (`np.minimum.at`), honoured per-axis `pbc` (slabs no longer wrap across the
  vacuum gap) and stopped rounding non-core atoms into `tag=0`.
- `OurBaseModel.__eq__`: fixed scalar tolerance check being dead code and
  bool/NaN comparisons; string/object ndarrays no longer hit `np.allclose`.
- `bytestool.hash_string(..., algo=...)` honours non-default algorithms;
  `serialize.read_npz` closes the `NpzFile`; `to_dict` handles empty and
  non-string lists cleanly.
- `rdutils`: removed top-level `@staticmethod` wrappers and import-time
  `RDLogger.DisableLog`, validated SMILES in `smiles2rdmol`, built RDKit
  molecules directly via C++ `RWMol` + `Conformer` (no XYZ string formatting),
  and read conformers directly in `rdmol2ase`.
- `subgraph.map_index` works with empty and immutable Array API inputs;
  `chordless_cycles` handles scalar `batch` and chordless C3-C6 directly.
- Thread safety: ref-counted lock for the acat `np.in1d` patch, `RLock` +
  WAL/busy_timeout for `AseSqliteDB`, `RLock` for `AseH5DB`, parallel `DirDB`
  IO, and removed non-thread-safe `warnings.catch_warnings` blocks.
- `OurBaseModel.__getstate__` delegates to `super().__getstate__()` and drops
  only non-field cached derived properties while preserving Pydantic v2 slots;
  `SubstrateReference.__getstate__` drops its derived KD-tree cache.

### Performance

- **PEP 562 lazy imports & `arrayapi` fast path**: `import graphatoms` drops
  from ~2.1–3.7 s / 223 MB RSS to **~7 ms / 14.7 MB RSS** (zero heavy
  dependencies loaded); `from graphatoms.system.local_key import ...` loads in
  **~90 ms / 28.7 MB RSS** without Pydantic, pymatgen, RDKit, pandas or
  PyArrow; `arrayapi/typing.py` (10,005 lines) is hidden behind `TYPE_CHECKING`.
- **Small/medium & 50k-atom memory**:
  - `check_atoms_is_inner` BLAS dot-product block streaming cuts peak memory
    on Cu(111) 180 atoms from 95.5 MB to **1.62 MB**, Cu octahedron (861
    atoms) from 167.5 MB to **1.50 MB**, and Pt 50,000 atoms from 546.5 MB to
    **20.4 MB** (`from_ase_outer` OS peak RSS: 850.8 MB -> **324.4 MB**).
  - `__IGRAPH` chunked edge streaming (44.6 -> **0.63 MB** at 50k),
    `__NEIGHBOR_CSR` compact `int32` (24.2 -> **2.42 MB**), WL hashing
    without UCS-4 copies (29.6 -> **6.7 MB**), `get_distance_signature`
    integer-ranked sorting (120.4 -> **28.9 MB**), `itlee_check_rows`
    bounded `pdist` checks (703.1 -> **< 10 MB**), and `int32` compact match
    rows (640x–6,000x smaller than dense target arrays).
- **High-throughput adsorption & KMC operators**:
  - `local_adsorption_key` skips substrate-substrate bond perception via
    `SubstrateReference`'s cached `MICKDTree` and cell invariants (**~0.56 ms/frame**
    BLISS, **~0.52 ms/frame** WL on 70-atom complexes);
    `rigid_substrate_bliss_key(distance_digits=1)` runs in **~1.2 ms/frame**
    (vs 33.2 ms full `from_ase` + `bliss`).
  - `System.update_local_geometry` runs in **~13 ms** on 10,000-atom Pt(111)
    vs 1,050 ms full `from_ase` (**~80x faster**); `Cluster.batch_from_select`
    slices 50 cores on 10k atoms in **~33 ms** (`0.67 ms/core`);
    `get_match_mode(..., must_intersect=...)` runs in **~21.5 ms** on 10k
    atoms; `adsorption_contact_area` evaluates local MIC SASA on 10k atoms in
    **~46 ms** (supercell-invariant).
  - Warm pickles of a 1k-atom `System` drop from 295.5 KB / 1.65 ms to
    77.5 KB / 0.08 ms; `get_site_core(reduce_method="bliss")` uses one
    `automorphism_group()` call; `Cluster.__select_by_hop` uses O(local) CSR
    k-hop BFS instead of full-graph `igraph.distances`.

## [4.0.0] - 2026-12-06

This release fixes several bugs that produced wrong results, reorganizes the
package, and changes some public names. Read **Breaking changes** before
upgrading. Databases written by 3.x must be migrated (see below).

### Breaking changes

- **Import paths** (no compatibility aliases are kept):

  | 3.x                                      | 4.0                                    |
  | ---------------------------------------- | -------------------------------------- |
  | `graphatoms.dataclasses`                 | `graphatoms.base`                      |
  | `graphatoms.dataclasses._numpydantic`    | `graphatoms.base.arrays`               |
  | `graphatoms.dataclasses._pydanticModel`  | `graphatoms.base.model`                |
  | `graphatoms.dataclasses._pydanticMixin`  | `graphatoms.base.serialize`            |
  | `graphatoms.dataclasses._pydantic2pyarrow` | `graphatoms.base.arrow_schema`       |
  | `graphatoms.geometry._bond_list`         | `graphatoms.geometry.bond_list`        |
  | `graphatoms.geometry._inner_outer`       | `graphatoms.geometry.inner_outer`      |
  | `graphatoms.system.sysCluster`           | `graphatoms.system.cluster`            |
  | `graphatoms.system.sysGas`               | `graphatoms.system.gas`                |
  | `graphatoms.system.database.dict`        | `graphatoms.system.database.memory`    |
  | `graphatoms.system.database.dir`         | `graphatoms.system.database.folder`    |
  | `graphatoms.system.database.sqliteASE`   | `graphatoms.system.database.sqlite`    |

  `from graphatoms import System, Cluster, Gas, SysGraph` now works.
  `graphatoms.dataclasses.graph.Graph` was unused and is removed.
- **Database keys** are now `"<formula>-<BLISS canonical key>"` in every
  backend. 3.x used the 3-round WL hash, which gives the same key to some
  different structures (e.g. cyclohexane and two cyclopropanes), and the
  HDF5/SQLite backends stored records under a different key than `add()`
  looked up. Convert old databases once with
  `graphatoms.system.database.migrate_keys(src, dst, format)`; the source is
  only read.
- `get_db()` now defaults to `append=True` (open existing data). With
  `append=False` an existing file or non-empty folder raises
  `FileExistsError` instead of being truncated. Unknown `format` values raise
  `ValueError` instead of silently returning an in-memory database.
- `DatabaseABC` is a `Mapping` only (it no longer claims `MutableSet`);
  `add()` still returns `bool`. New: `add_many()`, `key_of()`.
- `BondGraph.hashes` is no longer a model field. It is a read-only cached
  value, is not serialized, and is ignored if present in input data.
- `BondGraph.nsymmetry` is renamed to `n_graph_automorphisms`. It was used as
  the rotational symmetry number in `Gas` thermochemistry, which is wrong (see
  Fixes).
- `is_outer` (surface detection) results change; the old values were wrong
  (see Fixes). Anything derived from them (`Cluster` selection, site cores)
  can change too.
- `Cluster.from_select(method="hop")`: thresholds are hop counts. The
  defaults are now 2 (moved) / 3 (environment) hops instead of the Angstrom
  defaults 8 / 15; non-integer hop thresholds raise `ValueError`.
- `Structure.update_geometry()` now drops energy, fmax and frequencies by
  default, like `SysGraph.update_geometry()`; pass
  `exclude_energetics=False` to keep them.
- `read()` refuses `.pkl`/`.pickle` files unless `allow_pickle=True`, because
  loading a pickle can run arbitrary code. `read_pickle()` is unchanged.
- `get_match_mode()` raises `ValueError` when `tolerance`, `other_tolerance`
  or `return_metrics` are given without `use_itlee=True` (they used to be
  silently ignored).
- ITLEE equivalence (`is_equivalent(method="itlee")`, `get_itlee_equiv`)
  raises `NotImplementedError` for periodic systems instead of comparing raw
  Cartesian coordinates.
- `utils.subgraph.subgraph()` raises `ValueError` for a `(2, 2)` edge array
  unless `edge_layout="2xE"` or `"Ex2"` is given.
- `geometry.bond_list()` always returns a CSR matrix (it returned a dense
  `(0, 2)` array for empty input).
- The bond-length signature (`get_distance_signature`, and the
  `distance_digits` variants of `get_canonical_key`) now includes the element
  pair of each bond, so its values differ from 3.x.
- Validation errors in models raise `ValueError` (wrapped by pydantic in
  `ValidationError`) instead of `AssertionError`.
- Arrays stored in models are copied and read-only.
- `get_match_mode(algorithm="vf2")` now returns induced subgraph matches,
  like `"lad"` always did; pass `induced=False` for the old (monomorphism)
  behaviour. `match()`/`get_match_mode()` raise `TypeError`/`ValueError`
  instead of `AssertionError` for bad inputs.
- `SysGraph.smarts` is canonical: the same adsorbate gives the same string
  regardless of atom order, so stored values differ from 3.x.
- ITLEE matching on periodic systems (`get_match_mode(use_itlee=True)`)
  unwraps every candidate across the cell boundary; counts change (see
  Fixes).
- `h5py` and `hydra-core` are optional: install `graphatoms[hdf5]` for
  `get_db(format="hdf5")` / `AseH5DB`, and `graphatoms[hydra]` for
  `parse_bonds={"method": "pymatgen", ...}`. Both are in `all`. Without
  them the package still imports; using the feature raises `ImportError`
  naming the extra.
- More input checks raise `ValueError` (or `TypeError`/`ImportError`)
  instead of `AssertionError`, and they no longer disappear under
  `python -O`: `convert_to`/`convert_from`/`read`/`write` with an unknown
  format, `compress`/`hash` with an unknown format or algorithm, `find_mic`
  and `rotate` with wrongly shaped vectors, `Cluster.select` with a
  `movefixtag` of the wrong length, `analysis_site`, `chordless_cycles`,
  `matchmode2nmatch`, `SysGraph.from_igraph` without position attributes,
  and the `BondGraph`/`System` validators.
- `BondGraph` rejects `pair` indices outside `[0, natoms)`. They used to be
  accepted and silently added vertices to the igraph view.
- `ase`, `pyarrow` and `pandas` have lower bounds (`>=3.28`, `>=21`, `>=2`).

### Added

- `graphatoms.system.subiso.subgraph_isomorphisms` and the `backend=`
  / `induced=` arguments of `match()`/`get_match_mode()`: subgraph
  isomorphism with igraph (LAD/VF2), rustworkx, networkx or RDKit, all
  returning identical rows. Vertex colours are `Z * 256 + CN`
  (`BondGraph.node_colors`). README has a benchmark.
- `get_canonical_key("nauty")` via the optional `pynauty`.
- `geometry.ase_equivalent`, `geometry.pymatgen_equivalent` and
  `is_equivalent(method="ase" | "pymatgen", geometry_kwargs=...)`.
- `geometry.get_symmetry_dataset` / `get_equivalent_atoms` (spglib).
- `geometry.find_sites_pymatgen` / `find_sites_acat` returning
  `AdsorptionSite` records.
- `geometry.itlee_check_rows`: batched ITLEE check of many aligned clouds.
- Extras `rustworkx`, `networkx`, `nauty`, `acat`, `all`; `spglib` is now a
  declared dependency (it was only installed through pymatgen).

### Performance

- ITLEE filtering of subgraph matches is one batched SVD instead of one
  call per match: 63.9 -> 26.4 ms (Pt(111) 8x8x4, 384 matches), 6.1 ->
  3.6 ms (Pt octahedron 9), 147.6 -> 116.3 ms (octahedron 12, dominated by
  LAD). Matched rows are identical; RMSD agrees to 1e-12.
- Matching colours are cached integers instead of `np.vectorize(hash)` over
  strings on every call; BLISS keys are cached per object (byte-identical to
  before, so database keys do not change).
- `SysGraph.update_adsorption()` infers bonds once instead of twice: 8.2 ->
  5.0 ms (Pt(111) 6x6x4 + CO), 4.7 -> 2.4 ms (12-atom cluster). The result
  is field-for-field identical.
- `BondGraph.connected_components` groups atoms with one stable sort
  instead of one scan per component: 12.1 -> 1.2 ms for 2744 separate water
  molecules (0.65 -> 0.10 ms for 216). Same arrays in the same order.
- The `BondGraph` validator no longer builds an igraph object to check that
  the graph is simple; `_canonicalize_pair` already guarantees it. Model
  construction (`System.from_dict`) goes 6.4 -> 4.2 ms (Au octahedron, 2736
  atoms) and 29.8 -> 20.0 ms (10425 atoms).
- `get_distance_signature` builds and groups the per-bond strings with
  NumPy: 24.9 -> 16.5 ms (2736 atoms), 107 -> 70 ms (10425 atoms). The
  signature is byte-identical (checked on the ASE g2 set and a Pt slab with
  CO at 0, 2 and 4 digits: 447 comparisons).
  Numbers from `benchmarks/bench_bondgraph.py`, best of 5.

### Fixes

- The SQLite backend never closed its connections: ASE's
  `managed_connection()` uses `sqlite3.Connection` as a context manager,
  which commits but does not close. Python 3.13 reports this as
  `ResourceWarning`, which failed CI.
- ITLEE matching ignored periodic images, so clusters crossing the cell
  boundary looked distorted: the 32 equivalent top sites of a Pt(111) 4x4x4
  slab got 1-8 matches each, now 19 each.
- The ITLEE permutation search recursed once per atom and raised
  `RecursionError` above ~1000 atoms; it is now iterative and visits
  candidates in the same order.
- `SysGraph.smarts` depended on the atom order (9 different strings for 10
  permutations of the same CH3OH/Pt(111) system).

- Per-axis periodicity is kept: `to_ase()` returned `pbc=True` on all axes
  for slabs, and bonds were inferred across the vacuum.
- 2D cells (third cell vector zero, e.g. graphene) are periodic; they were
  treated as molecules and lost their cell.
- Graph colours no longer overflow: `coordination` is uint8 and
  `CN * 200 + Z` wrapped, so e.g. C with CN 4 had the same colour as Sr with
  CN 0. This affected graph isomorphism and BLISS keys.
- `is_outer`: each atom was given a false neighbour (atom 0) and lost every
  neighbour with a lower index, and neighbour radii were looked up by
  position instead of element.
- `only_count=True` with the default `return_match_target=True` returned 1
  instead of the number of matches.
- `subgraph()` misread edge arrays with exactly two edges; `Cluster.select`
  of a 3-atom system sliced `cell`/`pbc` as if they were per-atom data.
- Bond lengths in periodic cells use the exact minimum image (naive rounding
  was off by up to ~0.9-1.8 Angstrom in skewed cells).
- Accessing `.hash` wrote into the frozen model, which changed `==` and
  serialization output.
- `Gas`: linear molecules were detected only when the first atom was at the
  end of the chain (CO2 with C first gave an entropy of `-inf`); the
  rotational symmetry number now comes from the point group (NH3 3, CH4 12,
  C2H6 6 instead of 6, 24, 72; up to 0.064 eV in G at 298 K). New optional
  fields `symmetry_number` and `spin` override the defaults.
- `kabsch()` documents which translation convention it returns.
- `rotate()` without a rotation draws a new random rotation each call (it
  reused one drawn at import time).
- `to_igraph()`/`from_igraph()` keep `is_fix`, `is_core` and
  `is_adsorbate`.
- SQLite backend: records without energy/fmax/frequencies can be stored and
  read; the bond list survives the round trip.
- `check_ts()`/`check_minima()` handle zero or one frequency.
- `model_copy()` (and so `update_geometry`) no longer carries stale cached
  values such as `area`.
- `get_index()` accepts empty lists and NumPy integer scalars and rejects
  negative indices.
- `bond_list(method="pymatgen")` uses the current pymatgen API.
- `DatabaseABC.add()` no longer writes debug files into the working
  directory when positions differ.
- `bond_list(method="raw")` missed bonds when `multiply_factor` was large
  (the neighbour cutoff was `2 * max(r) + 5` Angstrom, shorter than the
  bond criterion). The cutoff is now the bound of the criterion itself; the
  default parameters give exactly the same bonds as before.

### Added

- `geometry.check_atoms_is_inner()`: surface detection for all atoms in one
  call (used by `parse_atoms_is_outer_or_not=True`).
- `DatabaseABC.add_many()`, `DatabaseABC.key_of()`,
  `database.migrate_keys()`.
- `benchmarks/bench.py` (timings) and `benchmarks/compare.py` (checks that
  two source trees give identical hashes, keys, bonds, `is_outer` and site
  cores).

### Performance

Median of 3 runs on Pt(111) slabs, N atoms; outputs are bit-for-bit
identical to the version before these optimizations (`benchmarks/compare.py`,
including N = 10 000).

| Operation                                   | N      | Before  | After   |
| ------------------------------------------- | ------ | ------- | ------- |
| `from_ase(..., parse_atoms_is_outer_or_not)` | 1 000  | 5.7 s   | 0.17 s  |
|                                             | 10 000 | 67.7 s  | 1.65 s  |
| `.hash` (Weisfeiler-Lehman)                 | 10 000 | 2.55 s  | 0.050 s |
| `System.get_site_core()`                    | 10 000 | 4.06 s  | 1.38 s  |
| `from_ase(..., parse_bonds={"method": "raw"})` | 10 000 | 0.40 s | 0.15 s |

`get_canonical_key("bliss")` no longer allocates an N^2/2-byte bit map, so
it stays usable for very large systems; its output is unchanged.

### Packaging and tooling

- Tests, test data, benchmarks and the license moved out of `src/`; the wheel
  contains only the package.
- Dependencies: removed `scikit-learn` (unused) and `tomli`; declared
  `joblib`, `omegaconf` and `annotated-types`, which were imported but not
  declared; `python-snappy` is the `snappy` extra.
- CI runs Ruff, Pyright and pytest (Python 3.12 and 3.13, on Linux and
  macOS); publishing depends on it. The Linux/3.12 job prints a coverage
  report (no threshold). pytest no longer ignores `RuntimeWarning`.
- Ruff also checks docstrings (`D`, Google style), bugbear (`B`), blind
  `except` (`BLE`), simplifications (`SIM`), Ruff-specific rules (`RUF`) and
  `assert` in the package (`S101`). The remaining `assert`s are marked as
  type narrowing or internal invariants.
- `system/graph.py` drops about 220 lines of commented-out converters; the
  ITLEE match helpers moved to `system/itlee_match.py` (`match_itlee` is
  still importable from `system.graph`). Test functions that lived inside
  `utils/bytestool.py`, `utils/rdutils.py` and `system/graph.py` moved to
  `tests/` and `benchmarks/`.
- `AGENTS.md` documents the conventions for coding agents.

## Prior PyPI releases (0.0.2 – 3.1.1)

| Version | Release date (PyPI) |
| ------- | ------------------- |
| [3.1.1] | 2026-12-02          |
| [3.1.0] | 2026-11-03          |
| [3.0.0] | 2026-10-27          |
| [2.3.3] | 2026-10-20          |
| [2.3.2] | 2026-10-20          |
| [2.3.1] | 2026-10-19          |
| [2.3.0] | 2026-10-19          |
| [2.2.0] | 2026-10-13          |
| [2.1.1] | 2026-09-27          |
| [2.1.0] | 2026-09-23          |
| [2.0.0] | 2026-09-22          |
| [1.2.2] | 2026-09-03          |
| [1.2.1] | 2026-08-26          |
| [1.2.0] | 2026-07-02          |
| [1.1.5] | 2026-06-16          |
| [1.1.3] | 2026-06-04          |
| [1.1.2] | 2026-06-03          |
| [1.1.1] | 2026-06-03          |
| [1.1.0] | 2026-05-20          |
| [1.0.0] | 2025-09-23          |
| [0.0.3] | 2025-09-10          |
| [0.0.2] | 2025-09-07          |

[4.2.2]: https://pypi.org/project/graphatoms/4.2.2/
[4.2.1]: https://pypi.org/project/graphatoms/4.2.1/
[4.2.0]: https://pypi.org/project/graphatoms/4.2.0/
[4.1.0]: https://pypi.org/project/graphatoms/4.1.0/
[4.0.0]: https://pypi.org/project/graphatoms/4.0.0/
[3.1.1]: https://pypi.org/project/graphatoms/3.1.1/
[3.1.0]: https://pypi.org/project/graphatoms/3.1.0/
[3.0.0]: https://pypi.org/project/graphatoms/3.0.0/
[2.3.3]: https://pypi.org/project/graphatoms/2.3.3/
[2.3.2]: https://pypi.org/project/graphatoms/2.3.2/
[2.3.1]: https://pypi.org/project/graphatoms/2.3.1/
[2.3.0]: https://pypi.org/project/graphatoms/2.3.0/
[2.2.0]: https://pypi.org/project/graphatoms/2.2.0/
[2.1.1]: https://pypi.org/project/graphatoms/2.1.1/
[2.1.0]: https://pypi.org/project/graphatoms/2.1.0/
[2.0.0]: https://pypi.org/project/graphatoms/2.0.0/
[1.2.2]: https://pypi.org/project/graphatoms/1.2.2/
[1.2.1]: https://pypi.org/project/graphatoms/1.2.1/
[1.2.0]: https://pypi.org/project/graphatoms/1.2.0/
[1.1.5]: https://pypi.org/project/graphatoms/1.1.5/
[1.1.3]: https://pypi.org/project/graphatoms/1.1.3/
[1.1.2]: https://pypi.org/project/graphatoms/1.1.2/
[1.1.1]: https://pypi.org/project/graphatoms/1.1.1/
[1.1.0]: https://pypi.org/project/graphatoms/1.1.0/
[1.0.0]: https://pypi.org/project/graphatoms/1.0.0/
[0.0.3]: https://pypi.org/project/graphatoms/0.0.3/
[0.0.2]: https://pypi.org/project/graphatoms/0.0.2/
