# Changelog

## Unreleased (4.0)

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
