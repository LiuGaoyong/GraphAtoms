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

### Fixes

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
- CI runs Ruff, Pyright and pytest (Python 3.12 and 3.13); publishing
  depends on it. pytest no longer ignores `RuntimeWarning`.
- `AGENTS.md` documents the conventions for coding agents.
