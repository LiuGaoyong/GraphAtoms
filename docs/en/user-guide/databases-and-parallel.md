# Persistent Databases & Dual-Backend Parallelism

`graphatoms` provides a unified, key-deduplicated persistence layer across five
storage backends, alongside a composable parallel layer that runs standalone
locally and upgrades automatically to `arrayff.parallel` when `arrayff>=0.4.0`
is installed.

## Unified Database Interface (`graphatoms.system.database`)

Create or open any backend through `get_db(format=..., path=..., append=True, key_method="bliss", read_only=False)`:

| `format` | Class | Extra Needed | Best For | Key Features |
| --- | --- | --- | --- | --- |
| `"dict"` (default) | `DictDB` | Built-in | In-memory caches & unit tests | Stores `SysGraph` directly with zero serialization overhead |
| `"folder"` / `"dir"` | `DirDB` | Built-in | HPC filesystems & parallel I/O | 256-bucket prefix sharding (`shard_depth=1`), transparent legacy flat-dir reads, optional compressed `.npz` (`compress=True`) and SQLite manifest (`use_index=True`), $O(1)$ in-memory key index, threaded batch I/O |
| `"hdf5"` / `"h5"` | `AseH5DB` | `graphatoms[hdf5]` | Compact single-file archives | Staged atomic overwrites, per-thread `with db.session():` handle, `read_only=True` support, in-memory key cache |
| `"packed_h5"` / `"packed_hdf5"` | `PackedH5DB` | `graphatoms[hdf5]` | High-throughput large-archive storage | Packed flat-array HDF5 datasets (default `"lzf"` compression, `compression=None` to disable), vectorized `query()`, `read_only=True`, `compact()`, transactional resize rollback, and multi-writer cache refresh (`single_writer=False`) |
| `"sqlite"` | `AseSqliteDB` | Built-in | Transactional relational storage | Atomic single-transaction overwrite rollback, per-thread `with db.session():`, `read_only=True` (immutable WAL-safe), lossless `AtomTag`/`coordination`/`distance`/`sticking`/`NaN` energy persistence |

### Common Contract (`DatabaseABC`)

Every backend enforces identical keying (`"<formula>-<BLISS key>"`, or
`key_method="bliss_sparse"` for very large structures):

- `db.add(sys)` / `db.add_many(systems, workers=...)`: computes keys (optionally
  in parallel), validates position consistency for existing keys
  (`check_positions=True`), and writes new records in one batch.
- `db.put(key, sys)` / `db.put_many(items)`: writes records using precomputed
  keys (ideal for merging databases or worker-computed keys).
- `db.get_graph(key, cls=System)` / `db.get_many_graphs(keys, workers=...)`:
  reads `SysGraph` subclasses directly without an `ase.Atoms` round-trip.
- `db[key]`: returns an `ase.Atoms` view preserving all `AtomTag` arrays.
- `append=False` raises `FileExistsError` on an existing non-empty database
  instead of silently truncating it.
- **Migrating 3.x databases**: `migrate_keys(src, dst, format=..., parse_bonds=...)`
  converts legacy 3-round WL keys to exact 4.x BLISS keys without mutating the
  source file.

## Dual-Backend Parallel Execution (`graphatoms.parallel`)

`graphatoms` follows two design rules for concurrency:

1. **Composable by default (`workers=1`)**: Every single-object method defaults
   to `workers=1` so calling `graphatoms` inside an outer `joblib`, `ray`,
   `dask-mpi`, or `mpi` workflow never triggers nested oversubscription.
2. **Standalone locally, distributed with optional `arrayff>=0.4.0`**:
   - **Built-in local layer** (`parallel/_builtin.py`, zero `arrayff`
     dependency): supports `"serial"`, `"thread"`, `"multiprocessing"`
     (`"process"` / `"mp"`, using `spawn` + BLAS thread pinning +
     once-per-worker `shared_state`/`state_factory` broadcasting), and
     `"joblib"`.
   - **Preferred `arrayff.parallel` delegation**: whenever `arrayff>=0.4.0` is
     installed (and `GRAPHATOMS_USE_ARRAYFF != 0`), all internal parallel entry
     points (`check_atoms_is_inner`, `itlee_check_rows`,
     `Cluster.batch_from_select`, `DatabaseABC.add_many`, `DirDB`, and
     `graphatoms.parallel.*`) automatically delegate to `arrayff.parallel`,
     unlocking `"ray"`, `"dask"`, `"dask-mpi"`, and `"mpi"` backends as well.

### Choosing the Right Backend per Operator

| Workload | GIL Behaviour | Recommended Backend | Built-in API |
| --- | --- | --- | --- |
| `check_atoms_is_inner`, `bond_list`, `itlee_check_rows`, `Cluster.batch_from_select` | Releases GIL (BLAS / `cKDTree`) | `"thread"` (`worker_threads=1`) | `workers=N` parameter |
| `DirDB.get_many_graphs`, `DirDB._save_many`, `DirDB.allthing` | Disk I/O bound | `"thread"` (`worker_threads=None`) | `workers=N` parameter |
| `local_adsorption_keys`, `DatabaseABC.add_many`, `canonical_keys`, `match_many` (`igraph`) | Holds GIL (`igraph` / BLISS) | `"process"` or `"joblib"` (broadcasts `SubstrateReference` once per worker) | `workers=N, backend=...` |
| `match_many(..., backend="rdkit")` | Releases GIL (C++ RDKit) | `"thread"` (override via `exec_backend=...`) | `workers=N, backend="rdkit", exec_backend=...` |
| Multi-node Slurm HPC batches | Cross-node | `"ray"` / `"dask"` / `"dask-mpi"` / `"mpi"` (requires `graphatoms[arrayff]`) | `local_adsorption_keys(..., backend=...)`, `match_many(..., exec_backend=...)`, or outer `arrayff.parallel` |

!!! tip "Requesting distributed backends without `arrayff`"
    Passing `backend="ray"`, `"dask"`, `"dask-mpi"`, or `"mpi"` when `arrayff`
    is not installed raises a clear `ImportError` instructing you to install
    `pip install "graphatoms[arrayff]"`.
