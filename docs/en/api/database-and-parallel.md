# Databases & Parallel (`database` / `parallel`)

## Unified Database Backends

::: graphatoms.system.database
    options:
      members:
        - get_db

::: graphatoms.system.database.abc
    options:
      members:
        - DatabaseABC

::: graphatoms.system.database.memory
    options:
      members:
        - DictDB

::: graphatoms.system.database.folder
    options:
      members:
        - DirDB

::: graphatoms.system.database.hdf5
    options:
      members:
        - AseH5DB

::: graphatoms.system.database.packed_h5
    options:
      members:
        - PackedH5DB

::: graphatoms.system.database.sqlite
    options:
      members:
        - AseSqliteDB

::: graphatoms.system.database.migrate
    options:
      members:
        - migrate_keys

## Dual-Backend Parallel Execution

::: graphatoms.parallel
    options:
      members:
        - local_adsorption_keys
        - parallel_map
        - from_ase_many
        - canonical_keys
        - match_many
        - match_targets
        - select_clusters_many

## Optional `ArrayFF` Backend Inspection

::: graphatoms.utils._arrayff
    options:
      members:
        - ENV_VAR
        - has_arrayff_neighbors
        - has_arrayff_parallel
        - active_neighbors_backend
        - active_parallel_backend
