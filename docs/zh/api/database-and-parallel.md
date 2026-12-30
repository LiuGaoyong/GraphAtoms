# 数据库与并行（`database` / `parallel`）

## 统一持久化数据库后端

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

## 双轨自动路由并行接口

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

## 可选 `ArrayFF` 后端状态探测

::: graphatoms.utils._arrayff
    options:
      members:
        - ENV_VAR
        - has_arrayff_neighbors
        - has_arrayff_parallel
        - active_neighbors_backend
        - active_parallel_backend
