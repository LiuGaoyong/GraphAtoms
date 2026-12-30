# 持久化数据库与双轨并行计算

`graphatoms` 在五种存储后端上提供统一规范键去重的持久化接口，同时内置零外部依赖的本地并行层，并在安装 `arrayff>=0.4.0` 后自动升级至 `arrayff.parallel` 分布式引擎。

## 统一数据库接口（`graphatoms.system.database`）

通过统一工厂函数 `get_db(format=..., path=..., append=True, key_method="bliss", read_only=False)` 打开或创建任意后端：

| `format` | 实现类 | 所需额外依赖 | 适用场景 | 核心特性 |
| --- | --- | --- | --- | --- |
| `"dict"`（默认） | `DictDB` | 内置 | 内存缓存与单元测试 | 直接存储 `SysGraph` 对象，零序列化开销 |
| `"folder"` / `"dir"` | `DirDB` | 内置 | 超算并行文件系统与并发读写 | 默认 256 桶前缀分片（`shard_depth=1`）、兼容读取旧扁平目录、可选压缩 `.npz`（`compress=True`）与 SQLite 清单索引（`use_index=True`）、内存 $O(1)$ 键索引、多线程批量 I/O |
| `"hdf5"` / `"h5"` | `AseH5DB` | `graphatoms[hdf5]` | 紧凑单文件归档 | 临时子组原子覆盖、每线程 `with db.session():` 句柄、`read_only=True` 只读模式、内存键缓存 |
| `"packed_h5"` / `"packed_hdf5"` | `PackedH5DB` | `graphatoms[hdf5]` | 百万级构型紧凑归档与向量化检索 | 紧凑扁平数组 HDF5 数据集（默认 `"lzf"` 压缩，显式传 `compression=None` 可禁用）、向量化 `query()`、`read_only=True`、`compact()`、事务级 resize 回滚与多写者缓存自动刷新（`single_writer=False`） |
| `"sqlite"` | `AseSqliteDB` | 内置 | 事务型关系存储 | 单事务原子覆盖回滚、每线程 `with db.session():` 持久连接、`read_only=True` 只读目录安全、无损保存 `AtomTag`/`coordination`/`distance`/`sticking` 及 `NaN` 能量 |

### 统一契约（`DatabaseABC`）

所有后端统一采用 `"<formula>-<BLISS key>"`（或针对超大体系的 `key_method="bliss_sparse"`）作为唯一主键：

- `db.add(sys)` / `db.add_many(systems, workers=...)`：可选并行计算规范键、校验同键构型坐标一致性（`check_positions=True`）并单事务批量入库。
- `db.put(key, sys)` / `db.put_many(items)`：按预计算键直接写入（适合数据库合并或工作进程已算好键的流水线）。
- `db.get_graph(key, cls=System)` / `db.get_many_graphs(keys, workers=...)`：跳过 `ase.Atoms` 中转直接反序列化为强类型 `SysGraph` 子类。
- `db[key]`：返回完整保留 `AtomTag` 数组的 `ase.Atoms`。
- `append=False` 遇到非空已有库时抛出 `FileExistsError`，防止误清空数据。
- **3.x 旧库迁移**：`migrate_keys(src, dst, format=..., parse_bonds=...)` 在只读源库的前提下将旧版 3 轮 WL 主键一次性迁移至 4.x 精确 BLISS 主键。

## 双轨自动路由并行层（`graphatoms.parallel`）

`graphatoms` 的并发设计坚持两条核心原则：

1. **默认安全可组合（`workers=1`）**：所有单对象算子默认 `workers=1`，确保嵌套在外层 `joblib`、`ray`、`dask-mpi` 或 `mpi` 分布式作业中时绝不发生线程/进程超配风暴。
2. **本地独立自包含，安装 `arrayff>=0.4.0` 自动解锁分布式**：
   - **内置本地引擎（`parallel/_builtin.py`，零 `arrayff` 依赖）**：支持 `"serial"`、`"thread"`、`"multiprocessing"`（`"process"` / `"mp"`，`spawn` + BLAS 线程限流 + 每工作进程单次 `shared_state`/`state_factory` 广播）与 `"joblib"`。
   - **优先委托 `arrayff.parallel`**：只要环境已安装 `arrayff>=0.4.0` 且未设置 `GRAPHATOMS_USE_ARRAYFF=0`，全仓并发入口（`check_atoms_is_inner`、`itlee_check_rows`、`Cluster.batch_from_select`、`DatabaseABC.add_many`、`DirDB` 与 `graphatoms.parallel.*`）自动路由至 `arrayff.parallel`，同步解锁 `"ray"`、`"dask"`、`"dask-mpi"` 与 `"mpi"` 多节点后端。

### 不同算子的后端选型建议

| 算子类型 | GIL 行为 | 推荐后端 | 调用入口 |
| --- | --- | --- | --- |
| `check_atoms_is_inner`、`bond_list`、`itlee_check_rows`、`Cluster.batch_from_select` | 释放 GIL（BLAS / `cKDTree`） | `"thread"`（`worker_threads=1`） | `workers=N` 参数 |
| `DirDB.get_many_graphs`、`DirDB._save_many`、`DirDB.allthing` | 磁盘 I/O 密集 | `"thread"`（`worker_threads=None`） | `workers=N` 参数 |
| `local_adsorption_keys`、`DatabaseABC.add_many`、`canonical_keys`、`match_many`（`igraph`） | 持有 GIL（`igraph` / BLISS） | `"process"` 或 `"joblib"`（每进程仅广播一次 `SubstrateReference`） | `workers=N, backend=...` |
| `match_many(..., backend="rdkit")` | 释放 GIL（C++ RDKit） | `"thread"`（可通过 `exec_backend=...` 独立指定） | `workers=N, backend="rdkit", exec_backend=...` |
| 多节点 Slurm 超算批量计算 | 跨节点 | `"ray"` / `"dask"` / `"dask-mpi"` / `"mpi"`（需安装 `graphatoms[arrayff]`） | `local_adsorption_keys(..., backend=...)`、`match_many(..., exec_backend=...)` 或外层 `arrayff.parallel` |

!!! tip "无 `arrayff` 环境调用分布式后端"
    未安装 `arrayff` 时若显式指定 `backend="ray"` / `"dask"` / `"dask-mpi"` / `"mpi"`，会立即抛出带明确安装提示 `pip install "graphatoms[arrayff]"` 的 `ImportError`。
