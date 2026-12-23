# API 总览

`graphatoms` 采用 PEP 562 延迟导出，所有公开 Python 接口按功能划分为四个参考章节：

- **[核心体系与匹配（`graphatoms.system`）](system.md)** — `Box`、`Matter`、`Energetics`、`Structure`、`BondGraph`、`AtomTag`、`SysGraph`、`System`、`Cluster`、`Gas`、局域吸附规范键（`SubstrateReference`、`local_adsorption_key`、`LocalAdsorptionMotif`、`rigid_substrate_bliss_key`、`marked_core_key`）、子图同构（`subgraph_isomorphisms`、`SubgraphMatcher`、`MatchSignature`、`select_subgraph_algorithm`）与 `match_itlee`。
- **[几何与等价判定（`graphatoms.geometry`）](geometry.md)** — `bond_list`、`check_atoms_is_inner`、`check_atom_is_inner`、混合 PBC `MICKDTree` / `SpatialNeighborIndex` / `k_hop_neighbors`、Array API `mic`、ITLEE（`itlee_equiv`、`itlee_check_rows`、`ITLEEReference`）、`ase_equivalent`、`pymatgen_equivalent`、PBC 局域 SASA（`local_sasa`、`adsorption_contact_area`）、`spglib` 对称性、旋转/Kabsch 与 Fibonacci 球面采样。
- **[数据库与并行（`database` / `parallel`）](database-and-parallel.md)** — `get_db`、`DatabaseABC`、`DictDB`、`DirDB`、`AseH5DB`、`AseSqliteDB`、`migrate_keys`、`graphatoms.parallel` 批处理封装以及 `graphatoms.utils._arrayff` 可选后端状态探测函数。
- **[基础模型与工具（`base` / `arrayapi` / `utils`）](base-and-utils.md)** — `OurBaseModel`、`OurFrozenModel`、`NDArray`、`PydanticConvertFactoryMixin`、`PydanticIoFactoryMixin`、`get_pyarrow_schema`、`get_namespace`、`bytestool`、`hydra_parse`、`rdutils` 与 Array API `subgraph`。

!!! tip "PEP 562 极速冷启动"
    导入 `graphatoms` 或 `graphatoms.system.local_key` 不会急切加载 Pydantic、pymatgen、RDKit、`igraph`、`scipy` 及可选 `arrayff`。
