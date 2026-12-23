# 示例总览

本节全部代码示例均可直接运行，并在独立内置模式（`GRAPHATOMS_USE_ARRAYFF=0`）与安装可选 `arrayff>=0.4.0` 的优先委托模式下均通过验证。

- **[体系、团簇与气相热力学](systems-and-clusters.md)** — 构建周期表面与团簇、表面原子检测（`is_outer`）、位点核心对称轨道归约（`get_site_cores`）、`Cluster.batch_from_select`、增量 `update_local_geometry` / `split_desorbed_gas` 以及 `Gas` 理想气体热力学计算。
- **[子图匹配与吸附基元](matching-and-motifs.md)** — 多后端子图同构（`igraph`/`rustworkx`/`rdkit`）、局域 `must_intersect` 匹配与 ITLEE 几何验证、`SubstrateReference` + `local_adsorption_key`（BLISS、WL 与氢键）、`rigid_substrate_bliss_key`、PBC 局域 `adsorption_contact_area` 及 `spglib` 晶体对称性。
- **[数据库、并行与 Array API](databases-and-parallel.md)** — `DirDB`、`AseH5DB` 与 `AseSqliteDB` 事务与 `session()` 持久化、批量并行（`local_adsorption_keys`、`parallel_map`）、IPC 数组包往返、可选 `arrayff` 切换以及 Array API 工具（`graphatoms.utils.subgraph`、`graphatoms.geometry.mic`）。
