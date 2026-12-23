# 几何、MIC 与 ITLEE 等价

`graphatoms.geometry` 汇集了多相催化模拟所需的周期空间索引、表层原子检测、几何容差等价判定、晶体对称性与局域溶剂可及表面积（SASA）等核心几何原语。

## 混合 PBC 最小镜像与 `MICKDTree`（双轨自动路由）

面对混合周期边界条件（例如 `pbc=[True, True, False]` 且非周期晶轴倾斜的表面板坯），标准 `ase.neighborlist` 容易退化为持有 GIL 的纯 Python 循环或产生分数坐标投影串扰。

`graphatoms.geometry.neighbors` 提供统一的鬼像 `KDTree` 与带缓存的 Minkowski 约化 MIC 引擎：

- **`MICKDTree` / `PeriodicImageTree`**：在经正交补解耦（`_orthogonal_periodic_cell`）与 Minkowski 约化的工作晶胞内仅构造边界薄壳鬼像原子，同时支持 `query_points(...)`（最近 MIC 对）与 `query_all_images(..., vector_convention=...)`（截断半径内全部周期镜像），并内置 `_cell_matches_work` 守卫防止 `wrapped=True` 坐标失配。
- **`SpatialNeighborIndex`**：将可复用的 `MICKDTree` 与对称 CSR 键邻接表合二为一（提供 `query_ball`、`has_steric_clash`、`k_hop_neighbors`），可通过 `sys.get_spatial_index(max_cutoff=6.0)` 一键构建。
- **独立几何函数**：`displacements_mic`、`mic_pairs_within`、`mic_self_pairs_within`、`aabb_mic_candidates`、`complete_cell`、`lattice_shifts` 与 `k_hop_neighbors`。

!!! tip "可选 `arrayff>=0.4.0` 自动优先加速"
    当环境中安装了 `arrayff>=0.4.0` 时，`graphatoms.geometry.neighbors` 会自动将 MIC 原语与 `MICKDTree` 类优先委托给 `arrayff.neighbors`（在 `Adsorption`/`RxNetGen` 中保持严格一致的类身份）。当 `arrayff` 未安装、版本低于 `0.4.0` 或设置了 `GRAPHATOMS_USE_ARRAYFF=0` 时，自动回退至内置实现 `_neighbors_builtin.py`，结果逐位一致且保持 `scipy`/`ase` 函数级懒加载。

## 表面原子检测（`is_outer` / `check_atoms_is_inner`）

在每个原子的共价球面上均匀采样 1,000 个反演对称的对跖 Fibonacci 球面点（`antipodal_fibonacci_lattice`），判定其是否被相邻原子（含紧凑原胞的周期自身镜像）的共价球完全遮蔽以区分体相与表层原子：

- `check_atoms_is_inner(...)` 采用分块 BLAS 矩阵点积流式求值（`atom_block=256`、`dot_step=64`），中等体系峰值内存 `< 2 MB`，50,000 原子大板坯峰值仅 **20.4 MB**。
- 支持传入 `target_indices=...` 仅重算局部受影响原子（赋能 `SysGraph.update_local_geometry`），并通过 `workers=` 启用 BLAS 限流多线程并发。
- 单原子参考函数 `check_atom_is_inner(...)` 在安装 `arrayff` 时优先调用 `arrayff.neighbors.distance_pairs`，缺失时自动走内置 `MICKDTree.query_all_images(...)` 全周期镜像查询，与向量化版本保持逐位一致。

## ITLEE 几何容差等价（Williams, 2024）

仅靠化学键图同构无法区分构象异构或细微表面重构。`graphatoms.geometry.itlee` 实现了 **ITLEE**（*Invariant and Tolerant Local Environment Equivalence*）：

- **`itlee_equiv(ref, cur, delta, ...)`**：在刚体旋转、平移与原子置换下比较两套等大小着色点云，结合排序内距指纹预筛、迭代式锚点回溯（突破 1,000 原子递归栈深度限制）与 Kabsch / 正交 Procrustes 对齐。
- **`itlee_check_rows(ref, cur_batch, delta, workers=...)`**：按有界内存分块对子图同构候选行执行批量 SVD 几何验证。
- **容差上界估算**：提供 `max_safe_delta(...)` 与 `delta_from_energy_error(...)` 评估无歧义的 $L_2$ 容差阈值。
- **周期 `Cluster` 自动解缠绕**：`Cluster.is_equivalent(..., method="itlee")` 与 `get_match_mode(..., use_itlee=True)` 会自动将跨越周期边界的局域团簇做 MIC 解缠绕再比对；完整周期 `System` 仍应使用 `method="graph"`、`ase_equivalent` 或 `pymatgen_equivalent`。

## 对称性、结构比对与 PBC 局域 SASA

- **晶体对称性（`graphatoms.geometry.symmetry`）**：基于 `spglib>=2` 提供 `get_symmetry_dataset` 与 `get_equivalent_atoms`。
- **外部结构比对（`graphatoms.geometry.compare`）**：封装 `ase_equivalent`（`SymmetryEquivalenceCheck`）与 `pymatgen_equivalent`（周期晶体用 `StructureMatcher`，分子/团簇用 `HungarianOrderMatcher`）。
- **周期局域 SASA（`graphatoms.geometry.sasa`）**：`local_sasa` 与 `adsorption_contact_area` 采用真实元素范德华半径并在自动计算的物理遮蔽多周期镜像壳层上经由 C++ RDKit `RWMol` 计算 Shrake–Rupley 溶剂可及表面积，跨 $3\times 3$ 与 $5\times 5$ 超胞满足超胞不变性（误差 $< 10^{-4}\,\text{Å}^2$）。

## Array API 多数组后端兼容

`graphatoms.arrayapi.get_namespace`（默认返回标准兼容的 `array_api_compat.numpy` 命名空间，确保 `xp.finfo(arr)`、`xp.clip`、`xp.count_nonzero` 与 `xp.unique_values` 符合 Array API 规范；传入 `use_compat=False` 可获取原生 `numpy`，并自动尊重覆盖 `__array_namespace__` 的 `np.ndarray` 子类）、`graphatoms.geometry.mic`（`find_mic`、`wrap_positions`、`translate_pretty`）及 `graphatoms.utils.subgraph`（`subgraph`、`map_index`、`index_to_mask`、`maybe_num_nodes`）均严格基于 Python Array API 标准算子编写，同一份代码可直接在 NumPy、PyTorch（支持自动微分）、JAX（支持 `jax.grad`）与 CuPy 数组上运行。
