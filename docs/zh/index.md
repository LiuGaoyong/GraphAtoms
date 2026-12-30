# GraphAtoms 中文文档

**面向原子体系的化学键图核心类库：冻结 Pydantic 模型、精确规范键、多后端子图同构、ITLEE 几何等价、局域吸附基元、增量 KMC 算子与可扩展持久化数据库。**

`graphatoms` 将周期表面、纳米团簇、局域反应区与气相分子表示为带色化学键图，并以不可变、`numpydantic` 强校验的 [Pydantic v2](https://docs.pydantic.dev/) 模型作为数据载体。核心包通过 PEP 562 实现毫秒级冷启动，可低内存扩展至 50,000+ 原子体系，并作为零强制内部依赖的独立底层库运行——当环境中同时安装可选依赖 [`ArrayFF`](https://liugaoyong.github.io/ArrayFF/)（`>=0.4.0`）时，自动优先复用其混合周期边界空间树与分布式并行引擎。

<div class="grid cards" markdown>

-   :material-molecule:{ .lg .middle } **强校验图模型与多格式互操作**

    ---

    不可变 `SysGraph`、`System`、`Cluster` 与 `Gas` 模型统一封装结构、成键拓扑、原子标签与理想气体热力学，支持与 ASE、pymatgen、RDKit、`igraph`、NPZ、PyArrow 及共享内存数组包无损互转。

    [:octicons-arrow-right-24: 数据模型与多格式互操作](user-guide/data-models.md)

-   :material-graph-outline:{ .lg .middle } **规范键与多后端子图同构**

    ---

    精确 BLISS、$O(E \log E)$ 稀疏 BLISS、可选 nauty 与快速 Weisfeiler–Lehman 哈希；内置 `igraph`（LAD/VF2）、`rustworkx`、`networkx` 与 `rdkit` 四大子图同构后端，支持紧凑 `int32` 匹配行、`algorithm="auto"` 与 `CatalogMatcher` 多模式批量匹配。

    [:octicons-arrow-right-24: 成键、规范键与子图同构](user-guide/graph-and-matching.md)

-   :material-crystal-ball:{ .lg .middle } **几何、ITLEE 与局域吸附基元**

    ---

    混合 PBC `MICKDTree` / `SpatialNeighborIndex`、低内存分块表层检测（`is_outer`）、Williams (2024) ITLEE 几何等价、PBC 局域 SASA、对称位点轨道与两级 `local_adsorption_key` 吸附基元。

    [:octicons-arrow-right-24: 吸附基元、位点与增量 KMC](user-guide/adsorption-and-kmc.md)

-   :material-database-cog:{ .lg .middle } **可扩展持久化数据库与双轨并行**

    ---

    统一接口支持内存 `DictDB`、256 分片 `DirDB`、HDF5（`AseH5DB` 与紧凑扁平数组 `PackedH5DB`）与 SQLite（`AseSqliteDB`）原生图读写；内置零外依本地并行层，安装 `arrayff>=0.4.0` 后自动解锁多节点分布式后端。

    [:octicons-arrow-right-24: 持久化数据库与并行计算](user-guide/databases-and-parallel.md)

</div>

## 快速安装

```bash
pip install graphatoms                        # 独立核心安装（零强制 arrayff 依赖）
pip install "graphatoms[arrayff]"             # 可选 ArrayFF >=0.4.0 优先近邻与分布式并行
pip install "graphatoms[hdf5,hydra,rustworkx]" # HDF5 数据库、pymatgen 近邻策略与 Rust VF2
pip install "graphatoms[all]"                 # 全部科学计算可选扩展
```

## 催化计算生态定位

`GraphAtoms` 与 [`ArrayFF`](https://liugaoyong.github.io/ArrayFF/) 并列作为零强制内部依赖的底层基础库，共同向上支撑完整的多相催化自动化计算工具链。当环境中安装了 `arrayff>=0.4.0` 时，`GraphAtoms` 会自动优先委托 `arrayff.neighbors` 与 `arrayff.parallel`，缺失时则无缝回退至内置实现：

```mermaid
flowchart LR
    A["ArrayFF（势函数 · 蒙特卡洛 · 并行引擎）"] -. "可选优先近邻 / 分布式并行" .-> G["GraphAtoms（化学键图 · 结构持久化）"]
    A --> AD["Adsorption（吸附构型枚举 · 批量弛豫）"]
    G --> AD
    A --> R["RxNetGen（反应网络自动探索 · OTF-KMC）"]
    G --> R
    AD --> R
```
