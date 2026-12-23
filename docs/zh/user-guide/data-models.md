# 数据模型与多格式互操作

`graphatoms` 中的每一种原子结构载体均是不可变、经 `numpydantic` 严格校验的 [Pydantic v2](https://docs.pydantic.dev/) 模型。验证阶段自动拷贝并锁定数组为只读，杜绝在缓存键、并发工作进程与数据库之间发生隐式原地篡改。

## Mixin 组合与类继承体系

`SysGraph` 组合了四个正交 Mixin，并向下派生出面向多相催化模拟的三类核心模型：

```mermaid
classDiagram
    class OurBaseModel {
        +model_copy()
        +is_close()
        +get_pyarrow_schema()
        +to_dict() / from_dict()
        +write() / read()
    }
    class OurFrozenModel {
        +hash
    }
    class Box {
        +cell
        +pbc
        +is_periodic
        +ase_cell
        +pmg_lattice
    }
    class Matter {
        +numbers
        +natoms
        +formula
        +symbols
    }
    class Energetics {
        +energy
        +fmax
        +frequencies
        +check_minima()
        +check_ts()
    }
    class Structure {
        +positions
        +from_ase() / to_ase()
        +from_pymatgen() / to_pymatgen()
        +update_geometry()
        +update_energetics()
    }
    class BondGraph {
        +pair
        +shift
        +order
        +coordination
        +node_colors
        +get_match_mode()
        +get_neighbors()
    }
    class AtomTag {
        +is_adsorbate
        +is_outer
        +is_core
        +is_fix
    }
    class GasMixin {
        +sticking
        +is_gas
    }
    class SysGraph {
        +get_canonical_key()
        +is_equivalent()
        +update_local_geometry()
        +to_array_bundle()
    }
    class System {
        +get_site_core()
        +get_site_cores()
    }
    class Cluster {
        +from_select()
        +batch_from_select()
    }
    class Gas {
        +from_name()
        +get_anchor_candidates()
        +get_free_energy()
    }

    OurBaseModel <|-- OurFrozenModel
    OurFrozenModel <|-- Box
    OurFrozenModel <|-- Matter
    OurFrozenModel <|-- Energetics
    Box <|-- Structure
    Matter <|-- Structure
    Energetics <|-- Structure
    Structure <|-- BondGraph
    BondGraph <|-- SysGraph
    AtomTag <|-- SysGraph
    GasMixin <|-- SysGraph
    SysGraph <|-- System
    SysGraph <|-- Cluster
    SysGraph <|-- Gas
```

### 核心 Mixin 说明

| Mixin | 核心字段与派生属性 | 职责定位 |
| --- | --- | --- |
| `Box` | `cell`、`pbc`、`is_periodic`、`ase_cell`、`ase_pbc`、`pmg_lattice`、`cellpar`、`is_orthorhombic` | 逐轴周期边界条件（完整支持第三晶胞向量为零的 2D 体系） |
| `Matter` | `numbers`、`Z`、`natoms`、`formula`、`symbols`、`is_nonmetal` | 化学计量比与元素组成 |
| `Energetics` | `energy`、`fmax`、`frequencies`、`check_minima()`、`check_ts()`、谐振子 `H`/`S`/`G` | 电子能量、收敛力判据、极小点/过渡态检验与振动热力学 |
| `Structure` | `positions`、`R`、`area`、`from_ase()`、`to_ase()`、`from_pymatgen()`、`to_pymatgen()` | 笛卡尔坐标及 ASE/pymatgen 无损转换 |
| `BondGraph` | `pair`、`shift`、`order`、`coordination`、`P`、`CN`、`node_colors`、`get_igraph()`、`get_match_mode()` | 无向简单着色化学键图与 CSR 邻接表 |
| `AtomTag` | `is_adsorbate`、`is_outer`、`is_core`、`is_fix`、`idx_*`、`ncore`、`nmoved`、`nfix` | 表面层、活性位点核心、吸附物与固定原子的布尔掩码 |
| `GasMixin` | `sticking`、`is_gas` | 气相物种黏附系数与气相标志 |

### 三大具体子类

- **`System`**：完整扩展周期板坯、体相晶体或纳米颗粒；提供带 WL/BLISS 对称轨道归约的表面位点枚举（`get_site_core`、`get_site_cores`、`get_site_core_idx`）。
- **`Cluster`**：通过 `Cluster.from_select(...)` 或 `Cluster.batch_from_select(...)` 围绕指定核心切分出的可动区 + 固定环境区子结构（支持按图跳数或 MIC 距离选取，可选 `unwrap_to_core=True` 解缠绕与 `as_isolated_cluster=True`）。
- **`Gas`**：孤立或周期盒内（自动 MIC 解包）气相分子模型，内置点群转动对称数识别、开壳基态默认自旋、理想气体 `get_enthalpy()`/`get_entropy()`/`get_free_energy()`（Truhlar 熵截断与 $G = H - T S$ 一致性）、`sticking >= 0.0`、`from_name()`/`new_from_smiles()` 构建以及 `get_anchor_candidates()` 吸附锚点识别。

## 不可变性、相等性契约与拷贝约定

所有 `SysGraph` 子类均为冻结模型：

- 严禁就地修改数组或通过 `object.__setattr__` 绕过校验；所有状态演化均经由 `model_copy(update={...})`、`update_geometry(...)`、`update_local_geometry(...)` 或 `update_energetics(...)` 产生新实例。
- **精确 `==` 与对称 `is_close()`**：`OurBaseModel.__eq__` 执行严格、对称且可传递的值比较（内部自动将 `-0.0` 归一化为 `+0.0`，确保冻结模型严格满足 `a == b => hash(a) == hash(b)`）。浮点近似比较请使用 `a.is_close(b, rtol=1e-5, atol=1e-8)`。
- `update_geometry(...)` 默认丢弃失效的 `energy`/`fmax`/`frequencies`（`exclude_energetics=True`），并自动清空 `__IGRAPH`、`__NEIGHBOR_CSR`、`area` 与缓存的规范键。
- 支持通过多继承自定义 Mixin 扩展 `System` 并完整保持 Pydantic 模型契约。

## 多格式序列化与 IPC 数组包

| 目标格式 | 核心接口 | 说明 |
| --- | --- | --- |
| **ASE `Atoms`** | `from_ase()` / `to_ase()` | 无损保留逐轴 `pbc`、`AtomTag` 掩码、`coordination`、`distance`、`sticking` 与 `FixAtoms` |
| **pymatgen** | `from_pymatgen()` / `to_pymatgen()` | 按周期性自动映射为 `Structure` 或 `Molecule` |
| **RDKit** | `graphatoms.utils.rdutils`（`get_rdmol`、`rdmol2ase`、`smiles2rdmol`、`rdmol2smiles`） | 直接调用 C++ `RWMol` + `Conformer` 构建（无 XYZ 字符串序列化开销），支持 `conformer_id` |
| **`igraph`** | `to_igraph()` / `from_igraph()` | 完整保留坐标、原子序数、`is_fix`、`is_core` 与 `is_adsorbate` |
| **Dict / JSON / YAML / TOML / NPZ** | `to_dict`、`to_str`、`to_bytes`、`write`、`read` | 出于安全考量，`.pkl`/`.pickle` 需显式传入 `allow_pickle=True` |
| **PyArrow** | `OurBaseModel.get_pyarrow_schema()` | 自动生成强类型列式 Schema |
| **共享内存 / IPC 传输** | `to_array_bundle()` / `from_array_bundle()` | 将连续 NumPy 数组与轻量元数据字典解耦，供零拷贝 POSIX 共享内存或跨进程工作池传输 |

!!! tip "轻量化热序列化（Pickle）"
    `OurBaseModel.__getstate__` 仅丢弃非字段的派生缓存并保留 Pydantic v2 slots，`SubstrateReference.__getstate__` 亦自动剔除派生 KD-tree 缓存——1,000 原子 `System` 的热 Pickle 体积由 ~295 KB 压降至 ~77 KB（~0.08 ms）。
