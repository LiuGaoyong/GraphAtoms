# 吸附基元、位点与增量 KMC 算子

高通量吸附构型筛选与动态动力学蒙特卡洛（OTF-KMC）会在同一催化剂基底上频繁评估成千上万次局域表面变化。`graphatoms` 为此提供了一整套 $O(\text{local})$ 算子，避免逐帧重建整套大体系化学键图。

## 两级局域吸附基元规范键（`local_key`）

`graphatoms.system.local_key` 专为轻量高频入口设计：导入 `local_adsorption_key` 仅加载 `numpy` 与 `ase.data.covalent_radii`（~55–60 ms、~29 MB RSS，导入阶段不加载 Pydantic、pymatgen、RDKit、`igraph`、`scipy` 或可选 `arrayff`）。

### `SubstrateReference` 基底预计算复用

对洁净催化剂表面或纳米团簇，仅需构建**一次** `SubstrateReference`，缓存其基底拓扑、Weisfeiler–Lehman 对称轨道秩以及懒加载 `MICKDTree`：

```python
from ase.build import fcc111

from graphatoms import SubstrateReference

clean_slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
ref = SubstrateReference.from_substrate(clean_slab)
```

随后对共享该基底的每一帧吸附构型，`local_adsorption_key(atoms, is_adsorbate=n_sub, reference=ref, ...)` 彻底跳过基底内部成键检测，仅构造二部局域基元图（吸附物 + 按洁净基底确定性 3 跳 WL 摘要着色的接触基底原子 + 可选氢键虚拟节点）：

- **方法可选**：`method="bliss"`（精确 BLISS 摘要，~0.56 ms/帧）、`method="wl"`（零 `igraph` 构造，~0.52 ms/帧）或 `method="nauty"`。
- **基底拓扑上下文（可选）**：`substrate_topology="none"`（默认）省略基底-基底边；`"binding"` 加入结合基底原子间的洁净静态基底边（区分共吸附物近邻间距）；`"shell"` 进一步纳入结合原子的 1 跳洁净基底壳层（在保持抗弛豫抖动的同时从拓扑上区分 fcc 与 hcp 穴位）。可通过 `substrate_bonds="reference" | "actual"` 切换洁净参考边或实时成键边，或显式开启 `topology_include_hbond_acceptors=True` 让仅靠氢键物理吸附的基元围绕氢键受体扩展衬底拓扑（默认 `False`，与 `v4.2.1` 逐字节兼容）。
- **氢键网络区分**：`include_hbonds=True` 为非共价 `H...X`（$X \in \{\mathrm{N}, \mathrm{O}, \mathrm{F}\}$）接触插入虚拟氢键节点，支持 `hbond_min_angle`（$D\text{–}H\cdots A$ 夹角过滤）及 `distinguish_inter_adsorbate_hbond=True`（区分吸附物内、吸附物间与界面氢键）。
- **衬底重构检测**：传入 `detect_reconstruction=True`（或直接调用 `detect_substrate_reconstruction(...)`）可获得 `SubstrateReconstructionReport` 并将重构后的衬底配位数/成键纳入基元规范键。
- **结构化明细返回**：传入 `return_details=True` 返回 `LocalAdsorptionMotif` 数据类，包含 `key`、`binding_ads`、`binding_sub`、`hbond_pairs`、`n_ads_components` 与 `is_desorbed` 字段。
- **全系统逐字节等价快路径**：`rigid_substrate_bliss_key(atoms, reference=ref, distance_digits=1)` 输出与完整 `System.from_ase(...)` + `get_canonical_key` **逐字节一致**的键，提速约 **27×**（~1.2 ms/帧 vs ~33 ms/帧）。
- **标记核心轨道键**：`marked_core_key(...)` 用于对基底上任意位点核心子集生成对称轨道规范键。

## 表面位点核心枚举与对称轨道简并度

`System` 支持直接基于 CSR 邻接表枚举顶位、桥位、三配位/四配位穴位等无弦环位点核心，并自动执行图对称性归约：

- **`System.get_site_cores(max_ncore=3, surface_only=True, reduce_method="bliss" | "wl", return_orbits=True)`** 与 **`get_site_core_idx(...)`** 返回紧凑 `int32` 索引，绝不分配稠密 `(S, N)` 布尔矩阵，并自动过滤跨周期不可缩环、共线伪环与薄板穿透环。
- `reduce_method="bliss"`（默认）仅通过一次 `automorphism_group()` 调用即可获得严格同构等价类与 `(unique_cores, orbit_counts, orbit_groups)` 简并度（精确区分 fcc/hcp 与合金位点），直接用于 KMC 事件速率多重度计算。
- `reduce_method="wl"` 结合排序后原子 WL 哈希与共享近邻重数，提供免自同构群计算的快速归约模式。
- 传入 `exclude_adsorbate_atoms=True` 可在共吸附位点枚举时屏蔽已有吸附物原子同时保留其破缺对称性着色；传入 `respect_tags=True` 可将逐原子标签纳入 BLISS / WL 位点归约。

## $O(\text{local})$ 增量 KMC 算子

在 10,000 原子表面板坯上从零调用 `System.from_ase(...)` 需约 1.05 s；而基元反应通常仅扰动数十个原子，`SysGraph` 的增量算子可在 **~13 ms** 内完成**逐位等价**更新（**提速 ~80×**）：

| 算子 | 功能说明 |
| --- | --- |
| `SysGraph.update_local_geometry(new_positions, changed_indices, ...)` | 仅重算 `changed_indices` 邻域内的成键、`coordination`、`distance` 与 `is_outer` |
| `SysGraph.add_adsorbate(adsorbate, ...)` | 追加吸附物并仅感知吸附物内部及跨界面化学键 |
| `SysGraph.remove_atoms(indices)` | 删除指定原子与关联键并局部更新配位数 |
| `SysGraph.split_fragments()` | 将体系拆分为连通分子/表面组分 |
| `SysGraph.split_desorbed_gas()` | 自动从表面体系中分离已脱附的气相分子 |
| `Cluster.batch_from_select(system, cores, ...)` | 在几十个核心间共享同一棵 `MICKDTree` 与 CSR 邻接表（10,000 原子下约 `0.67 ms/核心`） |

## 气相锚点候选与已迁移吸附接口说明

- **`Gas.get_anchor_candidates(mode="auto" | "com")`** 自动识别单原子、线性、平面、非平面及双齿分子的合理吸附锚点原子。
- **迁移提示**：`graphatoms.geometry.{find_sites_pymatgen, find_sites_acat, compute_site_frame, generate_adsorption_poses}` 已标记为弃用兼容层；新吸附构型筛选代码请直接从 `adsorption.geometry` 导入。
