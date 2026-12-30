# 成键、规范键与子图同构

`graphatoms` 将三维原子坐标转化为规范着色化学键图，并在四个可互换图引擎上提供严格一致的高性能子图同构匹配。

## 成键感知（`bond_list`）

`graphatoms.geometry.bond_list` 支持两种成键策略：

1. **`method="raw"`（默认，高速 C KD-tree）**：
    当原子对 $(i, j)$ 满足

    $$
    10^{-3}\,\text{Å} < d_{ij}^{\text{MIC}} < (r_i^{\text{cov}} + r_j^{\text{cov}}) \times \text{multiply\_factor} + \text{plus\_factor}
    $$

    时判定成键（默认 `multiply_factor=1.0`、`plus_factor=0.3` Å），支持按元素对自定义截断 `pair_overrides={(Z_a, Z_b): cutoff}` 及多线程 C 检索 `workers=`。在 `SysGraph.from_ase(..., parse_bond_distance=True)` 下，单次近邻扫描即可同时返回成键对与最短 MIC 键长；遇降秩周期晶胞自动回退至 `ase.neighborlist.primitive_neighbor_list`。
2. **`method="pymatgen"`（需 `graphatoms[hydra]`）**：
    通过 Hydra `_target_` 配置动态实例化任意 `pymatgen.analysis.local_env.NearNeighbors` 策略（如 `CrystalNN`、`VoronoiNN`、`JmolNN`、`MinimumDistanceNN`、`EconNN` 等）。

## 节点着色与 CSR 局域遍历

节点默认按**原子序数与配位数联合着色**：

$$
c_i = 256 \, Z_i + \mathrm{CN}_i
$$

因此低配位表面 Pt 原子不会与满配位体相 Pt 原子混淆（仅按元素匹配可传入 `only_number_color=True`）。

`BondGraph` 内部缓存紧凑 `int32` 对称 CSR 邻接表（`get_neighbor_csr()`），支持基于 `k_hop_neighbors` 的 $O(\text{local})$ 多跳邻域查询 `get_neighbors(i, hop=k, exclude_i=...)` 以及零 `igraph` 构造的直接 CSR 无弦环枚举（`get_chordless_cycles`，$C_3$–$C_6$）。

## 规范键与图哈希

`SysGraph.get_canonical_key(method, distance_digits=None)` 提供四类摘要算法：

| 方法 | 同构精确性 | 复杂度特征 | 说明 |
| --- | --- | --- | --- |
| `"bliss"`（默认） | 严格图同构 | 中小体系极快 | `igraph` BLISS 规范标记；所有数据库的默认主键 |
| `"bliss_sparse"` | 严格图同构 | $O(E \log E)$ | 对排序后的规范边表哈希，避免 $O(N^2)$ 上三角位图；与 `"bliss"` 摘要域独立 |
| `"nauty"` | 严格图同构 | nauty/Traces 精确解 | 需安装 `pip install "graphatoms[nauty]"` |
| `"weisfeiler_lehman"` | 快速不变量哈希 | $O(E)$ | 零 `igraph` 构建开销；带显式分隔符的哈希消除异核碰撞 |

- 传入 `distance_digits=2` 可将量化键长纳入规范键：默认 `distance_mode="star"` 附加置换不变的星形键长多重集签名（`get_distance_signature`），传入 `distance_mode="edge"` 则通过着色边中点细分执行严格边权图规范化（可区分具有相同顶点星形多重集的边长异构体）。
- `SysGraph.get_key_for_metadata(use_positions_uuid=False, method="auto", wl_threshold=2000)` 在原子数超过 `wl_threshold` 时自动从 `"bliss"` 切换至 `"wl"`，兼顾超大体系 KMC 索引速度。

!!! warning "请勿在同一数据库内混用不同规范键方法"
    `"bliss"`、`"bliss_sparse"`、`"nauty"` 与 `"weisfeiler_lehman"` 属于相互独立的摘要域，同一数据库应保持统一 `key_method`。

## 子图同构匹配（`get_match_mode`）

`BondGraph.get_match_mode(pattern, ...)` / `subgraph_isomorphisms(...)` 用于在目标 `System` 中检索模式子图（例如反应活性位点 `Cluster`）的全部嵌入。

### 四大后端与自适应算法选择

| `backend` | 安装方式 | 算法 | 适用场景 |
| --- | --- | --- | --- |
| `igraph`（默认） | 内置 | `lad`、`vf2` 或 `auto` | `lad` 擅长表面板坯上的特征吸附模式；`vf2` 擅长高同色重数纳米团簇 |
| `rustworkx` | `graphatoms[rustworkx]` | VF2（Rust） | 大表面板坯低重数模式速度领先 |
| `rdkit` | 内置 | `GetSubstructMatches` | 释放 GIL，大尺寸纯金属纳米团簇最快 |
| `networkx` | `graphatoms[networkx]` | VF2（纯 Python） | 参考实现 |

四大后端保证返回**完全相同的匹配行与顺序**。`induced=True`（默认）要求诱导子图（匹配原子间不得存在额外键），`induced=False` 返回单态射。

对 `igraph` 后端传入 `algorithm="auto"` 时，`select_subgraph_algorithm(...)` 自动根据颜色重数与锚点约束在 `"lad"` 与 `"vf2"` 间择优；匹配前可用 `MatchSignature.from_graph(g)` 进行 $O(1)$ 颜色多重集/度数预过滤（`sig_target.can_match(sig_pattern)`）。

### 紧凑输出布局与局域诱导子图剪枝

- **默认紧凑行（`return_match_target=False`）**：`int32` 形状 `(N_match, N_pattern)`，直接存放目标原子下标，内存较旧版稠密矩阵缩小 **640×–6,000×**。
- **稀疏 CSR（`return_match_target="sparse"`）**：无 `-1` 填充的 `(N_match, N_system)` CSR 矩阵（存 1-based 模式索引，`match_rows_to_sparse`）。
- **物理位点去重与计数**：`unique_sites=True`（`deduplicate_match_sites`）、`count_match_sites(rows, active_cols=...)` 与 `only_count=True`（统计互异无序目标原子集合数）。
- **大体系局域匹配**：通过 `target_subset=...`、`candidate_targets=...`、`changed_atoms=..., nbr_hops=...` 或 `must_intersect=...` 将匹配限定在局域诱导子图内，并自动执行精确颜色/度数/最稀有色 BFS 预剪枝。
- **多模式批量匹配（`CatalogMatcher`）**：一次性预索引模式字典或序列，再通过 `CatalogMatcher(patterns).match_target(system, ...)` 共享目标 `igraph` 构建、`MatchSignature` 预过滤、LAD/VF2 自适应选择与 `must_intersect` 局域作用域。
