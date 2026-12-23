# 性能与内存基准

以下基准均在 Apple Silicon（macOS arm64，Python 3.12.12，除特别标注外均为单线程 `workers=1`）上实测，可在仓库根目录复现：

```bash
uv run python benchmarks/bench_memory.py
uv run python benchmarks/bench_subiso.py
uv run python benchmarks/bench_parallel.py
```

## 冷启动导入延迟与常驻内存

借助 PEP 562 延迟导出与调用点懒加载，`import graphatoms` 与 `local_key` 均不会急切加载 `scipy`、`ase.geometry`、`pydantic`、`pymatgen`、`rdkit`、`igraph` 或可选 `arrayff`：

| 操作 | 热导入耗时 | 峰值 / 常驻内存 | 加载的重型依赖 |
| --- | --- | --- | --- |
| `import graphatoms` | **6.5 – 8.3 ms** | **~14.7 MB RSS** | 无 |
| `from graphatoms.system.local_key import local_adsorption_key`（默认 `auto`，已装 `arrayff`） | **59.4 ms** | **28.9 MB RSS** | 无（仅 `numpy` + `ase.data`） |
| `from graphatoms.system.local_key import local_adsorption_key`（`GRAPHATOMS_USE_ARRAYFF=0`） | **54.8 ms** | **29.0 MB RSS** | 无（仅 `numpy` + `ase.data`） |
| `check_atoms_is_inner` — Cu(111) 6×6×5（180 原子） | **16.0 ms** | **1.62 MB 峰值** | 较 v4.0.0（95.5 MB）下降 59× |
| `check_atoms_is_inner` — Cu 八面体（861 原子） | **72.2 ms** | **1.50 MB 峰值** | 较 v4.0.0（167.5 MB）下降 112× |

## 大规模体系内存与耗时扩展（1,000 – 50,000 原子）

Pt(111) 周期板坯（`benchmarks/bench_memory.py --scales 1k,10k,30k,50k`），展示 `tracemalloc` 峰值内存与操作系统进程 Peak RSS：

| 规模 ($N$) | `from_ase(is_outer)` | WL `.hash` | `get_distance_signature` | BLISS 键 | `__IGRAPH` 峰值 | `__NEIGHBOR_CSR` | `select_clusters_many`（50 核） | 进程 Peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 139.5 ms / 1.9 MB | 5.9 ms / 0.1 MB | 6.2 ms / 0.7 MB | 4.6 ms / 1.5 MB | 0.35 MB | 0.05 MB | 39.6 ms | 131.0 MB |
| 10,000 | 1.03 s / 4.1 MB | 112.5 ms / 1.3 MB | 42.2 ms / 6.3 MB | 128.7 ms / 6.1 MB | 0.63 MB | 0.48 MB | 100.8 ms | 177.5 MB |
| 30,000 | 3.38 s / 12.0 MB | 359.6 ms / 4.0 MB | 134.5 ms / 17.1 MB | 512.2 ms / 18.2 MB | 0.63 MB | 1.43 MB | 75.9 ms | 270.6 MB |
| 50,000 | 5.42 s / 20.4 MB | 526.6 ms / 6.7 MB | 217.2 ms / 28.9 MB | 997.1 ms / 30.9 MB | 0.63 MB | 2.42 MB | 83.8 ms | 324.4 MB |

在 50,000 原子尺度下相较 v4.0.0：`from_ase(is_outer)` 峰值内存下降 **27.7×**（`564.6 MB → 20.4 MB`），`__IGRAPH` 峰值下降 **70×**（`44.6 MB → 0.63 MB`），`__NEIGHBOR_CSR` 下降 **10×**（`24.2 MB → 2.42 MB`），整进程 OS Peak RSS 由 `850.8 MB` 降至 `324.4 MB`。

## 子图同构五后端耗时对比

最多 5 次运行中位数（`benchmarks/bench_subiso.py`），着色方案 $256\,Z + \mathrm{CN}$，单位毫秒（ms）：

| 体系 | $N$ | 模式 | $k$ | 诱导子图 | 匹配数 | `igraph-lad` | `igraph-vf2` | `rustworkx` | `networkx` | `rdkit` |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CO/Pt(111) 4×4×4 | 66 | CO + Pt 壳层 | 12 | 是 | 6 | 0.30 | 1.28 | 0.68 | 77.62 | 1.23 |
| CO/Pt(111) 4×4×4 | 66 | CO + Pt 壳层 | 12 | 否 | 6 | 0.26 | 1.00 | 0.20 | 48.97 | 0.64 |
| CO/Pt(111) 8×8×4 | 258 | CO + Pt 壳层 | 12 | 是 | 6 | 0.81 | 4.18 | 0.43 | 304.66 | 2.34 |
| CO/Pt(111) 8×8×4 | 258 | CO + Pt 壳层 | 12 | 否 | 6 | 1.01 | 4.56 | 0.55 | 166.50 | 2.17 |
| Pt 八面体 7 | 231 | Pt(111) 位点 | 10 | 是 | 48 | 2.06 | 2.20 | 3.83 | 27.66 | 1.51 |
| Pt 八面体 9 | 489 | Pt(111) 位点 | 10 | 是 | 48 | 3.63 | 4.00 | 9.43 | 32.63 | 3.39 |
| Pt 八面体 12 | 1,156 | Pt(111) 位点 | 10 | 是 | 336 | 163.87 | 13.15 | 27.17 | 186.08 | 9.98 |
| Pt 八面体 12 | 1,156 | Pt(111) 位点 | 10 | 否 | 336 | 142.27 | 9.00 | 17.94 | 135.74 | 5.84 |

**选型结论**：表面板坯上特征吸附模式优先使用 `algorithm="auto"` 或 `rustworkx`；大量原子同色的纯金属纳米团簇优先使用 `igraph-vf2` 或 `rdkit`。

## 高通量吸附与增量 KMC 算子实测

| 算子 | 体系 | 耗时 | 加速比 / 说明 |
| --- | --- | --- | --- |
| `local_adsorption_key(method="bliss")` | CH3OH / Cu(111)（70 原子） | **0.56 ms/帧** | 借助缓存 `MICKDTree` 跳过基底成键 |
| `local_adsorption_key(method="wl")` | CH3OH / Cu(111)（70 原子） | **0.52 ms/帧** | 零 `igraph` 构建开销 |
| `rigid_substrate_bliss_key(distance_digits=1)` | CH3OH / Cu(111)（70 原子） | **1.21 ms/帧** | 较全图 `from_ase` + `bliss` 快 **~27×**（逐字节一致） |
| `System.update_local_geometry` | Pt(111) 10,000 原子 | **13.1 ms** | 较完整 `from_ase`（1,050 ms）快 **~80×**，逐位一致 |
| `Cluster.batch_from_select`（50 核心） | Pt(111) 10,000 原子 | **33.4 ms** | `0.67 ms/核心`，共享单棵 `MICKDTree` 与 CSR |
| `get_match_mode(..., must_intersect=...)` | Pt(111) 10,000 原子 | **21.5 ms** | 紧凑 `int32` 匹配行，局域诱导子图 |
| `adsorption_contact_area`（局域 MIC SASA） | CO / Pt(111) 10,000 原子 | **46.0 ms** | 满足超胞不变性（$< 10^{-4}\,\text{\AA}^2$） |
