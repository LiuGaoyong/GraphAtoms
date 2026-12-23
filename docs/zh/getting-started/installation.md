# 安装指南

GraphAtoms 要求 **Python >= 3.12**，核心包可完全独立安装运行，无强制 `arrayff` 或分布式框架依赖。

## 标准安装

=== "pip"

    ```bash
    pip install graphatoms
    ```

=== "conda-forge"

    ```bash
    conda install -c conda-forge graphatoms
    ```

=== "uv（源码开发）"

    ```bash
    git clone https://github.com/LiuGaoyong/GraphAtoms.git
    cd GraphAtoms
    uv sync --all-groups
    ```

### 核心强制依赖

所有核心源码直接导入的第三方库均显式声明于 `[project].dependencies`：

- **原子体系与化学图**：`ase>=3.28`、`pymatgen>2023.6`、`rdkit>=2025`、`spglib>=2`、`igraph>=0.11`
- **数值与 Array API**：`numpy>=2,<3`、`scipy>=1.10,<2`、`array-api-compat>=1.10`、`array-api-extra>=0.11`
- **模型校验与序列化**：`pydantic>=2.10`、`numpydantic`、`annotated-types`、`pyarrow>=21`、`joblib`、`pyyaml>=6.0`、`omegaconf>=2.1`、`tomli-w`、`typing-extensions`

## 可选依赖扩展

按需安装对应功能扩展：

| Extra 名称 | 安装命令 | 包含包 | 用途 |
| --- | --- | --- | --- |
| `arrayff` | `pip install "graphatoms[arrayff]"` | `arrayff>=0.4.0` | 优先委托混合 PBC 近邻树与分布式并行后端（`ray`、`dask`、`dask-mpi`、`mpi`） |
| `hdf5` | `pip install "graphatoms[hdf5]"` | `h5py>=3.16` | `AseH5DB` / `get_db(format="hdf5")` |
| `hydra` | `pip install "graphatoms[hydra]"` | `hydra-core>=1.1` | `bond_list(..., method="pymatgen")` 近邻策略实例化 |
| `rustworkx` | `pip install "graphatoms[rustworkx]"` | `rustworkx>=0.15` | Rust 实现的 VF2 子图同构后端 |
| `networkx` | `pip install "graphatoms[networkx]"` | `networkx>=3` | 纯 Python VF2 参考后端 |
| `nauty` | `pip install "graphatoms[nauty]"` | `pynauty>=2.8` | 基于 nauty/Traces 的精确规范标记（PyPI 仅提供 Linux x86_64 wheel） |
| `acat` | `pip install "graphatoms[acat]"` | `acat>=2.0` | 旧版 `find_sites_acat` 兼容封装（新代码建议改用 `adsorption.geometry`） |
| `snappy` | `pip install "graphatoms[snappy]"` | `python-snappy>=0.7.3` | `bytestool` 高速二进制压缩 |
| `all` | `pip install "graphatoms[all]"` | 上述全部科学计算扩展 | 全功能安装（不含 `docs`） |
| `docs` | `pip install "graphatoms[docs]"` | `mkdocs`、`mkdocs-material`、`mkdocs-static-i18n`、`mkdocstrings[python]` | 中英文双语文档构建工具链 |

!!! note "缺失可选依赖的友好提示"
    导入 `graphatoms` 永远不要求安装可选依赖；当调用需可选扩展的功能而对应包缺失时，会抛出明确指引 `pip install "graphatoms[<extra>]"` 的 `ImportError`。

## 控制可选 `ArrayFF` 自动路由

当环境中安装了 `arrayff>=0.4.0` 时，`graphatoms` 自动优先调用 `arrayff.neighbors` 与 `arrayff.parallel`；当未安装 `arrayff` 或版本低于 `0.4.0` 时，自动静默回退至内置实现，且计算结果逐位等价。

可通过环境变量 `GRAPHATOMS_USE_ARRAYFF` 显式控制或在运行时查询当前生效后端：

```bash
# 默认（"auto"）：若存在 arrayff>=0.4.0 则优先调用，否则使用内置实现
export GRAPHATOMS_USE_ARRAYFF=auto

# 强制使用内置 MIC 近邻与本地并行（即便环境已安装 arrayff）
export GRAPHATOMS_USE_ARRAYFF=0

# 严格要求兼容 arrayff>=0.4.0，缺失则直接抛出 ImportError
export GRAPHATOMS_USE_ARRAYFF=require
```

```python
from graphatoms.utils._arrayff import (
    active_neighbors_backend,
    active_parallel_backend,
)

print(active_neighbors_backend(), active_parallel_backend())
```
