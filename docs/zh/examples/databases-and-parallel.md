# 数据库、并行批处理与 Array API

## 分片目录库、SQLite 与 HDF5 持久化读写

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from ase.build import fcc111, molecule

from graphatoms import Gas, System
from graphatoms.system.database import get_db

slab = System.from_ase(
    fcc111("Cu", size=(2, 2, 3), vacuum=8.0), parse_atoms_is_outer_or_not=True
)
co = Gas.from_ase(molecule("CO"), sticking=0.8)
h2o = Gas.from_ase(molecule("H2O"), sticking=0.5)

with TemporaryDirectory() as tmp:
    # 1. 256 分片目录数据库并启用并行批量入库
    dir_db = get_db(format="folder", path=Path(tmp) / "dir_db")
    n_added = dir_db.add_many([slab, co, h2o], workers=2)
    print("DirDB added:", n_added, "keys:", len(dir_db))

    # 2. SQLite 持久会话与零 Atoms 中转原生图读取
    sql_db = get_db(format="sqlite", path=Path(tmp) / "systems.db")
    with sql_db.session():
        sql_db.add_many([co, h2o])
        k_co = sql_db.key_of(co)
        restored = sql_db.get_graph(k_co, cls=Gas)
        assert restored == co and restored.sticking == 0.8
```

## 批量并行计算与可选 `ArrayFF` 路由查询

```python
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms import SubstrateReference, local_adsorption_keys
from graphatoms.utils._arrayff import (
    active_neighbors_backend,
    active_parallel_backend,
)
from graphatoms.parallel import parallel_map

print("Active backends:", active_neighbors_backend(), active_parallel_backend())

clean = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
ref = SubstrateReference.from_substrate(clean)

configs = []
for dz in (0.0, 0.02, 0.04, 0.06):
    atoms = clean.copy()
    add_adsorbate(atoms, molecule("OH"), height=2.0 + dz, position="ontop")
    configs.append(atoms)

# SubstrateReference 在每个工作进程仅广播一次；安装 arrayff>=0.4.0 后
# 还可直接指定 backend="ray" / "dask" / "dask-mpi" / "mpi"。
keys = local_adsorption_keys(
    configs,
    reference=ref,
    is_adsorbate=len(clean),
    workers=2,
    backend="process",
)
assert len(set(keys)) == 1

squares = parallel_map(lambda x: x * x, range(10), workers=2, backend="thread")
print("Squares:", squares)
```

## 共享内存 / IPC 数组包往返

```python
from ase.build import fcc111

from graphatoms import System

sys_ = System.from_ase(
    fcc111("Cu", size=(2, 2, 2), vacuum=8.0), parse_atoms_is_outer_or_not=True
)
arrays, meta = sys_.to_array_bundle()
rebuilt = System.from_array_bundle(arrays, meta)
assert rebuilt == sys_
print("Bundled array keys:", sorted(arrays))
```

## Array API 后端无关工具（`subgraph` 与 `find_mic`）

同一套代码可直接在 NumPy、PyTorch 与 JAX 数组上运行：

```python
import numpy as np

from graphatoms.geometry.mic import find_mic
from graphatoms.utils.subgraph import subgraph

# 从 (2, E) 边索引中抽取诱导子图
edge_index = np.array([[0, 1, 2, 3], [1, 2, 3, 0]])
sub_edges, _, _ = subgraph(
    subset=np.array([0, 1, 2]),
    edge_index=edge_index,
    relabel_nodes=True,
    num_nodes=4,
)
print("Induced subgraph edges:\n", sub_edges)

# 可微分 Array API 最小镜像约化
cell = np.diag([5.0, 5.0, 5.0])
vecs = np.array([[4.8, -4.9, 0.2]])
vmin, vlen = find_mic(vecs, cell, pbc=True)
print("MIC vector:", vmin, "length:", vlen)
```
